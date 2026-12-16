"""Write a merged Qwen2/Qwen3 model as one GGUF file (for Ollama, llama.cpp and LM Studio).

This follows llama.cpp's own converter (``conversion/base.py`` and ``conversion/qwen.py``,
read 2026-12-15; docs/decisions.md) for the two dense architectures in FlipTuned's catalog:

- metadata: block count, context length, embedding and feed-forward lengths, head counts, RoPE
  base, RMS-norm epsilon, ``head_dim`` as key/value length when the config sets it;
- vocabulary: GPT-2 style BPE (``tokenizer.ggml.model = gpt2``) with the ``qwen2`` pre-tokenizer,
  accepted only when the tokenizer's fingerprint matches one llama.cpp maps to ``qwen2``; token
  types normal / control / user-defined, and ``[PAD<i>]`` (unused) up to the model's vocab size;
  merges, special-token ids and the chat template through ``gguf.SpecialVocab``;
- tensors: names mapped with ``gguf.get_tensor_name_map``; 1-D tensors and norms stay F32, the
  rest become F16 or Q8_0 (F16 when a row can't be split into Q8_0 blocks); ``lm_head`` is
  skipped when the embeddings are tied, as llama.cpp does.

The model's chat-template options (``enable_thinking: false`` for Qwen3) are written into the
GGUF's chat template, so llama.cpp and LM Studio build the same prompt as training did.

Weights are read straight from the safetensors files with numpy (F32, F16 or BF16), one tensor
at a time, so this works without torch and never holds the whole model in memory.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fliptuned.errors import NotAvailableError

GgufType = Literal["f16", "q8_0"]
GGUF_TYPES: tuple[GgufType, ...] = ("f16", "q8_0")

ARCHITECTURES = {"Qwen2ForCausalLM": "qwen2", "Qwen3ForCausalLM": "qwen3"}

# llama.cpp's pre-tokenizer check text (conversion/base.py, get_vocab_base_pre) and the
# fingerprints it maps to "qwen2" (Qwen1.5/2/2.5/3 share this tokenizer).
CHECK_TEXT = (
    "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶‍🌫️ (multiple emojis "
    "concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 "
    "កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български "
    "''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not "
    "sure I'll make it, 'D you like some tea? We'Ve a'lL"
)
QWEN2_PRE_FINGERPRINTS = frozenset(
    {
        "e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea",  # Qwen/Qwen1.5-7B
        "d4540891389ea895b53b399da6ac824becc30f2fba0e9ddbb98f92e55ca0e97c",  # Qwen3-Embedding
    }
)

_SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


@dataclass(frozen=True)
class GgufFile:
    path: Path
    gguf_type: GgufType
    architecture: str
    tensors: int
    size_bytes: int
    chat_template_kwargs_applied: bool


# --------------------------------------------------------------------------- safetensors


@dataclass(frozen=True)
class _TensorRef:
    file: Path
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def _safetensors_index(model_dir: Path) -> dict[str, _TensorRef]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise NotAvailableError(
            f"No model weights (*.safetensors) in {model_dir}.",
            hint="Export a merged model first; GGUF is made from the merged weights.",
        )
    refs: dict[str, _TensorRef] = {}
    for file in files:
        with open(file, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size).decode("utf-8"))
        base = 8 + size
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["dtype"] not in _SAFETENSORS_DTYPES:
                raise NotAvailableError(
                    f"Tensor {name} is stored as {info['dtype']}, which GGUF export can't read.",
                    hint="GGUF export needs unquantized weights (F32, F16 or BF16).",
                )
            start, end = info["data_offsets"]
            refs[name] = _TensorRef(
                file, info["dtype"], tuple(info["shape"]), base + start, base + end
            )
    return refs


def _read_f32(ref: _TensorRef) -> np.ndarray:
    count = int(np.prod(ref.shape)) if ref.shape else 1
    raw = np.fromfile(ref.file, dtype=_SAFETENSORS_DTYPES[ref.dtype], count=count, offset=ref.start)
    if ref.dtype == "BF16":  # bf16 is the top half of an f32
        raw = (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32, copy=False).reshape(ref.shape)


# --------------------------------------------------------------------------- vocabulary


def pre_tokenizer_fingerprint(tokenizer: Any) -> str:
    return sha256(str(tokenizer.encode(CHECK_TEXT)).encode()).hexdigest()


def _looks_special(token: str) -> bool:
    return token.startswith("<|") and token.endswith("|>")


def _vocabulary(tokenizer: Any, vocab_size: int) -> tuple[list[str], list[int]]:
    """Token list and types as llama.cpp's ``get_vocab_base`` builds them."""
    import gguf

    vocab = tokenizer.get_vocab()
    if max(vocab.values()) >= vocab_size:
        raise NotAvailableError(
            "The tokenizer has more tokens than the model's embedding table.",
            hint="This model can't be written as GGUF.",
        )
    reverse = {i: t for t, i in vocab.items()}
    added = tokenizer.get_added_vocab()
    decoder = tokenizer.added_tokens_decoder
    tokens: list[str] = []
    types: list[int] = []
    for i in range(vocab_size):
        if i not in reverse:
            tokens.append(f"[PAD{i}]")
            types.append(gguf.TokenType.UNUSED)
            continue
        token = reverse[i]
        if token in added:
            if not decoder[i].normalized:
                token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))
            if decoder[i].special or _looks_special(token):
                types.append(gguf.TokenType.CONTROL)
            else:
                types.append(gguf.TokenType.USER_DEFINED)
        else:
            types.append(gguf.TokenType.NORMAL)
        tokens.append(token)
    return tokens, types


def template_with_kwargs(template: str, kwargs: dict[str, Any]) -> str:
    """The chat template with FlipTuned's template options set inside it, so a runtime that
    passes no options (llama.cpp, LM Studio) renders what training rendered."""
    lines = [f"{{%- set {key} = {json.dumps(value)} %}}" for key, value in sorted(kwargs.items())]
    return "".join(lines) + template


# --------------------------------------------------------------------------- conversion


def _config(model_dir: Path, *, unquantized: bool = True) -> dict[str, Any]:
    path = model_dir / "config.json"
    if not path.exists():
        raise NotAvailableError(
            f"No config.json in {model_dir}.", hint="Export a merged model first."
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    if unquantized and (config.get("quantization") or config.get("quantization_config")):
        raise NotAvailableError(
            "The merged model is quantized, and GGUF export needs unquantized weights.",
            hint="Export again with GGUF selected: the merge then keeps full precision.",
        )
    return config


def architecture_of(model_dir: Path) -> str:
    """The GGUF architecture for a model folder (base or merged; quantized is fine here), or a
    clear error if GGUF export doesn't support it."""
    config = _config(model_dir, unquantized=False)
    hf_arch = (config.get("architectures") or ["unknown"])[0]
    if hf_arch not in ARCHITECTURES:
        raise NotAvailableError(
            f"GGUF export supports Qwen2 and Qwen3 models; this model is {hf_arch}.",
            hint="Use the merged model folder (safetensors) with tools that read it directly.",
        )
    return ARCHITECTURES[hf_arch]


def _rope_theta(config: dict[str, Any]) -> float | None:
    params = config.get("rope_parameters") or {}
    rope_type = params.get("rope_type") or (config.get("rope_scaling") or {}).get("rope_type")
    if rope_type not in (None, "default"):
        raise NotAvailableError(
            f"This model uses RoPE scaling ({rope_type}), which GGUF export doesn't write yet.",
            hint="Use the merged model folder (safetensors) instead.",
        )
    theta = config.get("rope_theta", params.get("rope_theta"))
    return float(theta) if theta is not None else None


def _plan(
    refs: dict[str, _TensorRef], arch: str, block_count: int, tied: bool, gguf_type: GgufType
) -> list[tuple[str, str, Any]]:
    """(source name, GGUF name, GGML type) for every tensor, in a fixed order."""
    import gguf

    arch_enum = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
    names = gguf.get_tensor_name_map(arch_enum, block_count)
    wanted = (
        gguf.GGMLQuantizationType.Q8_0 if gguf_type == "q8_0" else gguf.GGMLQuantizationType.F16
    )
    block = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q8_0][0]
    plan = []
    for source in sorted(refs):
        if tied and source == "lm_head.weight":
            continue  # llama.cpp uses token_embd when there's no output tensor
        new = names.get_name(source, try_suffixes=(".weight", ".bias"))
        if new is None:
            raise NotAvailableError(
                f"GGUF export doesn't know the tensor {source}.",
                hint="This model's layout isn't supported for GGUF export.",
            )
        shape = refs[source].shape
        if len(shape) <= 1 or new.endswith("_norm.weight"):
            qtype = gguf.GGMLQuantizationType.F32
        elif wanted == gguf.GGMLQuantizationType.Q8_0 and shape[-1] % block != 0:
            qtype = gguf.GGMLQuantizationType.F16
        else:
            qtype = wanted
        plan.append((source, new, qtype))
    return plan


def _stored(shape: tuple[int, ...], qtype: Any) -> tuple[tuple[int, ...], Any, int]:
    """Shape, numpy dtype and byte count of a tensor as it is stored."""
    import gguf

    if qtype == gguf.GGMLQuantizationType.F32:
        return shape, np.dtype(np.float32), int(np.prod(shape)) * 4
    if qtype == gguf.GGMLQuantizationType.F16:
        return shape, np.dtype(np.float16), int(np.prod(shape)) * 2
    byte_shape = tuple(gguf.quant_shape_to_byte_shape(shape, qtype))
    return byte_shape, np.dtype(np.uint8), int(np.prod(byte_shape))


def estimated_size(model_dir: Path, gguf_type: GgufType) -> int:
    """Bytes the GGUF file will take (tensor data; metadata adds a few MB)."""
    config = _config(model_dir)
    arch = architecture_of(model_dir)
    refs = _safetensors_index(model_dir)
    tied = bool(config.get("tie_word_embeddings", False))
    plan = _plan(refs, arch, int(config["num_hidden_layers"]), tied, gguf_type)
    return sum(_stored(refs[s].shape, q)[2] for s, _, q in plan)


def write_gguf(
    model_dir: Path,
    out_file: Path,
    gguf_type: GgufType,
    *,
    name: str,
    chat_template_kwargs: dict[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> GgufFile:
    """Convert the merged model in ``model_dir`` to ``out_file``. Writes ``<out_file>.part``
    first and renames it at the end, so a stopped conversion never leaves a broken GGUF."""
    import gguf
    from transformers import AutoTokenizer

    config = _config(model_dir)
    arch = architecture_of(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    fingerprint = pre_tokenizer_fingerprint(tokenizer)
    if fingerprint not in QWEN2_PRE_FINGERPRINTS:
        raise NotAvailableError(
            "This model's tokenizer isn't the Qwen tokenizer GGUF export knows.",
            hint=f"Pre-tokenizer fingerprint {fingerprint[:12]}… isn't one llama.cpp maps to qwen2.",
        )
    block_count = int(config["num_hidden_layers"])
    vocab_size = int(config.get("vocab_size") or len(tokenizer.get_vocab()))
    tied = bool(config.get("tie_word_embeddings", False))
    refs = _safetensors_index(model_dir)
    plan = _plan(refs, arch, block_count, tied, gguf_type)

    part = out_file.with_name(out_file.name + ".part")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(part, arch)
    done = False
    try:
        writer.add_type(gguf.GGUFType.MODEL)
        writer.add_name(name)
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        writer.add_file_type(
            gguf.LlamaFileType.MOSTLY_Q8_0 if gguf_type == "q8_0" else gguf.LlamaFileType.MOSTLY_F16
        )
        writer.add_block_count(block_count)
        writer.add_context_length(int(config["max_position_embeddings"]))
        writer.add_embedding_length(int(config["hidden_size"]))
        writer.add_feed_forward_length(int(config["intermediate_size"]))
        writer.add_head_count(int(config["num_attention_heads"]))
        writer.add_head_count_kv(
            int(config.get("num_key_value_heads", config["num_attention_heads"]))
        )
        if (theta := _rope_theta(config)) is not None:
            writer.add_rope_freq_base(theta)
        writer.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
        if config.get("head_dim") is not None:
            writer.add_key_length(int(config["head_dim"]))
            writer.add_value_length(int(config["head_dim"]))

        tokens, types = _vocabulary(tokenizer, vocab_size)
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("qwen2")
        writer.add_token_list(tokens)
        writer.add_token_types(types)
        special = gguf.SpecialVocab(model_dir, load_merges=True, n_vocab=len(tokens))
        template = tokenizer.chat_template if isinstance(tokenizer.chat_template, str) else None
        kwargs = chat_template_kwargs or {}
        if template is not None:
            special.chat_template = template_with_kwargs(template, kwargs) if kwargs else template
        special.add_to_gguf(writer)

        stored = []
        for source, new, qtype in plan:
            shape, dtype, nbytes = _stored(refs[source].shape, qtype)
            writer.add_tensor_info(new, shape, dtype, nbytes, raw_dtype=qtype)
            stored.append((source, qtype))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for i, (source, qtype) in enumerate(stored, start=1):
            data = _read_f32(refs[source])
            writer.write_tensor_data(gguf.quants.quantize(data, qtype))
            del data
            if progress is not None:
                progress(i, len(stored))
        done = True
    finally:
        writer.close()
        if not done:
            part.unlink(missing_ok=True)
    os.replace(part, out_file)
    return GgufFile(
        path=out_file,
        gguf_type=gguf_type,
        architecture=arch,
        tensors=len(plan),
        size_bytes=out_file.stat().st_size,
        chat_template_kwargs_applied=bool(template is not None and kwargs),
    )


def read_back(path: Path) -> dict[str, Any]:
    """Architecture, tensor names and chat template read back from a GGUF file (the export's
    self-check). The reader's memory map is dropped before returning, so Windows can move or
    delete the file afterwards."""
    import gguf

    reader = gguf.GGUFReader(path)
    fields = {}
    for key in ("general.architecture", "tokenizer.chat_template", "tokenizer.ggml.pre"):
        field = reader.get_field(key)
        fields[key] = None if field is None else field.contents()
    names = [t.name for t in reader.tensors]
    del reader
    return {
        "architecture": fields["general.architecture"],
        "tensors": names,
        "chat_template": fields["tokenizer.chat_template"],
        "pre_tokenizer": fields["tokenizer.ggml.pre"],
    }
