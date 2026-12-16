"""GGUF + Ollama export: the converter's pieces (safetensors reading, tensor plan, chat template
with options baked in), the Ollama Modelfile (template proof, values Ollama would change), and
the export job's wiring. Nothing is downloaded; the real conversion is in the ``tiny`` tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from typer.testing import CliRunner

from fliptuned.cli import app
from fliptuned.errors import NotAvailableError
from fliptuned.exports import gguf as gguf_writer
from fliptuned.exports import ollama
from fliptuned.services import export
from fliptuned.services import jobs as jobs_service
from tests.helpers.runs import make_run
from tests.unit.test_export import _merge, fake, home  # noqa: F401  (fixtures)

runner = CliRunner()
THINK_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class ChatTokenizer:
    """Renders conversations like a ChatML chat template, optionally with a generation suffix
    (Qwen3 with thinking off) or in some other format."""

    def __init__(self, generation: str = "<|im_start|>assistant\n", style: str = "chatml"):
        self.generation = generation
        self.style = style

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        if self.style == "chatml":
            body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        else:
            body = "".join(f"[{m['role']}] {m['content']}\n" for m in messages)
        if self.style == "drops-system-when-alone" and len(messages) == 2:
            body = body.split("\n", 1)[1]
        return body + (self.generation if add_generation_prompt else "")


# --------------------------------------------------------------------------- Modelfile


def test_go_template_is_chatml_plus_the_models_generation_suffix() -> None:
    plain = ollama.go_template(ChatTokenizer(), {})
    assert plain is not None and plain.endswith("{{ end }}<|im_start|>assistant\n")
    assert "{{ .Content }}<|im_end|>" in plain
    qwen3 = ollama.go_template(ChatTokenizer(THINK_OFF), {"enable_thinking": False})
    assert qwen3 is not None and qwen3.endswith(THINK_OFF)
    assert ollama.go_template(ChatTokenizer(style="other"), {}) is None


def test_go_template_refuses_a_template_that_differs_on_one_turn() -> None:
    class OddSingle(ChatTokenizer):
        def apply_chat_template(self, messages, **kw):
            text = super().apply_chat_template(messages, **kw)
            return text.replace("system", "developer") if len(messages) == 2 else text

    assert ollama.go_template(OddSingle(), {}) is None


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('Answer as our team does.\nQuote "names" and 世界 é 🚀 freely.', None),
        ('Ends with a quote"', None),
        ("Tab\tinside", "(tab)"),
        ("Windows line\r\nend", "carriage return"),
        ("No-break space", "no-break space"),
        ('A line ending in """\nthen more', 'ends with """'),
    ],
)
def test_modelfile_problem(text: str, problem: str | None) -> None:
    found = ollama.modelfile_problem(text)
    assert (found is None) if problem is None else (problem in (found or "").lower())


def test_build_modelfile() -> None:
    mf = ollama.build_modelfile(
        gguf_name="fliptuned-x-f16.gguf",
        system_prompt="You answer in our style.\nBe brief.",
        template="{{ .Prompt }}",
        license_name="Apache-2.0",
        run_id="run_1",
        ollama_name="fliptuned-x",
    )
    lines = mf.text.splitlines()
    assert "FROM ./fliptuned-x-f16.gguf" in lines
    assert 'TEMPLATE """{{ .Prompt }}"""' in lines
    assert 'SYSTEM """You answer in our style.\nBe brief."""' in mf.text
    assert "PARAMETER temperature 0" in lines and 'PARAMETER stop "<|im_end|>"' in lines
    assert "#   ollama create fliptuned-x -f Modelfile" in lines
    assert mf.has_system and mf.has_template and mf.notes == []

    bad = ollama.build_modelfile(
        gguf_name="m.gguf",
        system_prompt="Tab\there",
        template=None,
        license_name="Apache-2.0",
        run_id="run_1",
        ollama_name="fliptuned-x",
        task_instructions={"explain": "Explain this."},
    )
    assert "SYSTEM" not in bad.text and "TEMPLATE" not in bad.text
    assert "task instructions" in bad.text
    assert not bad.has_system and not bad.has_template and len(bad.notes) == 2


def test_model_name() -> None:
    assert ollama.model_name("Team Style v2 (final)") == "fliptuned-team-style-v2-final"
    assert ollama.model_name("!!!") == "fliptuned-model"


# --------------------------------------------------------------------------- converter pieces


def _safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, data, offset = {}, b"", 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        data += raw
        offset += len(raw)
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


def test_safetensors_reader_handles_f32_f16_and_bf16(tmp_path: Path) -> None:
    values = np.array([[1.5, -2.0], [0.15625, 3.0]], dtype=np.float32)  # exact in bf16
    bf16 = (values.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    _safetensors(
        tmp_path / "model.safetensors",
        {
            "a": ("F32", [2, 2], values.tobytes()),
            "b": ("F16", [2, 2], values.astype(np.float16).tobytes()),
            "c": ("BF16", [2, 2], bf16),
        },
    )
    refs = gguf_writer._safetensors_index(tmp_path)
    for name in "abc":
        np.testing.assert_array_equal(gguf_writer._read_f32(refs[name]), values)


def test_safetensors_reader_refuses_quantized_weights(tmp_path: Path) -> None:
    _safetensors(tmp_path / "model.safetensors", {"w": ("U32", [1], b"\0\0\0\0")})
    with pytest.raises(NotAvailableError, match="can't read"):
        gguf_writer._safetensors_index(tmp_path)


def _ref(shape: tuple[int, ...]) -> gguf_writer._TensorRef:
    return gguf_writer._TensorRef(Path("x"), "F32", shape, 0, 0)


def test_tensor_plan() -> None:
    import gguf

    refs = {
        "model.embed_tokens.weight": _ref((100, 64)),
        "lm_head.weight": _ref((100, 64)),
        "model.norm.weight": _ref((64,)),
        "model.layers.0.self_attn.q_proj.weight": _ref((64, 64)),
        "model.layers.0.self_attn.q_proj.bias": _ref((64,)),
        "model.layers.0.self_attn.q_norm.weight": _ref((16,)),
        "model.layers.0.mlp.down_proj.weight": _ref((64, 40)),  # 40 isn't a Q8_0 block multiple
    }
    plan = {new: q for _, new, q in gguf_writer._plan(refs, "qwen3", 1, True, "q8_0")}
    T = gguf.GGMLQuantizationType
    assert plan == {
        "token_embd.weight": T.Q8_0,
        "output_norm.weight": T.F32,
        "blk.0.attn_q.weight": T.Q8_0,
        "blk.0.attn_q.bias": T.F32,
        "blk.0.attn_q_norm.weight": T.F32,
        "blk.0.ffn_down.weight": T.F16,
    }  # tied embeddings: no output tensor
    untied = {new for _, new, _ in gguf_writer._plan(refs, "qwen3", 1, False, "f16")}
    assert "output.weight" in untied
    with pytest.raises(NotAvailableError, match="doesn't know the tensor"):
        gguf_writer._plan({"vision.proj.weight": _ref((4, 4))}, "qwen2", 1, False, "f16")


def test_template_with_kwargs_renders_like_passing_them() -> None:
    template = (
        "{%- for m in messages %}{{ m.content }}{% endfor %}"
        "{%- if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}"
    )
    env = ImmutableSandboxedEnvironment()
    messages = [{"content": "hi"}]
    passed = env.from_string(template).render(messages=messages, enable_thinking=False)
    baked = env.from_string(gguf_writer.template_with_kwargs(template, {"enable_thinking": False}))
    assert baked.render(messages=messages) == passed == "hi<think></think>"


def test_architecture_of(tmp_path: Path) -> None:
    def model(arch: str, **extra) -> Path:
        folder = tmp_path / arch
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"architectures": [arch], **extra}))
        return folder

    assert gguf_writer.architecture_of(model("Qwen2ForCausalLM")) == "qwen2"
    assert gguf_writer.architecture_of(model("Qwen3ForCausalLM", quantization={"bits": 4})) == (
        "qwen3"
    )  # a quantized base is fine for the early check; the merge then dequantizes
    with pytest.raises(NotAvailableError, match="Qwen3_5ForConditionalGeneration"):
        gguf_writer.architecture_of(model("Qwen3_5ForConditionalGeneration"))
    quantized = tmp_path / "Qwen3ForCausalLM"
    with pytest.raises(NotAvailableError, match="quantized"):
        gguf_writer.estimated_size(quantized, "f16")


# --------------------------------------------------------------------------- export job


@pytest.fixture
def fake_gguf(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The converter replaced by a stand-in that writes a small file; returns call details."""
    calls: dict = {}

    def write(model_dir, out_file, gguf_type, *, name, chat_template_kwargs=None, progress=None):
        calls.update(model_dir=model_dir, gguf_type=gguf_type, name=name)
        out_file.write_bytes(b"GGUF")
        for i in (1, 2):
            progress(i, 2)
        return gguf_writer.GgufFile(out_file, gguf_type, "qwen2", 2, 4, False)

    monkeypatch.setattr(export.gguf_writer, "architecture_of", lambda d: "qwen2")
    monkeypatch.setattr(export.gguf_writer, "estimated_size", lambda d, t: 4)
    monkeypatch.setattr(export.gguf_writer, "write_gguf", write)
    monkeypatch.setattr(
        export.gguf_writer, "read_back", lambda p: {"architecture": "qwen2", "tensors": ["a", "b"]}
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: ChatTokenizer()
    )
    return calls


def test_gguf_export_writes_file_and_modelfile(home: Path, fake, fake_gguf: dict) -> None:  # noqa: F811
    run_id = make_run(home)
    start = export.export_run(
        export.ExportRequest(home=str(home), run_id=run_id, gguf="q8_0"), detach=False
    )
    assert start.merge  # gguf implies a merge
    [pending] = export.list_exports(str(home), run_id)
    assert (pending.status, pending.gguf_type, pending.gguf) == ("queued", "q8_0", None)
    assert jobs_service.run_inline(str(home), start.job.id).status == "succeeded"
    result = jobs_service.job_result(str(home), start.job.id, export.ExportResult)
    folder = Path(result.path)
    assert fake.merge_dequantize is True
    assert fake_gguf["model_dir"] == folder / "merged" and fake_gguf["gguf_type"] == "q8_0"
    g = result.gguf
    assert g is not None and Path(g.file) == folder / "gguf" / f"{g.ollama_name}-q8_0.gguf"
    assert g.ollama_command == f'ollama create {g.ollama_name} -f "{folder / "gguf" / "Modelfile"}"'
    modelfile = (folder / "gguf" / "Modelfile").read_text(encoding="utf-8")
    plan = json.loads((folder.parent.parent / "run_plan.json").read_text(encoding="utf-8"))
    assert f'SYSTEM """{plan["system_prompt"]}"""' in modelfile
    assert f"FROM ./{Path(g.file).name}" in modelfile and "TEMPLATE" in modelfile
    manifest = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    assert manifest["gguf"]["type"] == "q8_0" and "gguf/" in manifest["files"]
    assert manifest["gguf"]["system_prompt_in_modelfile"] is True
    [info] = export.list_exports(str(home), run_id)
    assert info.gguf is not None and info.gguf.file == g.file


def test_gguf_export_stops_when_the_disk_is_too_full(
    home: Path,  # noqa: F811
    fake,  # noqa: F811
    fake_gguf: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(export.gguf_writer, "estimated_size", lambda d, t: 5 * 1024**3)
    monkeypatch.setattr(export, "free_disk_gb", lambda p: (Path(p.anchor), 1.0))
    run_id = make_run(home)
    start = export.export_run(
        export.ExportRequest(home=str(home), run_id=run_id, gguf="f16"), detach=False
    )
    assert jobs_service.run_inline(str(home), start.job.id).status == "failed"
    error = jobs_service.job_error(str(home), start.job.id)
    assert "Not enough free disk space" in json.dumps(error)
    assert fake_gguf == {}  # nothing was written
    assert [e.status for e in export.list_exports(str(home), run_id)] == ["failed"]


def test_cli_export_gguf(home: Path, fake, fake_gguf: dict) -> None:  # noqa: F811
    run_id = make_run(home)
    out = runner.invoke(app, ["export", "--run", run_id, "--gguf", "f16", "--home", str(home)])
    assert out.exit_code == 0, out.output
    assert "GGUF file" in out.output and "ollama create fliptuned-" in out.output
    bad = runner.invoke(app, ["export", "--run", run_id, "--gguf", "q4", "--home", str(home)])
    assert bad.exit_code != 0
