"""An Ollama ``Modelfile`` for a GGUF export.

Ollama builds prompts from the Modelfile's Go ``TEMPLATE``, not from the GGUF's Jinja chat
template, so FlipTuned writes one and proves it matches: it renders a probe conversation with
the model's real chat template (and the run's template options) and accepts the ChatML Go template
only if that rendering is exactly ChatML. Whatever the real template adds after
``<|im_start|>assistant\\n`` (Qwen3 with thinking off adds an empty ``<think>`` block) is copied
into the Go template. If the model's template isn't ChatML, no TEMPLATE is written and the export
says so.

Ollama's Modelfile parser (``parser/parser.go``, read 2026-12-15) keeps only printable characters
and newlines in a value and ends a ``\"\"\"`` value at the first line that ends with ``\"\"\"``. A
system prompt that can't pass through unchanged is left out of the Modelfile, with a note, rather
than written in a changed form.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

_PROBE = [
    {"role": "system", "content": "SYSTEM-PROBE"},
    {"role": "user", "content": "USER-PROBE-1"},
    {"role": "assistant", "content": "ASSISTANT-PROBE"},
    {"role": "user", "content": "USER-PROBE-2"},
]
_GO_RANGE = "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}"
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def _chatml(messages: list[dict[str, str]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def go_template(tokenizer: Any, template_kwargs: dict[str, Any]) -> str | None:
    """The Ollama TEMPLATE that renders like the model's chat template, or None if the model's
    template isn't ChatML."""
    rendered = tokenizer.apply_chat_template(
        _PROBE, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    history = _chatml(_PROBE)
    if not isinstance(rendered, str) or not rendered.startswith(history):
        return None
    tail = rendered[len(history) :]
    if not tail.startswith("<|im_start|>assistant\n") or "PROBE" in tail or "{{" in tail:
        return None
    single = tokenizer.apply_chat_template(
        _PROBE[:2], tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    if single != _chatml(_PROBE[:2]) + tail:
        return None
    return _GO_RANGE + tail


def _go_printable(ch: str) -> bool:
    """Go's ``strconv.IsPrint``: letters, marks, numbers, punctuation, symbols, ASCII space."""
    return ch == " " or unicodedata.category(ch)[0] in "LMNPS"


def _char_name(ch: str) -> str:
    plain = {"\t": "tab", "\r": "carriage return"}
    return plain.get(ch) or unicodedata.name(ch, f"U+{ord(ch):04X}").lower()


def modelfile_problem(text: str) -> str | None:
    """Why ``text`` can't pass through a Modelfile ``\"\"\"`` value unchanged, or None."""
    dropped = sorted({ch for ch in text if ch != "\n" and not _go_printable(ch)})
    if dropped:
        names = ", ".join(_char_name(ch) for ch in dropped[:3])
        return f"Ollama would drop some characters from it ({names})"
    if any(line.rstrip(" \t").endswith('"""') for line in text.split("\n")):
        return 'a line in it ends with """, which ends a Modelfile value early'
    return None


def model_name(run_name: str) -> str:
    """An Ollama model name for the run: lowercase letters, digits and dashes."""
    slug = re.sub(r"[^a-z0-9]+", "-", run_name.lower()).strip("-")[:40].strip("-")
    return f"fliptuned-{slug or 'model'}"


@dataclass
class Modelfile:
    text: str
    has_template: bool
    has_system: bool
    notes: list[str] = field(default_factory=list)


def build_modelfile(
    *,
    gguf_name: str,
    system_prompt: str,
    template: str | None,
    license_name: str,
    run_id: str,
    ollama_name: str,
    max_new_tokens: int = 512,
    task_instructions: dict[str, str] | None = None,
) -> Modelfile:
    notes: list[str] = []
    lines = [
        f"# Ollama Modelfile written by FlipTuned for run {run_id}.",
        f"#   ollama create {ollama_name} -f Modelfile",
        f"#   ollama run {ollama_name}",
        "# Greedy decoding, as FlipTuned's chat and evaluation use by default. For varied replies,",
        "# set temperature (e.g. 0.7) and top_p (e.g. 0.9) instead.",
    ]
    if task_instructions:
        lines.append(
            "# This model was trained with task instructions: start a message with the task's "
            "instruction, a blank line, then the question (see export.json)."
        )
    lines.append(f"FROM ./{gguf_name}")
    if template is not None:
        lines.append(f'TEMPLATE """{template}"""')
    else:
        notes.append(
            "The model's chat template isn't ChatML, so the Modelfile has no TEMPLATE; Ollama "
            "will pick one itself, which may not match training."
        )
    problem = modelfile_problem(system_prompt)
    if problem is None:
        lines.append(f'SYSTEM """{system_prompt}"""')
    else:
        notes.append(
            f"The system prompt is not in the Modelfile: {problem}. Send it as the system "
            "message with each request (it's in export.json)."
        )
    lines.append("PARAMETER temperature 0")
    lines.append(f"PARAMETER num_predict {max_new_tokens}")
    lines += [f'PARAMETER stop "{token}"' for token in STOP_TOKENS]
    lines.append(f'LICENSE """The base model\'s license applies: {license_name}."""')
    return Modelfile(
        text="\n".join(lines) + "\n",
        has_template=template is not None,
        has_system=problem is None,
        notes=notes,
    )
