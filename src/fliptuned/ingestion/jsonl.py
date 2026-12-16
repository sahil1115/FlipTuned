"""JSON Lines readers: one JSON object per line.

Two shapes are read:

* **Keyed objects** (``{"question": ..., "answer": ...}``) go through the same column mapping
  as CSV, with keys in place of column names. :func:`as_table` turns them into a
  :class:`TableRead`.
* **Chat objects** (``{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}``),
  or ``{"prompt": ..., "completion": ...}`` with plain strings, are read without a mapping
  by :func:`chat_pair`.

Lines that can't be read are counted and reported, never dropped silently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from fliptuned.ingestion.files import decode_bytes
from fliptuned.ingestion.tabular import TableRead, TableRow

MAX_LINE_ERRORS = 10  # per file; the rest are summarized in one message


@dataclass
class JsonlRead:
    objects: list[tuple[int, dict]] = field(default_factory=list)  # (1-based line, object)
    blank_lines: int = 0
    valid_encoding: bool = True
    line_errors: list[tuple[int, str]] = field(default_factory=list)

    def add_error(self, line: int, message: str) -> None:
        self.line_errors.append((line, message))

    def error_messages(self) -> list[str]:
        shown = [
            f"line {line}: {message}"
            for line, message in sorted(self.line_errors)[:MAX_LINE_ERRORS]
        ]
        rest = len(self.line_errors) - MAX_LINE_ERRORS
        if rest > 0:
            shown.append(f"{rest} more line(s) could not be read")
        return shown


def read_jsonl(path: Path, encoding: str) -> JsonlRead:
    decoded = decode_bytes(path.read_bytes(), encoding)
    result = JsonlRead(valid_encoding=decoded.valid)
    # Only "\n" ends a line, so a stray "\r" or Unicode line separator inside a value
    # never splits a record (str.splitlines would).
    for number, raw in enumerate(decoded.text.split("\n"), start=1):
        line = raw.strip()
        if not line:
            result.blank_lines += 1
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            result.add_error(number, f"not valid JSON ({exc.msg})")
            continue
        if not isinstance(value, dict):
            result.add_error(number, f"expected a JSON object, found {_kind(value)}")
            continue
        result.objects.append((number, value))
    # A file ending with a newline yields one empty "line" after it; it isn't a blank row.
    if decoded.text.endswith("\n") or not decoded.text:
        result.blank_lines -= 1
    return result


def as_table(read: JsonlRead) -> TableRead:
    """Keyed objects as table rows. Headers are every key seen, in first-seen order."""
    headers: dict[str, None] = {}
    for _, obj in read.objects:
        headers.update(dict.fromkeys(obj))
    table = TableRead(
        headers={None: list(headers)},
        blank_rows=read.blank_lines,
        valid_encoding=read.valid_encoding,
    )
    for line, obj in read.objects:
        values: dict[str, str] = {}
        nested = False
        for key, value in obj.items():
            text, ok = _text(value)
            values[key] = text
            nested = nested or not ok
        table.rows.append(TableRow(row=line, values=values, extra_fields=nested))
    return table


def is_chat(obj: dict) -> bool:
    return "messages" in obj


def chat_pair(obj: dict) -> tuple[str, str] | str:
    """``(question, answer)`` from a chat or prompt/completion object, or why it can't be read."""
    if "messages" in obj:
        return _messages_pair(obj["messages"])
    prompt, completion = obj.get("prompt"), obj.get("completion")
    if isinstance(prompt, str) and isinstance(completion, str):
        return prompt, completion
    return (
        "needs a 'messages' list or 'prompt' and 'completion' strings; for other keys, "
        "add a 'columns' mapping to this source"
    )


def _messages_pair(messages: object) -> tuple[str, str] | str:
    if not isinstance(messages, list):
        return f"'messages' should be a list, found {_kind(messages)}"
    turns: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            return f"each message should be an object, found {_kind(message)}"
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str):
            return f"a '{role}' message has no text 'content'"
        if role == "system":
            continue  # FlipTuned uses its own fixed system prompt
        if role not in ("user", "assistant"):
            return f"unknown message role {role!r}"
        turns.append((role, content))
    if [role for role, _ in turns] != ["user", "assistant"]:
        users = sum(1 for role, _ in turns if role == "user")
        if users > 1:
            return (
                f"a conversation with {users} user turns; only single question-and-answer "
                "conversations are read, so split it into separate lines"
            )
        return "needs one 'user' message followed by one 'assistant' message"
    return turns[0][1], turns[1][1]


def _text(value: object) -> tuple[str, bool]:
    """Cell text for a JSON value, and whether it was a plain value (not an object)."""
    if value is None:
        return "", True
    if isinstance(value, str):
        return value, True
    if isinstance(value, bool):
        return ("true" if value else "false"), True
    if isinstance(value, int | float):
        return str(value), True
    if isinstance(value, list) and all(
        isinstance(v, str | int | float) and not isinstance(v, bool) for v in value
    ):
        return ", ".join(str(v) for v in value), True  # e.g. a list of tags
    return json.dumps(value, ensure_ascii=False), False


def _kind(value: object) -> str:
    if value is None:
        return "null"
    return {list: "a list", str: "a string", bool: "true/false", dict: "an object"}.get(
        type(value), "a number"
    )
