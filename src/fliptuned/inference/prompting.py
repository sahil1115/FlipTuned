"""Inference prompts (SPEC §3.1 steps 1–2): the fixed system prompt plus the conversation.

Nothing else goes in: no retrieved text, no dataset records. The system prompt must be
byte-identical to the one the model was trained with (SPEC §10.1, §11.4 parity test).
"""

from __future__ import annotations

Messages = list[dict[str, str]]


def with_task_instruction(instruction: str | None, text: str) -> str:
    """A task's user message: its instruction, a blank line, then the text. The instruction is
    fixed text from the dataset or run config, never retrieved (SPEC §3.1)."""
    return f"{instruction}\n\n{text}" if instruction else text


def chat_messages(system_prompt: str, turns: Messages) -> Messages:
    """``turns`` alternate user/assistant and end with a user turn."""
    if not turns or turns[-1].get("role") != "user":
        raise ValueError("a conversation must end with a user message")
    return [{"role": "system", "content": system_prompt}, *turns]
