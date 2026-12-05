"""Verifiable rewards for GRPO (RLVR): pure functions; they never run generated code."""

from __future__ import annotations

from pathlib import Path

import pytest

from fliptuned.config.models import GrpoRewardWeights
from fliptuned.errors import ConfigError
from fliptuned.training.rewards import (
    completion_text,
    format_reward,
    language_reward,
    length_reward,
    no_repetition_reward,
    reference_f1_reward,
    selected_rewards,
    syntax_reward,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "fliptuned"
PY_REF = "Use this:\n```python\nprint(1)\n```"


def chat(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text}]


def test_completion_text_forms() -> None:
    assert completion_text("plain") == "plain"
    assert completion_text(chat("hi")) == "hi"
    assert completion_text(None) == "" and completion_text([]) == ""


def test_format_reward() -> None:
    assert format_reward([None], [chat("no code here")], [PY_REF]) == [0.0]
    assert format_reward([None], [chat("```python\nx = 1\n```")], [PY_REF]) == [1.0]
    assert format_reward([None], [chat("")], ["plain answer"]) == [0.0]


def test_syntax_and_language_rewards() -> None:
    broken = chat("```python\ndef f(:\n```")
    assert syntax_reward([None], [broken], [PY_REF]) == [0.0]
    assert syntax_reward([None], [chat("just words")], ["just words"]) == [1.0]
    js = chat("```javascript\nlet x = 1\n```")
    assert language_reward([None], [js], [PY_REF]) == [0.0]
    assert language_reward([None], [chat("```python\nx = 1\n```")], [PY_REF]) == [1.0]


def test_overlap_length_and_repetition() -> None:
    assert reference_f1_reward([None], ["same words here"], ["same words here"]) == [1.0]
    (score,) = reference_f1_reward([None], ["other text"], ["same words here"])
    assert 0.0 <= score < 1.0
    assert length_reward([None], ["x" * 10_000], ["short"]) == [0.0]
    assert length_reward([None], ["short"], ["short"]) == [1.0]
    looping = chat("again " * 200)
    assert no_repetition_reward([None], [looping], ["fine"]) == [0.0]


def test_selected_rewards() -> None:
    funcs, weights = selected_rewards(GrpoRewardWeights(language=0, length=0))
    assert [f.__name__ for f in funcs] == [
        "format_reward",
        "syntax_reward",
        "no_repetition_reward",
        "reference_f1_reward",
    ]
    assert weights == [1.0, 1.0, 0.5, 1.0]
    zero = GrpoRewardWeights(
        format=0, syntax=0, language=0, no_repetition=0, reference_f1=0, length=0
    )
    with pytest.raises(ConfigError, match="nothing to learn"):
        selected_rewards(zero)


def test_rewards_never_run_code() -> None:
    source = (SRC / "training" / "rewards.py").read_text(encoding="utf-8")
    for banned in ("subprocess", "exec(", "eval(", "os.system", "open(", "socket", "importlib"):
        assert banned not in source, banned
