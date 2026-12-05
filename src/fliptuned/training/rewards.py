"""Verifiable rewards for GRPO (RLVR): deterministic checks of a generated answer against the
approved answer. Nothing here runs generated code, opens files or uses the network; Python and
JSON blocks are parsed only, with the same checks as evaluation (evaluation/checks.py)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from fliptuned.errors import ConfigError
from fliptuned.evaluation.checks import expectations_from_reference, run_checks
from fliptuned.evaluation.similarity import token_f1

RewardFn = Callable[..., list[float]]


def completion_text(completion: Any) -> str:
    """TRL passes conversational completions as [{"role": "assistant", "content": ...}]."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content") or "")
    return ""


def _check_reward(name: str, checks: tuple[str, ...]) -> RewardFn:
    """1.0 when every applicable named check passes; a check that doesn't apply counts as passed."""

    def reward(
        prompts: Sequence[Any], completions: Sequence[Any], reference: Sequence[str], **_: Any
    ) -> list[float]:
        out = []
        for completion, ref in zip(completions, reference, strict=True):
            text = completion_text(completion)
            results = run_checks(text, "stop", expectations_from_reference(ref))
            passed = {r.name: r.passed for r in results}
            out.append(1.0 if all(passed[c] for c in checks if c in passed) else 0.0)
        return out

    reward.__name__ = f"{name}_reward"
    return reward


format_reward = _check_reward("format", ("non_empty", "has_code_block", "fences_closed"))
syntax_reward = _check_reward("syntax", ("syntax",))
language_reward = _check_reward("language", ("code_language",))
no_repetition_reward = _check_reward("no_repetition", ("no_repetition",))


def reference_f1_reward(
    prompts: Sequence[Any], completions: Sequence[Any], reference: Sequence[str], **_: Any
) -> list[float]:
    """Word overlap (token F1) with the approved answer."""
    return [
        token_f1(completion_text(c), ref) for c, ref in zip(completions, reference, strict=True)
    ]


def length_reward(
    prompts: Sequence[Any], completions: Sequence[Any], reference: Sequence[str], **_: Any
) -> list[float]:
    """1.0 up to twice the approved answer's length (+200 characters), then falling to 0."""
    out = []
    for c, ref in zip(completions, reference, strict=True):
        text, limit = completion_text(c), 2 * len(ref) + 200
        out.append(1.0 if len(text) <= limit else max(0.0, 1.0 - (len(text) - limit) / limit))
    return out


REWARDS: dict[str, RewardFn] = {
    "format": format_reward,
    "syntax": syntax_reward,
    "language": language_reward,
    "no_repetition": no_repetition_reward,
    "reference_f1": reference_f1_reward,
    "length": length_reward,
}


def selected_rewards(weights: Any) -> tuple[list[RewardFn], list[float]]:
    """The reward functions with a weight above 0, and their weights, in REWARDS order."""
    pairs = [
        (fn, float(getattr(weights, name)))
        for name, fn in REWARDS.items()
        if float(getattr(weights, name)) > 0
    ]
    if not pairs:
        raise ConfigError(
            "Every GRPO reward weight is 0, so there is nothing to learn from.",
            hint="Give at least one of grpo.rewards a weight above 0.",
        )
    return [fn for fn, _ in pairs], [w for _, w in pairs]
