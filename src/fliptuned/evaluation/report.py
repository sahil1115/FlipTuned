"""``report.md`` (SPEC §12.3–12.4): every input to the verdict, per-category results, regressions
and limitations. Statistics, item IDs and category labels only; no questions or answers."""

from __future__ import annotations

from typing import Any

from fliptuned.evaluation.checks import CHECKS
from fliptuned.evaluation.metrics import CheckSummary, EvaluationMetrics
from fliptuned.evaluation.stats import win_rate_interval
from fliptuned.evaluation.verdict import CATEGORY_MIN_ITEMS, Verdict

_SIDE_LABELS = {"base": "base", "tuned": "fine-tuned"}


def _checks_table(summary: CheckSummary) -> list[str]:
    lines = [
        "| Check | Base passed | Fine-tuned passed |",
        "|---|---|---|",
        f"| **All checks on an item** | {summary.base.passed_items}/{summary.items} "
        f"({summary.base.pass_rate:.1f}%) | {summary.tuned.passed_items}/{summary.items} "
        f"({summary.tuned.pass_rate:.1f}%) |",
    ]
    for name in sorted(set(summary.base.checks) | set(summary.tuned.checks)):
        cells = []
        for side in (summary.base, summary.tuned):
            count = side.checks.get(name)
            cells.append(f"{count.passed}/{count.applicable}" if count else "—")
        lines.append(f"| {name}: {CHECKS.get(name, '')} | {cells[0]} | {cells[1]} |")
    return lines


def win_rate_line(wins: int, losses: int) -> str:
    interval = win_rate_interval(wins, losses)
    if interval is None:
        return "- Fine-tuned share of non-tied pairs: no pair has a winner yet"
    rate, low, high = interval
    return (
        f"- Fine-tuned share of non-tied pairs: {rate:.0%} "
        f"(95% Wilson interval {low:.0%}–{high:.0%}; 50% means no difference)"
    )


WEAKER_EVIDENCE = (
    "Thresholds are lower than the standard level (50 test items, 20 decisive reviews); treat "
    "this verdict as weaker evidence."
)


def render_report(
    metrics: EvaluationMetrics,
    verdict: Verdict,
    meta: dict[str, Any],
    limitations: list[str],
    overlap: dict[str, float] | None = None,
    evidence_level: str = "standard",
    per_category: list[dict[str, Any]] | None = None,
) -> str:
    m = metrics
    out = [
        f"# Evaluation {m.evaluation_id}",
        "",
        f"- Run: `{m.run_id}`; dataset: `{m.dataset_id}` (test split)",
        f"- Model: `{meta['model']['catalog_id']}` ({meta['model']['repo']} @ "
        f"{meta['model']['revision'][:12]}) on {meta['backend']}/{meta['device']} "
        f"({meta['precision']})",
        f"- Decoding: greedy, at most {meta['generation']['max_new_tokens']} new tokens; "
        + (
            "the base model with your own system prompt, the fine-tuned model with the "
            "training one (fine-tuning vs prompting)"
            if meta.get("base_prompt") == "custom"
            else "the same system prompt for both models"
        ),
        f"- Base answers: baseline `{meta['baseline_id']}`"
        + (" (reused)" if meta.get("baseline_reused") else " (generated now)"),
        "",
        f"## Verdict: **{verdict.verdict.upper()}**",
        "",
        f"Evidence level: {evidence_level}",
        "",
    ]
    if evidence_level != "standard":
        out += [WEAKER_EVIDENCE, ""]
    out += [f"- {r}" for r in verdict.reasons] or ["- Every criterion is met."]
    if verdict.evidence_hint is not None:
        out += ["", f"More evidence: {verdict.evidence_hint.message}"]
    out += [
        "",
        "## Inputs to the verdict",
        "",
        "| Criterion | Value | Limit | Gives | Result |",
        "|---|---|---|---|---|",
    ]
    for c in verdict.criteria:
        result = "not applicable" if not c.applicable else ("met" if c.met else "**not met**")
        out.append(
            f"| {c.description} | {c.display_value} | {c.display_threshold} | {c.stage} | "
            f"{result} |"
        )
    out += [
        "",
        "## Blind review",
        "",
        f"- Test items: {m.test_items}; reviewed: {m.judged} ({m.review_coverage:.0%})",
        f"- Fine-tuned wins: {m.wins}; base wins: {m.losses}; ties: {m.ties}",
        f"- Exact two-sided sign test on {m.wins + m.losses} non-tied pairs: p = {m.sign_test_p:.4g}",
        win_rate_line(m.wins, m.losses),
        *(
            [f"- Judging consistency: {m.consistency.message}"]
            if m.consistency is not None and m.consistency.message
            else []
        ),
        "- Judgements by origin: "
        + (", ".join(f"{k} {v}" for k, v in m.judgements_by_origin.items()) or "none yet"),
        "",
        "## Per category",
        "",
        f"Categories with at least {CATEGORY_MIN_ITEMS} reviewed items count toward the verdict.",
        "",
        "| Category | Items | Reviewed | Fine-tuned wins | Base wins | Ties | (losses − wins) / reviewed |",
        "|---|---|---|---|---|---|---|",
    ]
    for cat in m.categories:
        share = cat.net_loss_share
        out.append(
            f"| {cat.category} | {cat.items} | {cat.judged} | {cat.wins} | {cat.losses} | "
            f"{cat.ties} | {'—' if share is None else f'{share:.0%}'} |"
        )
    if per_category and len(per_category) > 1:
        out += [
            "",
            "## Per task: automatic checks and word overlap",
            "",
            "| Task | Items | Checks passed (base → tuned) | Word overlap (base → tuned) |",
            "|---|---|---|---|",
        ]
        for row in per_category:
            words = (
                "—"
                if row["base_overlap"] is None
                else f"{row['base_overlap']:.2f} → {row['tuned_overlap']:.2f}"
            )
            out.append(
                f"| {row['category']} | {row['items']} | {row['base_pass']:.1f}% → "
                f"{row['tuned_pass']:.1f}% | {words} |"
            )
    out += ["", "## Automatic checks (test set)", "", *_checks_table(m.deterministic), ""]
    out += ["## General-regression set", ""]
    if m.regression_set is None:
        out += ["Not run (`include_regression_set: false`).", ""]
    else:
        out += [*_checks_table(m.regression_set), ""]
    out += ["## Regressions", ""]
    if m.regressions:
        out += [
            "Items where the fine-tuned answer failed a check the base answer passed:",
            "",
            "| Set | Item | Checks |",
            "|---|---|---|",
        ]
        out += [
            f"| {r.set} | `{r.item_id}` | {', '.join(r.failed_checks)} |" for r in m.regressions
        ]
    else:
        out.append("None: the fine-tuned answers pass every check the base answers pass.")
    out += ["", "## Word overlap with the approved answers", ""]
    if overlap is None:
        out.append("Not available (no reference answers).")
    else:
        out.append(
            f"Mean token F1 over {int(overlap['items'])} test items: base "
            f"{overlap['base']:.2f}, fine-tuned {overlap['tuned']:.2f}. This measures "
            "similarity of wording to the approved answers, not correctness, and does not "
            "affect the verdict."
        )
    out += ["", "## Limitations", ""]
    out += [f"- {line}" for line in limitations]
    out += [
        "",
        "## Generation",
        "",
        "| Model | Items | Finish reasons | Tokens generated | Seconds |",
        "|---|---|---|---|---|",
    ]
    for side, stats in m.generation.items():
        reasons = ", ".join(f"{k} {v}" for k, v in stats.finish_reasons.items())
        out.append(
            f"| {_SIDE_LABELS[side]} | {stats.items} | {reasons} | {stats.completion_tokens} | "
            f"{stats.seconds:g} |"
        )
    return "\n".join(out) + "\n"
