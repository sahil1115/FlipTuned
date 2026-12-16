"""Evaluation (SPEC §12): sign test, deterministic checks, verdict branches, blind review,
judgements (one at a time and from the review sheet), scoring and artifacts.

The service tests use a fake backend and a fake finished run, so nothing is downloaded.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from collections import Counter
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from fliptuned.cli import app
from fliptuned.config.app_home import AppPaths
from fliptuned.config.models import AcceptanceCriteria, Backend, EvaluateConfig
from fliptuned.errors import ConfigError, FlipTunedError, NotAvailableError
from fliptuned.evaluation.blinding import (
    draw_a_model,
    parse_judgement,
    pick_repeats,
    repeat_id,
    repeated_item,
    swapped,
    unblind,
)
from fliptuned.evaluation.checks import (
    Expectations,
    code_blocks,
    expectations_from_reference,
    run_checks,
)
from fliptuned.evaluation.metrics import GenerationStats, judging_consistency
from fliptuned.evaluation.regression import load_regression_set
from fliptuned.evaluation.report import win_rate_line
from fliptuned.evaluation.similarity import mean_overlap, token_f1
from fliptuned.evaluation.stats import (
    pairs_needed,
    sign_test,
    sign_test_power,
    win_rate_interval,
)
from fliptuned.evaluation.verdict import CategoryResult, VerdictInputs, decide
from fliptuned.jobs.worker import CANCEL_FILE, job_dir
from fliptuned.registry import repositories
from fliptuned.registry.db import connect
from fliptuned.services import evaluation
from fliptuned.services import jobs as jobs_service
from fliptuned.services.datasets import (
    BuildDatasetRequest,
    build_dataset,
    read_index,
)
from fliptuned.training.backends.base import GenerationConfig, GenerationResult, LoadedModel
from tests.helpers.pipeline import (
    SAMPLE_DATASET,
    dataset_config,
    ingest_samples,
    use_fake_tokenizer,
)
from tests.helpers.runs import make_run

SRC = Path(__file__).resolve().parents[2] / "src" / "fliptuned"
runner = CliRunner()

# --------------------------------------------------------------------------- sign test


@pytest.mark.parametrize(
    ("wins", "losses", "expected"),
    [
        (15, 5, 2 * 21700 / 2**20),  # = 0.0414: sum of C(20, 0..5) = 21700
        (14, 6, 2 * 60460 / 2**20),  # = 0.1153: sum of C(20, 0..6) = 60460
        (9, 1, 2 * 11 / 2**10),  # = 0.0215
        (10, 0, 2 / 2**10),
        (3, 0, 0.25),
        (5, 5, 1.0),
        (0, 0, 1.0),
        (1, 0, 1.0),
    ],
)
def test_sign_test_known_values(wins: int, losses: int, expected: float) -> None:
    assert sign_test(wins, losses) == pytest.approx(expected, rel=1e-12)
    assert sign_test(losses, wins) == sign_test(wins, losses)  # two-sided


def test_sign_test_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        sign_test(-1, 3)


def test_win_rate_interval_known_values() -> None:
    rate, low, high = win_rate_interval(40, 10)
    assert rate == 0.8 and low == pytest.approx(0.6696, abs=1e-3)
    assert high == pytest.approx(0.8876, abs=1e-3)
    rate, low, high = win_rate_interval(0, 10)
    assert (rate, low) == (0.0, 0.0) and high == pytest.approx(0.2775, abs=1e-3)
    assert win_rate_interval(0, 0) is None
    with pytest.raises(ValueError):
        win_rate_interval(-1, 3)


def test_report_win_rate_line() -> None:
    assert win_rate_line(40, 10).endswith(
        "80% (95% Wilson interval 67%–89%; 50% means no difference)"
    )
    assert "no pair has a winner yet" in win_rate_line(0, 0)


def test_token_f1_and_mean_overlap() -> None:
    assert token_f1("Use a list.", "use a LIST.") == 1.0
    assert token_f1("alpha beta", "gamma delta") == 0.0
    assert token_f1("a b c", "a b d") == pytest.approx(2 / 3)
    assert token_f1("", "") == 1.0 and token_f1("", "x") == 0.0
    rows = [
        {"reference": "a b c", "base": {"output": "x y z"}, "tuned": {"output": "a b c"}},
        {"reference": None, "base": {"output": "q"}, "tuned": {"output": "q"}},
    ]
    assert mean_overlap(rows) == {"items": 1, "base": 0.0, "tuned": 1.0}
    assert mean_overlap(rows[1:]) is None


def test_cut_off_answers_are_a_stated_limitation() -> None:
    def stats(cut: int) -> GenerationStats:
        reasons = {"length": cut, "stop": 10 - cut} if cut else {"stop": 10}
        return GenerationStats(items=10, finish_reasons=reasons, completion_tokens=100, seconds=1.0)

    assert evaluation._cut_off_note({"base": stats(0), "tuned": stats(0)}, 512) is None
    note = evaluation._cut_off_note({"base": stats(2), "tuned": stats(0)}, 512)
    assert note is not None and note.startswith("2 base and 0 fine-tuned") and "512" in note


# --------------------------------------------------------------------------- checks

GOOD_PY = "Use this:\n\n```python\ndef add(a, b):\n    return a + b\n```\n"


def _by_name(results) -> dict[str, bool]:
    return {r.name: r.passed for r in results}


def test_code_blocks_parse_fences_and_languages() -> None:
    text = "a\n```py\nx = 1\n```\n~~~~json\n{}\n~~~~\n````\nnested ``` inside\n````\n```sh\necho"
    blocks = code_blocks(text)
    assert [(b.language, b.closed) for b in blocks] == [
        ("python", True),
        ("json", True),
        ("", True),
        ("bash", False),
    ]
    assert blocks[2].code == "nested ``` inside"
    assert code_blocks("```python\r\nx = 1\r\n```\r\n")[0].code == "x = 1"


def test_checks_on_a_good_answer() -> None:
    expect = expectations_from_reference("```python\npass\n```")
    assert (expect.code, expect.language) == (True, "python")
    results = run_checks(GOOD_PY, "stop", expect)
    assert _by_name(results) == {
        "non_empty": True,
        "not_truncated": True,
        "no_repetition": True,
        "has_code_block": True,
        "code_language": True,
        "fences_closed": True,
        "syntax": True,
    }


def test_checks_find_problems_without_quoting_text() -> None:
    expect = Expectations(code=True, language="python")
    bad = "```python\ndef add(a, b)\n    return a + b\n```"
    results = run_checks(bad, "length", expect)
    named = _by_name(results)
    assert named["syntax"] is False and named["not_truncated"] is False
    syntax = next(r for r in results if r.name == "syntax")
    assert syntax.detail == "python block 1: line 1" and "return" not in syntax.detail
    assert _by_name(run_checks("", "stop", expect))["non_empty"] is False
    assert _by_name(run_checks("plain text", "stop", expect))["has_code_block"] is False
    js_only = _by_name(run_checks("```js\nlet x = 1\n```", "stop", expect))
    assert js_only["code_language"] is False and "syntax" not in js_only  # no JS parser
    unclosed = _by_name(run_checks("```python\nx = 1\n", "stop", expect))
    assert unclosed["fences_closed"] is False
    assert (
        _by_name(run_checks('```json\n{"a": 1,}\n```', "stop", Expectations()))["syntax"] is False
    )


def test_checks_never_run_code(tmp_path: Path) -> None:
    marker = tmp_path / "ran.txt"
    code = f"```python\nopen({str(marker)!r}, 'w').write('x')\n```"
    assert _by_name(run_checks(code, "stop", Expectations(code=True)))["syntax"] is True
    assert not marker.exists()


@pytest.mark.parametrize(
    ("text", "repetitive"),
    [
        ("the answer " * 30, True),
        ("\n".join(["print('hello world')"] * 10), True),
        ("intro\n" + "x = compute(1)\n" * 7 + "done", True),
        ("| a | b |\n|---|---|---|---|---|---|---|\n| 1 | 2 |", False),
        ("}\n" * 12, False),
        (GOOD_PY, False),
        ("Line one.\nLine two.\nLine three.", False),
    ],
)
def test_repetition_check(text: str, repetitive: bool) -> None:
    passed = _by_name(run_checks(text, "stop", Expectations()))["no_repetition"]
    assert passed is not repetitive


def test_required_and_forbidden_patterns_search_code_when_code_expected() -> None:
    expect = Expectations(code=True, required=[r"json\.loads\("], forbidden=[r"\beval\("])
    answer = "Never call eval() on input.\n```python\nimport json\njson.loads(text)\n```"
    named = _by_name(run_checks(answer, "stop", expect))
    assert named["required_patterns"] is True and named["forbidden_patterns"] is True
    unsafe = "```python\nvalue = eval(text)\n```"
    named = _by_name(run_checks(unsafe, "stop", expect))
    assert named["required_patterns"] is False and named["forbidden_patterns"] is False


def test_regression_set_is_bundled_and_valid() -> None:
    reg = load_regression_set()
    assert 18 <= len(reg.items) <= 25
    assert len({i.id for i in reg.items}) == len(reg.items)
    for item in reg.items:
        assert item.prompt.strip()
        assert not item.expect.code or item.expect.language, item.id
    good = (
        "```python\ndef is_palindrome(text: str) -> bool:\n"
        "    s = [c.lower() for c in text if c.isalnum()]\n    return s == s[::-1]\n```"
    )
    first = reg.items[0]
    assert all(r.passed for r in run_checks(good, "stop", first.expect.expectations()))


def test_evaluation_code_has_no_execution_paths() -> None:
    """Deterministic checks parse code; nothing in evaluation runs it (SPEC §12.2, v1)."""
    files = [*sorted((SRC / "evaluation").glob("*.py")), SRC / "services" / "evaluation.py"]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"exec", "eval", "compile", "__import__"}, path
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not any(n.split(".")[0] in {"subprocess", "runpy"} for n in names), path


# --------------------------------------------------------------------------- blinding helpers


def test_blinding_helpers() -> None:
    draws = {draw_a_model(1234, "ev_1", f"qa_{i}") for i in range(40)}
    assert draws == {"base", "tuned"}
    assert draw_a_model(1234, "ev_1", "qa_1") == draw_a_model(1234, "ev_1", "qa_1")
    assert [parse_judgement(w) for w in ("A", " b ", "TIE", "1", "2", "3", "x", "")] == [
        "A",
        "B",
        "tie",
        "A",
        "B",
        "tie",
        None,
        None,
    ]
    assert unblind("A", "tuned") == "tuned" and unblind("B", "tuned") == "base"
    assert unblind("A", "base") == "base" and unblind("B", "base") == "tuned"
    assert unblind("tie", "base") == "tie"


def test_consistency_repeats_helpers() -> None:
    ids = [f"qa_{n}" for n in range(20)]
    picked = pick_repeats(1234, "ev_1", ids, 3)
    assert len(picked) == 3 and picked == [i for i in ids if i in picked]  # original order
    assert pick_repeats(1234, "ev_1", ids, 3) == picked  # seeded
    assert pick_repeats(1234, "ev_2", ids, 3) != picked
    assert pick_repeats(1234, "ev_1", ids, 0) == [] and len(pick_repeats(1, "e", ids[:2], 5)) == 2
    assert repeated_item(repeat_id("qa_1")) == "qa_1" and repeated_item("qa_1") is None
    assert swapped("base") == "tuned" and swapped("tuned") == "base"

    assert judging_consistency([], {"qa_1": "tuned"}) is None
    pending = judging_consistency(["rp_qa_1"], {"qa_1": "tuned"})
    assert pending is not None and (pending.compared, pending.message) == (0, None)
    outcomes = {"qa_1": "tuned", "rp_qa_1": "tuned", "qa_2": "tie", "rp_qa_2": "base"}
    mixed = judging_consistency(["rp_qa_1", "rp_qa_2"], outcomes)
    assert (mixed.repeats, mixed.compared, mixed.agreed) == (2, 2, 1)
    assert "only your first judgement counts" in mixed.message


# --------------------------------------------------------------------------- verdict branches


def _inputs(**overrides) -> VerdictInputs:
    data = dict(
        test_items=60,
        judged=60,
        wins=40,
        losses=10,
        ties=10,
        categories=[
            CategoryResult(category="python", items=30, judged=30, wins=20, losses=5, ties=5),
            CategoryResult(category="sql", items=30, judged=30, wins=20, losses=5, ties=5),
        ],
        deterministic_pass_base=80.0,
        deterministic_pass_tuned=80.0,
        regression_pass_base=70.0,
        regression_pass_tuned=70.0,
    )
    data.update(overrides)
    return VerdictInputs(**data)


SMALL_LOSING_CATEGORY = CategoryResult(
    category="bash", items=10, judged=10, wins=1, losses=5, ties=4
)


@pytest.mark.parametrize(
    ("overrides", "verdict", "unmet"),
    [
        ({}, "accepted", []),
        ({"test_items": 40, "judged": 40}, "inconclusive", ["test_items"]),
        ({"judged": 59}, "inconclusive", ["review_coverage"]),
        ({"wins": 12, "losses": 5, "ties": 43}, "inconclusive", ["non_tied_pairs"]),
        # inconclusive is decided before rejected
        (
            {"test_items": 10, "judged": 10, "wins": 1, "losses": 9, "ties": 0},
            "inconclusive",
            ["test_items", "non_tied_pairs"],
        ),
        ({"wins": 25, "losses": 25}, "rejected", ["more_wins_than_losses", "sign_test"]),
        ({"wins": 28, "losses": 22}, "rejected", ["sign_test"]),
        ({"categories": [SMALL_LOSING_CATEGORY]}, "rejected", ["category_net_loss:bash"]),
        ({"deterministic_pass_tuned": 77.5}, "rejected", ["deterministic_drop"]),
        ({"deterministic_pass_tuned": 78.0}, "accepted", []),  # exactly the 2-point limit
        ({"regression_pass_tuned": 64.0}, "rejected", ["regression_drop"]),
        ({"regression_pass_base": None, "regression_pass_tuned": None}, "accepted", []),
    ],
)
def test_verdict_branches(overrides: dict, verdict: str, unmet: list[str]) -> None:
    result = decide(_inputs(**overrides), AcceptanceCriteria())
    assert result.verdict == verdict
    stage_unmet = [c.name for c in result.criteria if c.applicable and not c.met]
    if verdict == "inconclusive":
        stage_unmet = [
            n for n in stage_unmet if n in {"test_items", "review_coverage", "non_tied_pairs"}
        ]
    assert stage_unmet == unmet
    assert len(result.reasons) == len(unmet)


def test_per_category_checks_and_report_table() -> None:
    from fliptuned.evaluation.metrics import per_category_checks

    def side(passed: bool, output: str) -> dict:
        return {
            "output": output,
            "passed": passed,
            "checks": [{"name": "non_empty", "passed": passed}],
        }

    rows = [
        {
            "category": "sql",
            "reference": "select 1",
            "base": side(False, ""),
            "tuned": side(True, "select 1"),
        },
        {
            "category": "sql",
            "reference": "select 2",
            "base": side(True, "x"),
            "tuned": side(True, "select 2"),
        },
        {"category": None, "reference": "hi", "base": side(True, "hi"), "tuned": side(True, "hi")},
    ]
    result = per_category_checks(rows)
    assert [(r["category"], r["items"]) for r in result] == [("(none)", 1), ("sql", 2)]
    sql = result[1]
    assert (sql["base_pass"], sql["tuned_pass"]) == (50.0, 100.0) and sql["tuned_overlap"] == 1.0
    assert sql["base_overlap"] is not None


def test_evidence_levels_set_thresholds() -> None:
    standard = EvaluateConfig()
    assert standard.evidence_level == "standard"
    assert (standard.acceptance.min_test_items, standard.acceptance.min_non_tied_pairs) == (50, 20)

    small = EvaluateConfig.model_validate({"evidence_level": "small_dataset"})
    assert (small.acceptance.min_test_items, small.acceptance.min_non_tied_pairs) == (20, 10)
    assert small.acceptance.sign_test_alpha == 0.05  # still needs 9 wins of 10 decisive reviews

    # a named level wins over values written under acceptance
    named = EvaluateConfig.model_validate(
        {"evidence_level": "standard", "acceptance": {"min_test_items": 5}}
    )
    assert named.acceptance.min_test_items == 50

    custom = EvaluateConfig.model_validate(
        {"evidence_level": "custom", "acceptance": {"min_test_items": 30}}
    )
    assert custom.acceptance.min_test_items == 30

    # configs saved before evidence levels existed keep their thresholds
    old = EvaluateConfig.model_validate({"acceptance": {"min_test_items": 10}})
    assert old.evidence_level == "custom" and old.acceptance.min_test_items == 10
    old_default = EvaluateConfig.model_validate({"acceptance": {"min_test_items": 50}})
    assert old_default.evidence_level == "standard"
    # round trip through the stored JSON keeps the level and values
    again = EvaluateConfig.model_validate(small.model_dump(mode="json"))
    assert again == small


def test_verdict_reports_every_input() -> None:
    result = decide(
        _inputs(regression_pass_base=None, regression_pass_tuned=None), AcceptanceCriteria()
    )
    names = [c.name for c in result.criteria]
    assert names == [
        "test_items",
        "review_coverage",
        "non_tied_pairs",
        "more_wins_than_losses",
        "sign_test",
        "category_net_loss:python",
        "category_net_loss:sql",
        "deterministic_drop",
        "regression_drop",
    ]
    regression = result.criteria[-1]
    assert not regression.applicable and regression.display_value == "not run"
    assert result.sign_test_p == sign_test(40, 10)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("n", [1, 5, 6, 20, 57, 120])
@pytest.mark.parametrize("rate", [0.55, 0.75, 0.95])
def test_sign_test_power_matches_brute_force(n: int, rate: float, alpha: float) -> None:
    brute = sum(
        math.comb(n, k) * rate**k * (1 - rate) ** (n - k)
        for k in range(n + 1)
        if k > n - k and sign_test(k, n - k) < alpha
    )
    assert sign_test_power(n, rate, alpha) == pytest.approx(brute, abs=1e-12)


def test_pairs_needed_known_values() -> None:
    # Normal-approximation sample sizes for 80% power at alpha 0.05 are about 785, 194, 47:
    # the exact discrete test needs a few more.
    assert [pairs_needed(r, 0.05) for r in (0.55, 0.6, 0.7, 0.8, 0.9)] == [786, 199, 49, 20, 12]
    assert pairs_needed(0.5, 0.05) is None and pairs_needed(0.501, 0.05) is None
    assert pairs_needed(0.9, 0.05, limit=5) is None
    n = pairs_needed(0.7, 0.05)
    assert (
        sign_test_power(n, 0.7, 0.05)
        >= 0.8
        > max(sign_test_power(m, 0.7, 0.05) for m in range(1, n))
    )


def test_evidence_hint_only_when_more_reviews_could_help() -> None:
    criteria = AcceptanceCriteria()
    # Ahead, but the sign test isn't clear yet: 28 wins, 22 losses, 10 ties.
    hint = decide(_inputs(wins=28, losses=22), criteria).evidence_hint
    assert hint is not None and hint.decided_pairs_now == 50
    assert hint.win_rate == pytest.approx(29 / 52)
    assert hint.decided_pairs_needed == pairs_needed(29 / 52, 0.05)
    assert hint.test_items_needed == math.ceil(hint.decided_pairs_needed / (50 / 60))
    assert "at your tie rate" in hint.message and "this evaluation has 60" in hint.message
    # Too few test items, clearly ahead: the minimums apply.
    small = decide(
        _inputs(test_items=12, judged=12, wins=8, losses=1, ties=3), criteria
    ).evidence_hint
    assert small is not None and small.decided_pairs_needed == 20
    assert small.test_items_needed == 50 and "rough" in small.message
    # A lead too small to confirm.
    close = decide(_inputs(wins=26, losses=24), criteria).evidence_hint
    assert close is not None and close.decided_pairs_needed is None
    assert close.test_items_needed is None and "more than 1000" in close.message
    # No hint: accepted, not ahead, nothing reviewed, or a criterion more reviews can't fix.
    assert decide(_inputs(), criteria).evidence_hint is None
    assert decide(_inputs(wins=25, losses=25), criteria).evidence_hint is None
    assert decide(_inputs(judged=0, wins=0, losses=0, ties=0), criteria).evidence_hint is None
    category = _inputs(wins=28, losses=22, categories=[SMALL_LOSING_CATEGORY])
    assert decide(category, criteria).evidence_hint is None


def test_small_categories_do_not_count() -> None:
    tiny = CategoryResult(category="go", items=4, judged=4, wins=0, losses=4, ties=0)
    result = decide(_inputs(categories=[tiny]), AcceptanceCriteria())
    assert result.verdict == "accepted"
    assert not any(c.name.startswith("category_net_loss") for c in result.criteria)


def test_missing_review_coverage_is_inconclusive_even_when_winning() -> None:
    result = decide(_inputs(judged=30, wins=30, losses=0, ties=0), AcceptanceCriteria())
    assert result.verdict == "inconclusive"
    assert result.reasons == ["Not met: At least 100% of test pairs reviewed."]


# --------------------------------------------------------------------------- service (fake model)

ALPHA = "alpha answer\n```python\ndef f(:\n```"  # base: syntax error
OMEGA = "=omega answer\n```python\ndef f():\n    return 1\n```"  # fine-tuned; starts with "="


class FakeBackend:
    name = Backend.HF_PEFT

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.system_prompts: list[tuple[str, str]] = []  # (side, system prompt) per call
        self.unloaded = 0
        self.on_call = None

    def generate(self, loaded, messages, config: GenerationConfig) -> GenerationResult:
        side = "tuned" if loaded.adapter_path is not None else "base"
        assert len(messages) == 2 and messages[0]["role"] == "system"
        self.calls.append((side, messages[1]["content"]))
        self.system_prompts.append((side, messages[0]["content"]))
        if self.on_call:
            self.on_call(len(self.calls))
        return GenerationResult(
            text=OMEGA if side == "tuned" else ALPHA,
            prompt_tokens=7,
            completion_tokens=5,
            finish_reason="stop",
            seconds=0.01,
        )

    def unload(self, loaded) -> None:
        self.unloaded += 1

    def artifact_format(self) -> str:
        return "peft_lora_safetensors"

    def versions(self) -> dict:
        return {"torch": "fake"}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    backend = FakeBackend()

    def load(entry, selection, *, allow_download=False, adapter_path=None):
        return backend, LoadedModel(
            backend=selection.backend,
            entry=entry,
            selection=selection,
            model_dir=Path("."),
            adapter_path=adapter_path,
            model=None,
            tokenizer=None,
            template_checksum="c" * 64,
        )

    monkeypatch.setattr(evaluation, "load_model", load)
    return backend


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    use_fake_tokenizer(monkeypatch)
    home = tmp_path / "home"
    ingest_samples(home)
    build_dataset(BuildDatasetRequest(config_path=str(SAMPLE_DATASET), home=str(home)))
    return home


def small_config(tmp_path: Path, **acceptance) -> str:
    """Acceptance criteria scaled to the 14-item fixture test set."""
    data = {"kind": "evaluate", "acceptance": {"min_test_items": 10, "min_non_tied_pairs": 10}}
    data["acceptance"].update(acceptance)
    path = tmp_path / "evaluate.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def run_evaluation(home: Path, run_id: str, config: str | None = None, **kw):
    start = evaluation.start_evaluation(
        evaluation.EvaluateRequest(home=str(home), run_id=run_id, config_path=config, **kw),
        detach=False,
    )
    assert start.job.holds_model_lock and start.job.type == "evaluate"
    info = jobs_service.run_inline(str(home), start.job.id)
    assert info.status == "succeeded", jobs_service.job_error(str(home), start.job.id)
    return jobs_service.job_result(str(home), start.job.id, evaluation.EvaluationOutcome)


def test_evaluation_job_writes_artifacts(home: Path, fake: FakeBackend) -> None:
    run_id = make_run(home)
    outcome = run_evaluation(home, run_id)
    folder = Path(outcome.eval_dir)
    assert folder.parent.name == "evaluation" and folder.parent.parent.name == run_id
    for name in ("results.jsonl", "metrics.json", "review_sheet.csv", "report.md", "verdict.json"):
        assert (folder / name).exists(), name
    assert outcome.test_items == 14 and outcome.regression_items == 20
    assert not outcome.baseline_reused and outcome.baseline_id.startswith("bl_")

    # base: 14 test + 20 regression; fine-tuned: the same; models released in between
    assert [side for side, _ in fake.calls].count("base") == 34
    assert [side for side, _ in fake.calls].count("tuned") == 34
    assert fake.unloaded == 2

    score = outcome.score
    assert score.verdict == "inconclusive" and score.judged == 0
    assert any("reviewed" in r for r in score.reasons)
    assert score.deterministic_pass_base == 0.0  # every base answer has a syntax error
    assert score.deterministic_pass_tuned >= score.deterministic_pass_base
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert meta["generation"] == {"max_new_tokens": 512, "decoding": "greedy"}
    assert meta["backend"] == "hf_peft" and meta["model"]["template_checksum"] == "c" * 64
    verdict = json.loads((folder / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "inconclusive" and verdict["inputs"]["test_items"] == 14
    info = evaluation.get_evaluation(str(home), outcome.evaluation_id)
    # 14 test pairs to review, plus 2 repeated with A and B swapped (a fifth of 14)
    assert (info.status, info.verdict, info.total, info.judged) == ("ready", "inconclusive", 16, 0)
    assert meta["consistency_repeats"] == 2 and outcome.score.consistency.compared == 0

    # A second evaluation reuses the saved baseline and notes the shared test items.
    again = run_evaluation(home, run_id)
    assert again.baseline_reused and again.baseline_id == outcome.baseline_id
    assert [side for side, _ in fake.calls].count("base") == 34 + 20  # regression set only
    assert (
        again.score.prior_exposure_note
        and "1 earlier evaluation" in again.score.prior_exposure_note
    )
    assert outcome.score.prior_exposure_note is None


EXTRA_QUESTIONS = [
    "How should I profile a slow PostgreSQL query, step by step?",
    "What is a good naming scheme for feature flags in a large codebase?",
]


def extra_config(tmp_path: Path, questions: list[str]) -> str:
    path = Path(small_config(tmp_path))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["extra_questions"] = questions
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def test_extra_questions_join_the_review_and_verdict(
    home: Path, fake: FakeBackend, tmp_path: Path
) -> None:
    run_id = make_run(home)
    outcome = run_evaluation(home, run_id, extra_config(tmp_path, EXTRA_QUESTIONS))
    assert outcome.test_items == 16
    sides = [side for side, _ in fake.calls]
    assert sides.count("base") == sides.count("tuned") == 14 + 2 + 20
    folder = Path(outcome.eval_dir)
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text("utf-8").splitlines()]
    extras = [r for r in rows if r.get("extra")]
    assert [(r["question"], r["category"], r["reference"], r["position"]) for r in extras] == [
        (EXTRA_QUESTIONS[0], "extra", None, 15),
        (EXTRA_QUESTIONS[1], "extra", None, 16),
    ]
    assert all(r["set"] == "test" and r["item_id"].startswith("xq_") for r in extras)
    assert json.loads((folder / "metadata.json").read_text("utf-8"))["extra_items"] == 2
    assert any("2 extra question(s)" in line for line in outcome.score.limitations)
    _, sheet_rows = _read_sheet(folder / "review_sheet.csv")
    assert [r["reference_answer"] for r in sheet_rows if r["item_id"].startswith("xq_")] == [
        "",
        "",
    ]

    # Every pair judged for the base model: the extras count, but never become KTO examples.
    eval_id = outcome.evaluation_id
    seen_extra = 0
    while (
        pair := evaluation.review_queue(
            evaluation.ReviewRequest(home=str(home), evaluation_id=eval_id)
        ).pair
    ) is not None:
        if pair.item_id.startswith("xq_"):
            seen_extra += 1
            assert pair.reference is None and pair.category == "extra"
        evaluation.judge(
            evaluation.JudgeRequest(
                home=str(home),
                evaluation_id=eval_id,
                item_id=pair.item_id,
                judgement="B" if "omega" in pair.answer_a else "A",
            )
        )
    assert seen_extra == 2
    score = evaluation.score_evaluation(
        evaluation.ScoreRequest(home=str(home), evaluation_id=eval_id)
    )
    assert (score.test_items, score.losses) == (16, 16)
    assert "extra" in {c.category for c in score.categories}
    losses = evaluation.judged_losses(AppPaths(home), eval_id)
    assert len(losses) == 14 and not any(x.record_id.startswith("xq_") for x in losses)

    # The base answers to extra questions aren't cached in the baseline.
    again = run_evaluation(home, run_id, extra_config(tmp_path, EXTRA_QUESTIONS))
    assert again.baseline_reused
    assert [side for side, _ in fake.calls].count("base") == 36 + 2 + 20


def test_base_model_with_your_own_system_prompt(
    home: Path, fake: FakeBackend, tmp_path: Path
) -> None:
    run_id = make_run(home)
    plain = run_evaluation(home, run_id)
    training_prompt = fake.system_prompts[0][1]
    fake.calls.clear()
    fake.system_prompts.clear()

    path = Path(extra_config(tmp_path, EXTRA_QUESTIONS[:1]))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["base_system_prompt"] = "  Answer like our team: short, typed, tested.  "
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    custom = run_evaluation(home, run_id, str(path))

    prompts = Counter(fake.system_prompts)
    mine = "Answer like our team: short, typed, tested."
    # base: 14 test items + 1 extra with your prompt; 20 general prompts with the training one
    assert prompts[("base", mine)] == 15 and prompts[("base", training_prompt)] == 20
    assert prompts[("tuned", training_prompt)] == 35 and len(prompts) == 3
    assert not custom.baseline_reused and custom.baseline_id != plain.baseline_id
    meta = json.loads((Path(custom.eval_dir) / "metadata.json").read_text("utf-8"))
    assert meta["base_prompt"] == "custom"
    assert meta["base_system_prompt_sha256"] != meta["system_prompt_sha256"]
    assert custom.score.base_prompt == "custom" and plain.score.base_prompt == "training"
    assert any("compares fine-tuning with prompting" in x for x in custom.score.limitations)
    report = (Path(custom.eval_dir) / "report.md").read_text("utf-8")
    assert "the base model with your own system prompt" in report and mine not in report

    # Its base answers are cached under their own baseline; the plain one is untouched.
    again = run_evaluation(home, run_id, str(path))
    assert again.baseline_reused and again.baseline_id == custom.baseline_id
    assert run_evaluation(home, run_id).baseline_id == plain.baseline_id


def test_extra_questions_from_the_dataset_are_refused(
    home: Path, fake: FakeBackend, tmp_path: Path
) -> None:
    run_id = make_run(home)
    (folder,) = {p.parent for p in Path(home).glob("datasets/*/train.jsonl")}

    def first_question(partition: str) -> str:
        line = (folder / f"{partition}.jsonl").read_text("utf-8").split("\n")[0]
        return json.loads(line)["messages"][1]["content"]

    reworded = first_question("train").rstrip("?") + ", please?"
    questions = [reworded, first_question("test"), EXTRA_QUESTIONS[0], EXTRA_QUESTIONS[0] + " "]
    with pytest.raises(ConfigError) as caught:
        run_evaluation(home, run_id, extra_config(tmp_path, questions))
    message = str(caught.value)
    assert "extra question 1 is the same as or reworded from a training question" in message
    assert "extra question 2 is the same as or reworded from a test question" in message
    assert "extra question 4 repeats extra question 3" in message
    assert "extra question 3 " not in message.split("extra question 4")[0]
    assert not list(Path(home).glob("runs/*/evaluation/*"))  # nothing was started


def test_reports_hold_no_record_text(home: Path, fake: FakeBackend) -> None:
    run_id = make_run(home)
    outcome = run_evaluation(home, run_id)
    folder = Path(outcome.eval_dir)
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text("utf-8").splitlines()]
    texts = [r["question"] for r in rows if r["set"] == "test"] + ["omega answer", "alpha answer"]
    for name in ("report.md", "metrics.json", "verdict.json"):
        content = (folder / name).read_text(encoding="utf-8")
        assert not [t for t in texts if t in content], name


def test_blinding_round_trip(
    home: Path, fake: FakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fixed ID makes the seeded A/B draws (and so this test) deterministic.
    monkeypatch.setattr(evaluation, "new_evaluation_id", lambda: "ev_20261029000000_abcdef")
    run_id = make_run(home)
    outcome = run_evaluation(home, run_id, small_config(tmp_path))
    eval_id = outcome.evaluation_id
    allowed = {
        "evaluation_id",
        "item_id",
        "position",
        "category",
        "question",
        "reference",
        "answer_a",
        "answer_b",
        "judgement",
    }
    assert set(evaluation.ReviewPair.model_fields) == allowed

    def review(tuned_wins: bool) -> None:
        seen = 0
        while True:
            queue = evaluation.review_queue(
                evaluation.ReviewRequest(home=str(home), evaluation_id=eval_id)
            )
            if queue.pair is None:
                break
            payload = json.loads(queue.model_dump_json())
            assert set(payload["pair"]) == allowed
            assert (
                "tuned" not in payload["pair"].values() and "base" not in payload["pair"].values()
            )
            pair = queue.pair
            a_is_tuned = "omega" in pair.answer_a
            assert a_is_tuned != ("omega" in pair.answer_b)
            pick = "A" if a_is_tuned == tuned_wins else "B"
            result = evaluation.judge(
                evaluation.JudgeRequest(
                    home=str(home), evaluation_id=eval_id, item_id=pair.item_id, judgement=pick
                )
            )
            seen += 1
            assert result.judged == seen
        assert seen == 16  # 14 test pairs, then 2 of them again with A and B swapped

    review(tuned_wins=True)
    # Both orders occur, so the mapping is really hidden per item.
    with connect(AppPaths(home).db) as conn:
        assert {i["a_model"] for i in repositories.list_eval_items(conn, eval_id)} == {
            "base",
            "tuned",
        }
    score = evaluation.score_evaluation(
        evaluation.ScoreRequest(home=str(home), evaluation_id=eval_id)
    )
    assert (score.wins, score.losses, score.ties) == (14, 0, 0)  # repeats don't count
    assert score.verdict == "accepted", score.reasons
    assert score.consistency is not None
    assert (score.consistency.repeats, score.consistency.compared, score.consistency.agreed) == (
        2,
        2,
        2,
    )
    assert "2 of 2 got the same result" in score.consistency.message

    # Re-judge every pair the other way: the same items, now all base wins.
    with connect(AppPaths(home).db) as conn:
        conn.execute("DELETE FROM eval_judgements WHERE evaluation_id = ?", (eval_id,))
        conn.commit()
    review(tuned_wins=False)
    score = evaluation.score_evaluation(
        evaluation.ScoreRequest(home=str(home), evaluation_id=eval_id)
    )
    assert (score.wins, score.losses) == (0, 14)
    assert score.verdict == "rejected"

    # Revisiting an item shows its judgement; positions out of range are refused.
    first = evaluation.review_queue(
        evaluation.ReviewRequest(home=str(home), evaluation_id=eval_id, position=1)
    )
    assert first.pair is not None and first.pair.judgement in {"A", "B"}
    with pytest.raises(NotAvailableError):
        evaluation.review_queue(
            evaluation.ReviewRequest(home=str(home), evaluation_id=eval_id, position=99)
        )
    with pytest.raises(NotAvailableError, match="no item"):
        evaluation.judge(
            evaluation.JudgeRequest(
                home=str(home), evaluation_id=eval_id, item_id="qa_nope", judgement="A"
            )
        )


def _read_sheet(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_sheet(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def test_review_sheet_import_and_scoring(home: Path, fake: FakeBackend, tmp_path: Path) -> None:
    run_id = make_run(home)
    outcome = run_evaluation(home, run_id, small_config(tmp_path))
    header, rows = _read_sheet(Path(outcome.review_sheet))
    assert header == evaluation.SHEET_COLUMNS
    assert not {"a_model", "model", "base", "tuned"} & set(header)
    assert len(rows) == 16 and all(r["judgement"] == "" for r in rows)
    # The last two rows repeat two pairs with the answers swapped.
    repeats = rows[-2:]
    assert all(r["item_id"].startswith("rp_") for r in repeats)
    by_id = {r["item_id"]: r for r in rows}
    for r in repeats:
        first = by_id[r["item_id"][3:]]
        assert (r["question"], r["answer_a"], r["answer_b"]) == (
            first["question"],
            first["answer_b"],
            first["answer_a"],
        )
    # formula-like answers are escaped for spreadsheets
    assert any(
        r["answer_a"].startswith("'=omega") or r["answer_b"].startswith("'=omega") for r in rows
    )

    for row in rows:  # the fine-tuned answer wins every pair...
        row["judgement"] = "1" if "omega" in row["answer_a"] else "b"
    repeats[1]["judgement"] = "B" if "omega" in repeats[1]["answer_a"] else "A"  # ...but one repeat
    originals = {r["item_id"][3:] for r in repeats}
    plain = [r for r in rows[:-2] if r["item_id"] not in originals]
    plain[0]["judgement"] = "tie"
    plain[1]["judgement"] = "maybe"
    plain[2]["judgement"] = ""
    extra = dict(plain[3], item_id="qa_unknown", judgement="A")
    filled = tmp_path / "filled.csv"
    _write_sheet(filled, header, [*rows, extra])

    imported = evaluation.import_review_sheet(
        evaluation.SheetImportRequest(home=str(home), path=str(filled), run_id=run_id)
    )
    assert imported.rows == 17 and imported.blank == 1
    assert sum(imported.recorded.values()) == 14 and imported.recorded["tie"] == 1
    assert imported.skipped == {"invalid_judgement": 1, "unknown_item": 1}
    assert [p.row for p in imported.problems] == [rows.index(plain[1]) + 2, 18]

    score = evaluation.score_evaluation(
        evaluation.ScoreRequest(home=str(home), evaluation_id=imported.evaluation_id)
    )
    assert (score.judged, score.wins, score.losses, score.ties) == (12, 11, 0, 1)
    assert score.verdict == "inconclusive"  # 12 of 14 reviewed; repeats don't count
    assert (score.consistency.compared, score.consistency.agreed) == (2, 1)
    assert "1 of 2 got the same result" in score.consistency.message
    metrics = json.loads((Path(score.eval_dir) / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["reference_overlap"]) == {"items", "base", "tuned"}
    report_text = (Path(score.eval_dir) / "report.md").read_text(encoding="utf-8")
    assert "Word overlap with the approved answers" in report_text
    assert {r["category"] for r in metrics["per_category_checks"]}
    assert metrics["judgements_by_origin"] == {"csv": 14}
    assert metrics["consistency"]["agreed"] == 1
    assert "Judging consistency: You judged 2 pair(s) twice" in report_text
    # small_config lowers the thresholds without naming a level, so it is 'custom'
    assert score.evidence_level == metrics["evidence_level"] == "custom"
    assert "Evidence level: custom" in report_text and "weaker evidence" in report_text

    with pytest.raises(ConfigError, match="not run"):
        evaluation.import_review_sheet(
            evaluation.SheetImportRequest(home=str(home), path=str(filled), run_id="run_other")
        )
    mixed = tmp_path / "mixed.csv"
    _write_sheet(mixed, header, [rows[0], dict(rows[1], evaluation_id="ev_other")])
    with pytest.raises(ConfigError, match="exactly one evaluation"):
        evaluation.import_review_sheet(
            evaluation.SheetImportRequest(home=str(home), path=str(mixed))
        )
    missing = tmp_path / "missing.csv"
    _write_sheet(missing, ["evaluation_id", "item_id"], [])
    with pytest.raises(ConfigError, match="missing column"):
        evaluation.import_review_sheet(
            evaluation.SheetImportRequest(home=str(home), path=str(missing))
        )


def test_only_finished_runs_can_be_evaluated(home: Path, fake: FakeBackend) -> None:
    run_id = make_run(home, status="cancelled")
    with pytest.raises(FlipTunedError, match="needs a run that finished training"):
        evaluation.start_evaluation(
            evaluation.EvaluateRequest(home=str(home), run_id=run_id), detach=False
        )
    with pytest.raises(NotAvailableError, match="No run"):
        evaluation.start_evaluation(
            evaluation.EvaluateRequest(home=str(home), run_id="run_missing"), detach=False
        )
    with connect(AppPaths(home).db) as conn:
        assert repositories.list_evaluations(conn) == []


def test_review_waits_for_generation_and_cancel_is_recorded(home: Path, fake: FakeBackend) -> None:
    run_id = make_run(home)
    start = evaluation.start_evaluation(
        evaluation.EvaluateRequest(home=str(home), run_id=run_id), detach=False
    )
    with pytest.raises(FlipTunedError, match="is queued"):
        evaluation.review_queue(
            evaluation.ReviewRequest(home=str(home), evaluation_id=start.evaluation_id)
        )
    cancel = job_dir(AppPaths(home), start.job.id) / CANCEL_FILE
    fake.on_call = lambda n: cancel.write_text("1", encoding="utf-8") if n == 3 else None
    info = jobs_service.run_inline(str(home), start.job.id)
    assert info.status == "cancelled"
    assert len(fake.calls) == 3
    assert evaluation.get_evaluation(str(home), start.evaluation_id).status == "cancelled"
    with pytest.raises(FlipTunedError, match="is cancelled"):
        evaluation.score_evaluation(
            evaluation.ScoreRequest(home=str(home), evaluation_id=start.evaluation_id)
        )


def test_regression_set_can_be_switched_off(home: Path, fake: FakeBackend, tmp_path: Path) -> None:
    run_id = make_run(home)
    config = tmp_path / "noreg.yaml"
    config.write_text("kind: evaluate\ninclude_regression_set: false\n", encoding="utf-8")
    outcome = run_evaluation(home, run_id, str(config), limit=3)
    assert outcome.regression_items == 0 and outcome.test_items == 3
    assert len(fake.calls) == 6
    regression = next(c for c in outcome.score.criteria if c.name == "regression_drop")
    assert not regression.applicable
    assert any("--limit" in line for line in outcome.score.limitations)


# --------------------------------------------------------------------------- CLI


def test_cli_evaluate_and_score(home: Path, fake: FakeBackend, tmp_path: Path) -> None:
    run_id = make_run(home)
    base = ["evaluate", "--home", str(home)]
    missing = runner.invoke(app, base)
    assert missing.exit_code == 2 and "--run is required" in missing.output
    mixed = runner.invoke(app, [*base, "--run", run_id, "--dataset", "fixtures"])
    assert mixed.exit_code == 2 and "only apply" in mixed.output

    started = runner.invoke(app, [*base, "--run", run_id, "--config", small_config(tmp_path)])
    assert started.exit_code == 0, started.output
    assert "Verdict        INCONCLUSIVE" in started.output and "omega" not in started.output
    sheet = next(Path(home).glob("runs/*/evaluation/*/review_sheet.csv"))
    header, rows = _read_sheet(sheet)
    for row in rows:
        row["judgement"] = "A" if "omega" in row["answer_a"] else "B"
    _write_sheet(sheet, header, rows)

    scored = runner.invoke(app, [*base, "--run", run_id, "--score", str(sheet)])
    assert scored.exit_code == 0, scored.output
    assert "recorded" in scored.output and "Verdict        ACCEPTED" in scored.output
    assert "omega" not in scored.output and "alpha" not in scored.output
    as_json = runner.invoke(app, [*base, "--run", run_id, "--score", str(sheet), "--json"])
    assert json.loads(as_json.output)["score"]["verdict"] == "accepted"


def test_judged_losses_become_kto_examples(
    home: Path, fake: FakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "new_evaluation_id", lambda: "ev_20261216000000_abcdef")
    outcome = run_evaluation(home, make_run(home), small_config(tmp_path))
    eval_id = outcome.evaluation_id
    paths = AppPaths(home)

    def judge_until(losses: int) -> None:
        """Judge pairs in order: the first ``losses`` for base, then one tie, the rest tuned."""
        done = 0
        while (
            pair := evaluation.review_queue(
                evaluation.ReviewRequest(home=str(home), evaluation_id=eval_id)
            ).pair
        ) is not None:
            a_is_tuned = "omega" in pair.answer_a
            pick = "tie" if done == losses else ("B" if a_is_tuned else "A")
            if done > losses:
                pick = "A" if a_is_tuned else "B"
            evaluation.judge(
                evaluation.JudgeRequest(
                    home=str(home), evaluation_id=eval_id, item_id=pair.item_id, judgement=pick
                )
            )
            done += 1

    judge_until(4)
    losses = evaluation.judged_losses(paths, eval_id)
    assert len(losses) == 4 and all("omega" in x.answer for x in losses)
    lost = {(x.source_id, x.record_id) for x in losses}

    config = dataset_config(
        tmp_path, name="kto-ev.yaml", preference={"kto_undesirable_from_evaluations": [eval_id]}
    )
    built = build_dataset(BuildDatasetRequest(config_path=str(config), home=str(home)))
    folder = Path(built.path)
    index = read_index(folder)
    assert {r.partition for r in index if (r.source_id, r.record_id) in lost} == {"train"}
    bad = [
        json.loads(line)["messages"]
        for line in (folder / "kto_undesirable.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(bad) == 4 and all("omega" in m[2]["content"] for m in bad)
    assert {m[1]["content"] for m in bad} == {x.question for x in losses}
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["preference"] == {
        "kto_undesirable": 4,
        "from_rejected": 0,
        "from_judged_losses": 4,
    }
    assert "judged_losses_in_train" in {w.code for w in built.warnings}

    # Same inputs, same dataset; one more judged loss changes the fingerprint.
    with pytest.raises(FlipTunedError, match="already built"):
        build_dataset(BuildDatasetRequest(config_path=str(config), home=str(home)))
    with connect(paths.db) as conn:
        conn.execute("DELETE FROM eval_judgements WHERE evaluation_id = ?", (eval_id,))
        conn.commit()
    judge_until(5)
    again = build_dataset(BuildDatasetRequest(config_path=str(config), home=str(home)))
    assert again.dataset_id != built.dataset_id
    assert (
        json.loads((Path(again.path) / "manifest.json").read_text("utf-8"))["preference"][
            "from_judged_losses"
        ]
        == 5
    )

    missing = dataset_config(
        tmp_path,
        name="kto-missing.yaml",
        preference={"kto_undesirable_from_evaluations": ["ev_20000101000000_000000"]},
    )
    with pytest.raises(NotAvailableError, match="No evaluation"):
        build_dataset(BuildDatasetRequest(config_path=str(missing), home=str(home)))
    bad_id = dataset_config(
        tmp_path, name="kto-bad.yaml", preference={"kto_undesirable_from_evaluations": ["x"]}
    )
    with pytest.raises(ConfigError):
        build_dataset(BuildDatasetRequest(config_path=str(bad_id), home=str(home)))


def test_finished_job_starts_its_follow_up(home: Path, fake: FakeBackend) -> None:
    from fliptuned.jobs.events import read_events
    from fliptuned.jobs.runner import LocalJobRunner
    from fliptuned.jobs.state import JobType

    runner = LocalJobRunner(AppPaths(home))

    def finish(then: dict) -> tuple[dict, list[dict]]:
        params = {"steps": 1, "seconds": 0.05, "then": then}
        job_id = runner.submit(JobType.SELFTEST, params, detach=False, holds_model_lock=True)
        assert jobs_service.run_inline(str(home), job_id).status == "succeeded"
        folder = job_dir(AppPaths(home), job_id)
        events, _ = read_events(folder / "events.jsonl")
        return json.loads((folder / "result.json").read_text("utf-8"))["follow_up"], events

    run_id = make_run(home)
    follow, events = finish({"type": "evaluate", "run_id": run_id})
    assert follow["type"] == "evaluate" and follow["detached"] is False and "error" not in follow
    kinds = [e["type"] for e in events]
    assert kinds.index("follow_up") < len(kinds) - 1 and events[-1]["status"] == "succeeded"
    assert events[kinds.index("follow_up")]["follow_up"] == follow
    # Queued for this caller (the job ran inline); it took the freed model lock and runs.
    assert jobs_service.get_job(str(home), follow["job_id"]).status == "queued"
    assert jobs_service.run_inline(str(home), follow["job_id"]).status == "succeeded"
    info = evaluation.get_evaluation(str(home), follow["evaluation_id"])
    assert info.status == "ready" and info.run_id == run_id

    # A follow-up that can't start is reported; the finished job stays succeeded.
    failed_run = make_run(home, status="failed")
    follow, _ = finish({"type": "evaluate", "run_id": failed_run})
    assert follow["error"] and "job_id" not in follow
    follow, _ = finish({"type": "nope"})
    assert follow["error"].startswith("Could not start the follow-up job")
