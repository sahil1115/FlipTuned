"""Review service: filters, decisions, staleness, CSV round trip (SPEC §9.3)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fliptuned.cli import app
from fliptuned.config.models import RecordStatus
from fliptuned.errors import ConfigError, FlipTunedError
from fliptuned.services.ingest import IngestRequest, run_ingest
from fliptuned.services.review import (
    DecideMatchingRequest,
    DecideRequest,
    ExportRequest,
    ImportRequest,
    ListRecordsRequest,
    RecordRef,
    ReviewFilter,
    decide,
    decide_matching,
    export_csv,
    import_csv,
    list_records,
)
from fliptuned.utils.spreadsheet import spreadsheet_cell
from tests.helpers.pipeline import ingest_samples

runner = CliRunner()
FAKE_SECRETS = ["AKIAIOSFODNN7EXAMPLE", "ghp_FAKEfakeFAKEfakeFAKEfakeFAKEfake1234", "devpass42"]


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    ingest_samples(home)
    return home


def _list(home: Path, **filters):
    return list_records(
        ListRecordsRequest(home=str(home), filter=ReviewFilter(**filters), limit=1000)
    )


def _ref(item) -> RecordRef:
    return RecordRef(source_id=item.source_id, record_id=item.record_id)


def test_filters(home: Path) -> None:
    everything = _list(home)
    assert everything.total == 181  # qa pairs only; 2 source blocks hidden by default
    assert _list(home, include_source_blocks=True).total == 183
    assert everything.by_status == {
        "approved": 140,
        "pending_review": 26,
        "quarantined": 8,
        "rejected": 7,
    }
    pending = _list(home, statuses=["pending_review"])
    assert pending.total == 26 and {i.status for i in pending.items} == {"pending_review"}
    assert _list(home, sources=["synthetic"]).total == 147
    swaps = _list(home, flag="likely_qa_swap")
    assert swaps.total == 1 and swaps.items[0].record_id
    dups = _list(home, only_duplicates=True)
    clusters = {i.duplicate_cluster for i in dups.items}
    assert dups.total >= 4 and None not in clusters
    one = next(iter(sorted(clusters)))
    assert all(i.duplicate_cluster == one for i in _list(home, duplicate_cluster=one).items)
    kinds: dict[str, set[str | None]] = {}
    for i in dups.items:
        kinds.setdefault(i.duplicate_cluster, set()).add(i.duplicate_kind)
    assert all(len(k) == 1 for k in kinds.values())  # one kind per cluster
    assert {k for ks in kinds.values() for k in ks} == {"exact", "near"}
    near = next(c for c, k in kinds.items() if k == {"near"})
    members = _list(home, duplicate_cluster=near).items
    assert len(members) >= 2 and len({m.question for m in members}) >= 2
    assert all(i.duplicate_kind is None for i in everything.items if i.duplicate_cluster is None)
    assert _list(home, category="testing").total == 12
    page = list_records(ListRecordsRequest(home=str(home), limit=10, offset=175))
    assert page.total == 181 and len(page.items) == 6


def test_privacy_findings_are_redacted(home: Path) -> None:
    flagged = _list(home, flag="privacy")
    assert flagged.total == 5
    text = " ".join(f"{i.question} {i.answer}" for i in flagged.items)
    assert "[REDACTED" in text
    assert not [s for s in FAKE_SECRETS if s in text]
    assert all(i.privacy_findings for i in flagged.items)


def test_decide_bulk_and_skips(home: Path) -> None:
    pending = _list(home, statuses=["pending_review"]).items[:3]
    quarantined = _list(home, statuses=["quarantined"]).items[0]
    block = next(i for i in _list(home, include_source_blocks=True).items if i.text)
    approved = _list(home, statuses=["approved"]).items[0]
    refs = [*map(_ref, pending), _ref(quarantined), _ref(block), _ref(approved)]
    refs.append(RecordRef(source_id="src_x", record_id="qa_missing"))
    result = decide(DecideRequest(home=str(home), records=refs, status="approved", origin="bulk"))
    assert result.applied == 3 and result.unchanged == 1
    assert result.skipped == {"not_a_qa_pair": 1, "quarantined": 1, "unknown_record": 1}
    after = {i.record_id: i for i in _list(home).items}
    for item in pending:
        got = after[item.record_id]
        assert got.status == "approved" and got.decision_origin == "bulk"
        assert got.ingested_status == "pending_review"

    reject = decide(DecideRequest(home=str(home), records=[_ref(pending[0])], status="rejected"))
    assert reject.applied == 1
    assert {i.record_id: i for i in _list(home).items}[pending[0].record_id].status == "rejected"


def test_decide_reports_what_changed_so_it_can_be_undone(home: Path) -> None:
    pending, approved = _list(home, statuses=["pending_review"]).items[0], None
    approved = _list(home, statuses=["approved"]).items[0]
    result = decide(
        DecideRequest(home=str(home), records=[_ref(pending), _ref(approved)], status="rejected")
    )
    assert result.applied == 2
    assert {(c.record_id, c.previous) for c in result.changed} == {
        (pending.record_id, "pending_review"),
        (approved.record_id, "approved"),
    }
    # undo: put each record back to its previous status
    for previous in {c.previous for c in result.changed}:
        refs = [_ref(c) for c in result.changed if c.previous == previous]
        decide(DecideRequest(home=str(home), records=refs, status=previous))
    after = {i.record_id: i.status for i in _list(home).items}
    assert after[pending.record_id] == "pending_review"
    assert after[approved.record_id] == "approved"
    unchanged = decide(DecideRequest(home=str(home), records=[_ref(approved)], status="approved"))
    assert unchanged.changed == [] and unchanged.unchanged == 1


def test_decide_matching_covers_every_page_and_skips_what_cant_change(home: Path) -> None:
    every = ReviewFilter(statuses=["pending_review", "quarantined"])
    before = _list(home, statuses=["pending_review", "quarantined"])
    assert before.total == 34 > 0
    result = decide_matching(
        DecideMatchingRequest(home=str(home), filter=every, status="approved", expected=34)
    )
    assert result.applied == 26 and result.skipped == {"quarantined": 8}
    assert {c.previous for c in result.changed} == {"pending_review"}
    assert _list(home, statuses=["pending_review"]).total == 0
    assert _list(home).by_status["approved"] == 166
    item = {i.record_id: i for i in _list(home).items}[result.changed[0].record_id]
    assert item.decision_origin == "bulk"

    # more than one page (limit 50 in the UI): every synthetic record, then back
    synthetic = ReviewFilter(sources=["synthetic"])
    many = decide_matching(
        DecideMatchingRequest(home=str(home), filter=synthetic, status="rejected", expected=147)
    )
    assert many.applied + many.unchanged + sum(many.skipped.values()) == 147
    assert _list(home, sources=["synthetic"], statuses=["rejected"]).total == many.applied + (
        many.unchanged
    )


def test_decide_matching_refuses_when_the_count_changed(home: Path) -> None:
    pending = ReviewFilter(statuses=["pending_review"])
    with pytest.raises(ConfigError, match="26 records match these filters now, not 25"):
        decide_matching(
            DecideMatchingRequest(home=str(home), filter=pending, status="approved", expected=25)
        )
    assert _list(home, statuses=["pending_review"]).total == 26  # nothing changed
    empty = decide_matching(
        DecideMatchingRequest(
            home=str(home), filter=ReviewFilter(category="nope"), status="approved", expected=0
        )
    )
    assert empty.applied == 0 and empty.changed == []


def test_cli_review_decide_counts_first_then_applies(home: Path) -> None:
    args = ["review", "decide", "--set", "approved", "--status", "pending_review"]
    preview = runner.invoke(app, [*args, "--home", str(home)])
    assert preview.exit_code == 0, preview.output
    assert "Matching       26 record(s)" in preview.output and "Nothing changed" in preview.output
    assert _list(home, statuses=["pending_review"]).total == 26
    applied = runner.invoke(app, [*args, "--yes", "--home", str(home)])
    assert applied.exit_code == 0, applied.output
    assert "Set to approved: 26 record(s)" in applied.output
    assert _list(home, statuses=["pending_review"]).total == 0
    bad = runner.invoke(app, ["review", "decide", "--set", "quarantined", "--home", str(home)])
    assert bad.exit_code == 2


def test_decision_goes_stale_when_content_changes(tmp_path: Path) -> None:
    data = tmp_path / "data" / "faq.csv"
    data.parent.mkdir()
    config = tmp_path / "ingest.yaml"
    config.write_text(
        "kind: ingest\nname: faq\nsources:\n  - path: data/faq.csv\n    format: csv\n"
        "    columns: {question: question, answer: answer}\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"

    def ingest(answer: str, overwrite: bool = False) -> None:
        data.write_text(
            f"question,answer\nHow do I deploy?,{answer}\nWho owns CI?,The platform team.\n",
            encoding="utf-8",
        )
        run_ingest(IngestRequest(config_path=str(config), home=str(home), overwrite=overwrite))

    ingest("Run the deploy pipeline.")
    items = _list(home).items
    decide(DecideRequest(home=str(home), records=[_ref(i) for i in items], status="approved"))
    assert {i.status for i in _list(home).items} == {RecordStatus.APPROVED}

    ingest("Ask the release manager.", overwrite=True)
    after = {i.location: i for i in _list(home).items}
    assert after["row 2"].status == "pending_review" and after["row 2"].decision_stale
    assert after["row 3"].status == "approved" and not after["row 3"].decision_stale


def test_decisions_follow_rows_that_moved(tmp_path: Path) -> None:
    data = tmp_path / "data" / "faq.csv"
    data.parent.mkdir()
    config = tmp_path / "ingest.yaml"
    config.write_text(
        "kind: ingest\nname: faq\nsources:\n  - path: data/faq.csv\n    format: csv\n"
        "    columns: {question: question, answer: answer}\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    rows = ["How do I deploy?,Run the deploy pipeline.", "Who owns CI?,The platform team."]

    def ingest(lines: list[str], overwrite: bool = False) -> None:
        data.write_text("question,answer\n" + "\n".join(lines) + "\n", encoding="utf-8")
        run_ingest(IngestRequest(config_path=str(config), home=str(home), overwrite=overwrite))

    ingest(rows)
    items = _list(home).items
    decide(DecideRequest(home=str(home), records=[_ref(i) for i in items], status="approved"))

    ingest(["What is new?,A row inserted at the top.", *rows], overwrite=True)
    after = {i.location: i for i in _list(home).items}
    assert after["row 2"].status == "pending_review" and after["row 2"].decision_stale
    assert after["row 3"].status == "approved" and not after["row 3"].decision_stale
    assert after["row 4"].status == "approved" and after["row 4"].decision_origin == "ui"


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_csv_round_trip(home: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "review.csv"
    exported = export_csv(
        ExportRequest(
            home=str(home), out=str(sheet), filter=ReviewFilter(statuses=["pending_review"])
        )
    )
    assert exported.rows == 26 and exported.by_status == {"pending_review": 26}
    rows = _read(sheet)
    assert not [s for s in FAKE_SECRETS if s in sheet.read_text(encoding="utf-8-sig")]

    rows[0]["decision"] = "approved"
    rows[1]["decision"] = "Reject"
    rows[1]["reason"] = "outdated"
    rows[2]["decision"] = "a"
    rows[2]["question"] = "edited text is ignored"
    rows[3]["decision"] = "maybe"
    rows[4]["decision"] = "approved"
    rows[4]["content_hash"] = "0" * 64
    rows[5]["decision"] = "approved"
    rows[5]["record_id"] = "qa_unknown"
    rows[6]["decision"] = "pending"  # already pending
    _write(sheet, rows)

    result = import_csv(ImportRequest(home=str(home), path=str(sheet)))
    assert result.rows == 26 and result.blank == 19 and result.unchanged == 1
    assert result.applied == {"approved": 2, "rejected": 1}
    assert result.skipped == {"invalid_decision": 1, "stale_content": 1, "unknown_record": 1}
    assert [p.row for p in result.problems] == [5, 6, 7]

    after = {i.record_id: i for i in _list(home).items}
    assert after[rows[0]["record_id"]].status == "approved"
    assert after[rows[1]["record_id"]].status == "rejected"
    assert after[rows[2]["record_id"]].question != "edited text is ignored"
    assert after[rows[2]["record_id"]].decision_origin == "csv"

    again = import_csv(ImportRequest(home=str(home), path=str(sheet)))
    assert again.applied == {} and again.unchanged == 4


def test_export_refuses_overwrite_and_escapes_formulas(tmp_path: Path) -> None:
    data = tmp_path / "data" / "f.csv"
    data.parent.mkdir()
    data.write_text("question,answer\n=1+1 what?,@SUM(A1)\n", encoding="utf-8")
    config = tmp_path / "ingest.yaml"
    config.write_text(
        "kind: ingest\nname: f\nsources:\n  - path: data/f.csv\n    format: csv\n"
        "    columns: {question: question, answer: answer}\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    run_ingest(IngestRequest(config_path=str(config), home=str(home)))
    sheet = tmp_path / "out.csv"
    export_csv(ExportRequest(home=str(home), out=str(sheet)))
    (row,) = _read(sheet)
    assert row["question"] == "'=1+1 what?" and row["answer"] == "'@SUM(A1)"
    with pytest.raises(FlipTunedError, match="already exists"):
        export_csv(ExportRequest(home=str(home), out=str(sheet)))


def test_spreadsheet_cell_guards_every_formula_start() -> None:
    for start in ("=", "+", "-", "@", "\t", "\r"):
        assert spreadsheet_cell(start + "x") == "'" + start + "x"
    assert spreadsheet_cell("plain - text") == "plain - text"
    assert spreadsheet_cell(None) == ""


def test_import_rejects_foreign_csv(home: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "other.csv"
    sheet.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing column"):
        import_csv(ImportRequest(home=str(home), path=str(sheet)))


def test_cli_review_prints_counts_only(home: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.csv"
    out = runner.invoke(
        app,
        [
            "review",
            "export",
            "--out",
            str(sheet),
            "--home",
            str(home),
            "--status",
            "pending_review",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "26 record(s)" in out.output
    rows = _read(sheet)
    rows[0]["decision"] = "approved"
    _write(sheet, rows)
    imported = runner.invoke(app, ["review", "import", str(sheet), "--home", str(home)])
    assert imported.exit_code == 0, imported.output
    assert "approved" in imported.output
    for row in rows:
        for text in (row["question"], row["answer"]):
            if len(text) > 20:
                assert text not in out.output + imported.output
    again = runner.invoke(app, ["review", "export", "--out", str(sheet), "--home", str(home)])
    assert again.exit_code == 1 and "--overwrite" in again.output
