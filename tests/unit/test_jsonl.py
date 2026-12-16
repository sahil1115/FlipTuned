"""JSONL import: keyed lines through the column mapping, chat lines without one."""

from __future__ import annotations

import json
from pathlib import Path

from fliptuned.config.models import RecordStatus
from fliptuned.ingestion.jsonl import MAX_LINE_ERRORS, chat_pair
from fliptuned.records.schema import ExtractionMethod, QualityFlag
from fliptuned.services.audit import AuditRequest, run_audit
from fliptuned.services.ingest import IngestRequest, load_records, run_ingest
from fliptuned.services.scan import ScanRequest, scan_folder


def _line(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _ingest(tmp_path: Path, data: Path, extra: str = ""):
    config = tmp_path / "ingest.yaml"
    config.write_text(
        f"kind: ingest\nname: jsonl\nsources:\n  - path: {json.dumps(str(data))}\n{extra}",
        encoding="utf-8",
    )
    result = run_ingest(IngestRequest(config_path=str(config), home=str(tmp_path / "home")))
    return result, load_records(Path(result.records_path))


def _write(path: Path, lines: list[str], newline: str = "\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    return path


def test_chat_lines_without_a_mapping(tmp_path: Path) -> None:
    data = _write(
        tmp_path / "data" / "chat.jsonl",
        [
            _line(
                {
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "How do I list files in Python?"},
                        {"role": "assistant", "content": "Use `pathlib.Path.iterdir()`."},
                    ]
                }
            ),
            "",
            _line({"prompt": "What does `git stash` do?", "completion": "It shelves changes."}),
            _line(
                {
                    "messages": [
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "one"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "two"},
                    ]
                }
            ),
            "{not json",
            _line(["a", "list"]),
            _line({"question": "keyed, but no mapping", "answer": "x"}),
            _line({"messages": [{"role": "tool", "content": "?"}]}),
        ],
        newline="\r\n",
    )
    result, records = _ingest(tmp_path, data)
    assert [(r.question, r.answer) for r in records] == [
        ("How do I list files in Python?", "Use `pathlib.Path.iterdir()`."),
        ("What does `git stash` do?", "It shelves changes."),
    ]
    assert [r.source_locator.line for r in records] == [1, 3]
    assert {r.extraction_method for r in records} == {ExtractionMethod.JSONL_MESSAGES}
    assert {r.status for r in records} == {RecordStatus.PENDING_REVIEW}
    (report,) = result.outcome.files
    assert report.format == "jsonl" and report.blank_rows_skipped == 1
    assert (report.rows_read, report.records) == (7, 2)
    assert result.counts.rows_not_ingested == 5
    assert [e.split(":")[0] for e in report.errors] == [f"line {n}" for n in (4, 5, 6, 7, 8)]
    assert "2 user turns" in report.errors[0]
    assert "not valid JSON" in report.errors[1]
    assert "expected a JSON object, found a list" in report.errors[2]
    assert "'columns' mapping" in report.errors[3]
    assert "unknown message role 'tool'" in report.errors[4]
    # Each bad line is reported once.
    assert len(report.errors) == len(set(report.errors))


def test_keyed_lines_use_the_column_mapping(tmp_path: Path) -> None:
    data = _write(
        tmp_path / "data" / "qa.jsonl",
        [
            _line(
                {
                    "q": "How do I read a file?",
                    "a": "Use `Path.read_text()`.",
                    "id": 7,
                    "tags": ["python", "files"],
                    "approved": True,
                }
            ),
            _line({"q": "Nested answer?", "a": {"text": "odd"}, "id": 8, "approved": "pending"}),
            "[1, 2]",
            # A raw U+2028 inside a value must not split the record.
            _line({"q": "Line\u2028separator?", "a": "Kept.", "id": None, "approved": "no"}),
        ],
    )
    columns = "    columns: {question: q, answer: a, id: id, tags: tags, status: approved}\n"
    result, records = _ingest(tmp_path, data, columns)
    first, nested, separator = records
    assert first.question == "How do I read a file?" and first.external_id == "7"
    assert first.tags == ["python", "files"] and first.status is RecordStatus.APPROVED
    assert first.extraction_method is ExtractionMethod.JSONL_KEY_MAPPING
    assert first.source_locator.line == 1 and first.source_locator.row is None
    assert nested.answer == '{"text": "odd"}'
    assert QualityFlag.MALFORMED_ROW in nested.quality_flags
    assert nested.status is RecordStatus.QUARANTINED  # like a malformed CSV row
    assert separator.question == "Line\u2028separator?" and separator.external_id is None
    assert separator.status is RecordStatus.REJECTED and separator.source_locator.line == 4
    (report,) = result.outcome.files
    assert (report.rows_read, report.records) == (4, 3)
    assert report.errors == ["line 3: expected a JSON object, found a list"]
    assert result.counts.rows_not_ingested == 1


def test_missing_key_is_reported_not_dropped(tmp_path: Path) -> None:
    data = _write(tmp_path / "data" / "qa.jsonl", [_line({"prompt": "p?", "output": "o"})])
    result, records = _ingest(tmp_path, data, "    columns: {question: prompt, answer: answer}\n")
    assert records == []
    assert result.counts.rows_not_ingested == 1
    assert (
        "key(s) 'answer' not found (keys: 'prompt', 'output')" in result.outcome.files[0].errors[0]
    )


def test_many_bad_lines_are_summarized(tmp_path: Path) -> None:
    data = _write(tmp_path / "data" / "bad.jsonl", ["nope"] * (MAX_LINE_ERRORS + 5))
    result, records = _ingest(tmp_path, data)
    errors = result.outcome.files[0].errors
    assert records == [] and len(errors) == MAX_LINE_ERRORS + 1
    assert errors[-1] == "5 more line(s) could not be read"
    assert result.counts.rows_not_ingested == MAX_LINE_ERRORS + 5


def test_bom_and_empty_file(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "bom.jsonl").write_bytes(
        b"\xef\xbb\xbf" + _line({"prompt": "Q with BOM?", "completion": "Fine."}).encode()
    )
    (folder / "empty.jsonl").write_bytes(b"")
    result, records = _ingest(tmp_path, folder)
    assert [r.question for r in records] == ["Q with BOM?"]
    by_file = {f.source_file: f for f in result.outcome.files}
    assert by_file["empty.jsonl"].errors == [] and by_file["empty.jsonl"].blank_rows_skipped == 0
    assert run_audit(AuditRequest(home=str(tmp_path / "home"))).by_format == {"jsonl": 1}


def test_scan_maps_keyed_files_and_lists_chat_files(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    _write(
        folder / "keyed.jsonl",
        [
            _line(
                {"prompt": "How do I sort a dict?", "completion": "sorted(d.items())", "tags": "py"}
            )
        ],
    )
    _write(
        folder / "chat.jsonl",
        [
            _line(
                {
                    "messages": [
                        {"role": "user", "content": "How do I reverse a list?"},
                        {"role": "assistant", "content": "items[::-1]"},
                    ]
                }
            )
        ],
    )
    _write(folder / "broken.jsonl", ["not json"])
    scan = scan_folder(ScanRequest(path=str(folder), home=str(tmp_path / "home")))
    (keyed,) = scan.tabular
    assert keyed.path == "keyed.jsonl" and keyed.headers == ["prompt", "completion", "tags"]
    assert keyed.mapping_complete and keyed.suggested_mapping["tags"] == "tags"
    assert scan.text_files == ["broken.jsonl", "chat.jsonl"]


def test_chat_pair_needs_one_user_then_one_assistant() -> None:
    assert chat_pair({"messages": [{"role": "assistant", "content": "a"}]}) == (
        "needs one 'user' message followed by one 'assistant' message"
    )
    assert "no text 'content'" in str(
        chat_pair({"messages": [{"role": "user", "content": [{"type": "text"}]}]})
    )
    assert chat_pair({"prompt": "p", "completion": 3}) != ("p", 3)
