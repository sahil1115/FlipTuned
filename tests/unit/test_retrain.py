"""Retrain a run on the latest data: what changed, refusals, the rebuild + new config version +
training start, reusing an existing build, and the CLI preview."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fliptuned.cli import app
from fliptuned.errors import ConfigError
from fliptuned.jobs.lock import ModelLockedError
from fliptuned.services import jobs as jobs_service
from fliptuned.services import preflight as preflight_service
from fliptuned.services import retrain as retrain_service
from fliptuned.services import review as review_service
from fliptuned.services import training as training_service
from fliptuned.services.datasets import BuildDatasetRequest, build_dataset, list_datasets
from tests.helpers.pipeline import (
    REPO,
    SAMPLE_DATASET,
    FakeCounter,
    ingest_samples,
    use_fake_tokenizer,
)
from tests.unit import profiles
from tests.unit.test_training import _Tok

SAMPLE_TRAIN = REPO / "configs" / "train.sample.yaml"
runner = CliRunner()


@pytest.fixture
def trained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """A home with the sample dataset and one run on it (its job ended, so the model is free)."""
    use_fake_tokenizer(monkeypatch)
    monkeypatch.setattr(retrain_service, "tokenizer_identity", lambda entry: FakeCounter.identity)
    monkeypatch.setattr(preflight_service, "load_tokenizer", lambda entry, **kw: _Tok())
    monkeypatch.setattr(preflight_service, "is_cached", lambda source: True)
    monkeypatch.setattr(preflight_service, "default_probe", profiles.linux_cpu)
    home = str(tmp_path / "home")
    ingest_samples(Path(home))
    build_dataset(BuildDatasetRequest(config_path=str(SAMPLE_DATASET), home=home))
    start = training_service.start_training(
        training_service.TrainRequest(config_path=str(SAMPLE_TRAIN), home=home), detach=False
    )
    _end(home, start.job.id)
    return home, start.run_id


def _end(home: str, job_id: str) -> None:
    jobs_service.cancel_job(jobs_service.CancelJobRequest(home=home, job_id=job_id, timeout=0))


def _changes(home: str, run_id: str) -> retrain_service.DataChanges:
    return retrain_service.data_changes(
        retrain_service.DataChangesRequest(home=home, run_id=run_id)
    )


def _reject_one_approved(home: str) -> None:
    approved = review_service.list_records(
        review_service.ListRecordsRequest(
            home=home, filter=review_service.ReviewFilter(statuses=["approved"]), limit=1
        )
    ).items[0]
    review_service.decide(
        review_service.DecideRequest(
            home=home,
            records=[{"source_id": approved.source_id, "record_id": approved.record_id}],
            status="rejected",
        )
    )


def test_nothing_changed_is_reported_and_refused(trained: tuple[str, str]) -> None:
    home, run_id = trained
    changes = _changes(home, run_id)
    assert changes.up_to_date and not changes.data_changed and not changes.builder_updated
    assert changes.approved_then == changes.approved_now > 0
    assert changes.config_name and changes.examples_then["train"] > 0
    assert changes.summary.startswith("Nothing changed")
    with pytest.raises(ConfigError, match="Nothing changed since run"):
        retrain_service.retrain(
            retrain_service.RetrainRequest(home=home, run_id=run_id), detach=False
        )


def test_a_builder_update_alone_is_not_a_data_change(
    trained: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home, run_id = trained
    monkeypatch.setattr(retrain_service, "BUILDER_VERSION", "999")
    changes = _changes(home, run_id)
    assert not changes.data_changed and changes.builder_updated and not changes.up_to_date
    assert "dataset builder was updated" in changes.summary


def test_retrain_rebuilds_saves_the_next_config_version_and_starts(
    trained: tuple[str, str],
) -> None:
    home, run_id = trained
    _reject_one_approved(home)
    changes = _changes(home, run_id)
    assert changes.data_changed and not changes.up_to_date
    assert changes.approved_now == changes.approved_then - 1
    assert "(-1)" in changes.summary

    with pytest.raises(ConfigError, match="changed again"):
        retrain_service.retrain(
            retrain_service.RetrainRequest(home=home, run_id=run_id, expected="0" * 64),
            detach=False,
        )

    started = retrain_service.retrain(
        retrain_service.RetrainRequest(home=home, run_id=run_id, expected=changes.current),
        detach=False,
    )
    assert started.dataset_built and started.dataset_id != changes.dataset_id
    assert started.train.config_name == changes.config_name
    assert started.train.config_version == 2
    new = training_service.get_run(home, started.train.run_id)
    assert new.status == "queued" and new.dataset_id == started.dataset_id
    plan = json.loads((Path(new.run_dir) / "run_plan.json").read_text(encoding="utf-8"))
    old_plan = json.loads(
        (Path(training_service.get_run(home, run_id).run_dir) / "run_plan.json").read_text(
            encoding="utf-8"
        )
    )
    # Exactly the same settings; only the dataset differs.
    assert plan["config"] == {**old_plan["config"], "dataset_id": started.dataset_id}
    assert plan["training"] == old_plan["training"]
    _end(home, started.train.job.id)

    # The new run is up to date; the old one can be retrained again, reusing that build.
    assert _changes(home, started.train.run_id).up_to_date
    again = retrain_service.retrain(
        retrain_service.RetrainRequest(home=home, run_id=run_id), detach=False
    )
    assert not again.dataset_built and again.dataset_id == started.dataset_id
    assert again.train.config_version == 2  # the same config again: no new version
    _end(home, again.train.job.id)


def test_retrain_refuses_while_the_model_is_busy(trained: tuple[str, str]) -> None:
    home, run_id = trained
    _reject_one_approved(home)
    holder = training_service.start_training(
        training_service.TrainRequest(config_path=str(SAMPLE_TRAIN), home=home), detach=False
    )
    before = {d.id for d in list_datasets(home)}
    with pytest.raises(ModelLockedError, match="nothing was started"):
        retrain_service.retrain(
            retrain_service.RetrainRequest(home=home, run_id=run_id), detach=False
        )
    assert {d.id for d in list_datasets(home)} == before  # nothing built either
    _end(home, holder.job.id)


def test_cli_preview_and_refusal(trained: tuple[str, str]) -> None:
    home, run_id = trained
    same = runner.invoke(app, ["retrain", run_id, "--home", home, "--yes"])
    assert same.exit_code == 3 and "Nothing changed since run" in same.output
    _reject_one_approved(home)
    preview = runner.invoke(app, ["retrain", run_id, "--home", home])
    assert preview.exit_code == 0, preview.output
    assert "Nothing started. Add --yes" in preview.output and "(-1)" in preview.output
    data = json.loads(runner.invoke(app, ["retrain", run_id, "--home", home, "--json"]).output)
    assert data["data_changed"] is True
    missing = runner.invoke(app, ["retrain", "run_nope", "--home", home])
    assert missing.exit_code == 4
