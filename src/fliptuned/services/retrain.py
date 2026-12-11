"""Retrain a run on the latest data, with the same settings.

New data means rebuilding the dataset and retraining (SPEC §2). Doing that by hand means filling in
the dataset form again (name, sources, split, seed, length limit, task instructions…), pointing the
training config at the new dataset, then preflight and start. A slip in any of those makes the new
run differ from the old one in more than its data, so the two can't be compared fairly.

``data_changes`` says whether a run's data changed since it was trained, cheaply (no tokenizer):
it recomputes the dataset fingerprint from the approved answers you have now, with the run's own
dataset settings and the tokenizer identity recorded in its manifest.

``retrain`` then:

1. rebuilds the run's dataset with exactly the settings in its manifest (same name, so the new
   build gets a new ID only because its data changed), or reuses that build if it already exists;
2. saves the run's own training config, pointing at the new dataset, as the config's next version;
3. runs preflight and starts training (``training.start_training``), refusing on a failed check.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from fliptuned.config.models import DatasetConfig, RecordStatus
from fliptuned.dataset.builder import REASON_DUPLICATE, REASON_TOO_LONG
from fliptuned.errors import ConfigError, FlipTunedError, NotAvailableError
from fliptuned.jobs.lock import ModelLockedError, current_holder
from fliptuned.models.catalog import get_entry
from fliptuned.models.tokenizer import tokenizer_identity
from fliptuned.records.schema import RecordType
from fliptuned.registry import repositories
from fliptuned.registry.db import connect
from fliptuned.services import configs
from fliptuned.services.datasets import (
    BUILDER_VERSION,
    BuildDatasetRequest,
    build_dataset,
    dataset_id_for,
    fingerprint,
    read_manifest,
)
from fliptuned.services.review import load_reviewed, open_registry, resolve_source_ids
from fliptuned.services.runs import PLAN_FILE
from fliptuned.services.training import (
    PreflightFailedError,
    TrainRequest,
    TrainStart,
    start_training,
)


class DataChangesRequest(BaseModel):
    home: str | None = None
    run_id: str


class DataChanges(BaseModel):
    run_id: str
    config_name: str
    dataset_id: str = Field(description="The dataset the run trained on.")
    dataset_name: str
    examples_then: dict[str, int] = Field(description="Examples per split in that dataset.")
    approved_then: int = Field(description="Approved answers that dataset was built from.")
    approved_now: int = Field(description="Approved answers in the same sources now.")
    pending_review: int = Field(description="Answers in those sources still waiting for review.")
    sources_now: list[str] = Field(description="Names of the sources a rebuild would read.")
    new_sources: list[str] = Field(description="Sources added since (when the dataset uses all).")
    removed_sources: list[str] = Field(description="Sources the run used that are gone now.")
    data_changed: bool = Field(
        description="The approved answers (or decisions) differ from what the run trained on."
    )
    builder_updated: bool = Field(
        description="FlipTuned's dataset builder changed since, so a rebuild may differ."
    )
    up_to_date: bool = Field(description="True when a rebuild would give exactly the same dataset.")
    blocked: str | None = Field(
        default=None, description="Why the run can't be retrained on its data settings, if so."
    )
    current: str = Field(
        description="Fingerprint of the data now; pass it back to retrain as `expected`."
    )
    summary: str = Field(description="What changed, in one or two plain sentences.")


class RetrainRequest(BaseModel):
    home: str | None = None
    run_id: str
    allow_download: bool = Field(
        default=False, description="Download the tokenizer and model files if missing."
    )
    expected: str | None = Field(
        default=None,
        description="The `current` fingerprint you saw; if the data changed again since, nothing "
        "is started.",
    )


class RetrainStart(BaseModel):
    changes: DataChanges
    dataset_id: str
    dataset_built: bool = Field(description="False when that build already existed and was reused.")
    dataset_examples: dict[str, int]
    dataset_warnings: list[str]
    train: TrainStart


class _Context(BaseModel):
    changes: DataChanges
    dataset_config: DatasetConfig
    train_config: dict


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _context(home: str | None, run_id: str) -> _Context:
    paths = open_registry(home)
    with connect(paths.db) as conn:
        run = repositories.get_run(conn, run_id)
        source_rows = repositories.list_data_sources(conn)
    if run is None:
        raise NotAvailableError(
            f"No run {run_id}.", hint="See the Runs screen or `fliptuned jobs list`."
        )
    run_dir = Path(run["run_dir"])
    try:
        plan = json.loads((run_dir / PLAN_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NotAvailableError(
            f"Run {run_id} has no {PLAN_FILE}, so its settings are unknown.",
            hint="Start a new run from Training config instead.",
        ) from None
    dataset_id = str(plan["dataset_id"])
    with connect(paths.db) as conn:
        row = repositories.get_dataset(conn, dataset_id)
    folder = Path(row["path"]) if row is not None else paths.datasets / dataset_id
    manifest = read_manifest(folder)
    config = DatasetConfig.model_validate(manifest.config)
    names = {r["id"]: r["name"] for r in source_rows}

    blocked = None
    items = []
    source_ids: list[str] = []
    try:
        with connect(paths.db) as conn:
            source_ids = resolve_source_ids(conn, paths, config.source_ids)
            reviewed = load_reviewed(conn, paths, source_ids)
        items = [(r.source_id, r.record) for r in reviewed]
    except FlipTunedError as exc:
        blocked = f"{exc.message} {exc.hint or ''}".strip()

    qa = [record for _, record in items if record.record_type is RecordType.QA_PAIR]
    approved_now = sum(1 for r in qa if r.status is RecordStatus.APPROVED)
    pending = sum(1 for r in qa if r.status is RecordStatus.PENDING_REVIEW)
    excluded = manifest.counts.excluded
    approved_then = (
        manifest.counts.included
        + excluded.get(REASON_DUPLICATE, 0)
        + excluded.get(REASON_TOO_LONG, 0)
    )
    # Recomputed with the builder version that made the dataset, so only data changes count here.
    current = fingerprint(config, manifest.model, items, manifest.builder_version)
    data_changed = blocked is None and current != manifest.fingerprint
    builder_updated = manifest.builder_version != BUILDER_VERSION
    up_to_date = blocked is None and not data_changed and not builder_updated
    then_ids = set(manifest.sources)
    new_sources = [names.get(s, s) for s in source_ids if s not in then_ids]
    removed_sources = [names.get(s, s) for s in sorted(then_ids) if s not in source_ids]

    if blocked:
        summary = f"This run's data can't be rebuilt: {blocked}"
    elif up_to_date:
        summary = (
            "Nothing changed: this run was trained on exactly the approved answers you have now."
        )
    elif not data_changed:
        summary = (
            "Your approved answers haven't changed, but FlipTuned's dataset builder was updated "
            "since this run was trained, so a rebuild may filter or split them differently."
        )
    else:
        delta = approved_now - approved_then
        if delta:
            summary = (
                f"{_plural(approved_now, 'approved answer')} now, {approved_then} when this run "
                f"was trained ({delta:+d})."
            )
        else:
            summary = (
                f"Still {_plural(approved_now, 'approved answer')}, but some answers or decisions "
                "changed since this run was trained."
            )
        if new_sources:
            summary += (
                f" New source{'s' if len(new_sources) > 1 else ''}: {', '.join(new_sources)}."
            )
        if removed_sources:
            summary += f" No longer there: {', '.join(removed_sources)}."
        if builder_updated:
            summary += " FlipTuned's dataset builder was also updated since."
    if pending and not blocked:
        summary += (
            f" {_plural(pending, 'answer')} still wait{'s' if pending == 1 else ''} for review "
            "and won't be included until approved."
        )

    changes = DataChanges(
        run_id=run_id,
        config_name=str(plan["config"]["name"]),
        dataset_id=dataset_id,
        dataset_name=manifest.name,
        examples_then=dict(manifest.counts.partitions),
        approved_then=approved_then,
        approved_now=approved_now,
        pending_review=pending,
        sources_now=[names.get(s, s) for s in source_ids],
        new_sources=new_sources,
        removed_sources=removed_sources,
        data_changed=data_changed,
        builder_updated=builder_updated,
        up_to_date=up_to_date,
        blocked=blocked,
        current=current,
        summary=summary,
    )
    return _Context(
        changes=changes,
        dataset_config=config,
        train_config=dict(plan["config"]),
    )


def data_changes(request: DataChangesRequest) -> DataChanges:
    """Whether a run's approved data changed since it was trained (no tokenizer is loaded)."""
    return _context(request.home, request.run_id).changes


def retrain(request: RetrainRequest, *, detach: bool) -> RetrainStart:
    """Rebuild the run's dataset from the latest approved data and train with the same settings."""
    ctx = _context(request.home, request.run_id)
    changes = ctx.changes
    if changes.blocked:
        raise ConfigError(
            f"Run {request.run_id} can't be retrained: {changes.blocked}",
            hint="Build a dataset and start training from the Dataset and Training config screens.",
        )
    if request.expected is not None and request.expected != changes.current:
        raise ConfigError(
            "Your data changed again since you looked; nothing was started.",
            hint="Check what changed, then retrain again.",
        )
    if changes.up_to_date:
        raise ConfigError(
            f"Nothing changed since run {request.run_id}: it was trained on exactly the approved "
            "answers you have now.",
            hint="Approve or add answers first, or change settings in Training config.",
        )

    paths = open_registry(request.home)
    with connect(paths.db) as conn:
        holder = current_holder(conn)
        job = repositories.get_job(conn, holder) if holder else None
    if job is not None:
        # Checked before building, so nothing is built while training couldn't start anyway.
        raise ModelLockedError(
            f"Another job is using the model: {job['id']} ({job['type']}, {job['status']}); "
            "nothing was started.",
            hint="Wait for it to finish, or cancel it, then retrain.",
        )
    config = ctx.dataset_config
    with connect(paths.db) as conn:
        source_ids = resolve_source_ids(conn, paths, config.source_ids)
        items = [(r.source_id, r.record) for r in load_reviewed(conn, paths, source_ids)]
    identity = tokenizer_identity(get_entry(config.model_catalog_id))
    new_id = dataset_id_for(config.name, fingerprint(config, identity, items))
    with connect(paths.db) as conn:
        existing = repositories.get_dataset(conn, new_id)
    if new_id == changes.dataset_id:
        raise ConfigError(
            f"Rebuilding would give the same dataset ({new_id}) run {request.run_id} used.",
            hint="Approve or add answers first, or change settings in Training config.",
        )
    if existing is not None:
        manifest = read_manifest(Path(existing["path"]))
        built = False
        examples = dict(manifest.counts.partitions)
        warnings = [w.message for w in manifest.warnings]
    else:
        dataset_path = configs.materialize_config(
            request.home, "dataset", configs.ConfigInput(config=config.model_dump(mode="json"))
        )
        result = build_dataset(
            BuildDatasetRequest(
                config_path=dataset_path, home=request.home, allow_download=request.allow_download
            )
        )
        new_id = result.dataset_id
        built = True
        examples = dict(result.counts.partitions)
        warnings = [w.message for w in result.warnings]

    train_config = {**ctx.train_config, "dataset_id": new_id}
    train_path = configs.materialize_config(
        request.home, "train", configs.ConfigInput(config=train_config)
    )
    try:
        start = start_training(
            TrainRequest(
                config_path=train_path, home=request.home, allow_download=request.allow_download
            ),
            detach=detach,
        )
    except PreflightFailedError as exc:
        raise PreflightFailedError(
            f"Dataset {new_id} is ready with your latest data, but training didn't start. "
            f"{exc.message}",
            hint=exc.hint,
            details=exc.details,
        ) from None
    return RetrainStart(
        changes=changes,
        dataset_id=new_id,
        dataset_built=built,
        dataset_examples=examples,
        dataset_warnings=warnings,
        train=start,
    )
