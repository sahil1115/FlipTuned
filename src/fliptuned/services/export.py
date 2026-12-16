"""Export a trained run (SPEC §16).

Every export writes a folder (``<run_dir>/exports/<export_id>/``, or under the config's
``out_dir``) with ``adapter/`` (the best adapter), the generated backend config, the run's
``run_metadata.json`` and ``export.json``: the base model reference (repo, revision, license),
backend, artifact format, chat-template kwargs and checksum, and the exact system prompt the
adapter was trained with (prompts must use it unchanged).

With ``merge`` a ``merge_export`` job (model lock) adds ``merged/``, a standalone model with the
adapter merged in, through the run's backend. It then runs a 5-prompt before/after check: the
first five general-regression prompts (synthetic), greedy, on base + adapter ("before") and on the
merged model ("after"), and records in ``merge_check.json`` which answers came out identical.
Where the backend can score a given reply (Transformers + PEFT), it also measures drift on the
adapter's own answer tokens, teacher-forced: how often the merged model's top token is the
adapter's, and how far each token's log-probability moved. A near-tie can change a greedy answer
while these stay tiny; real drift moves them.

With ``gguf`` (``f16`` or ``q8_0``; implies merge) the job then writes ``gguf/<name>.gguf`` from
the merged weights and an Ollama ``gguf/Modelfile`` with the exact system prompt, a chat template
proven to render like the model's own, and greedy decoding (``exports/gguf.py``,
``exports/ollama.py``). It checks free disk space first and reads the file back afterwards.
Exports are recorded in the registry.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import shutil
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from fliptuned.config.app_home import AppPaths
from fliptuned.config.loader import load_config
from fliptuned.config.models import ExportConfig
from fliptuned.errors import FlipTunedError, NotAvailableError
from fliptuned.evaluation.regression import load_regression_set
from fliptuned.exports import gguf as gguf_writer
from fliptuned.exports import ollama
from fliptuned.inference.prompting import chat_messages
from fliptuned.jobs.state import JobType
from fliptuned.jobs.worker import JobCancelled, JobContext
from fliptuned.models.catalog import get_entry
from fliptuned.models.hub import model_files
from fliptuned.platform.detect import GIB, free_disk_gb
from fliptuned.platform.paths import remove_tree
from fliptuned.registry import repositories
from fliptuned.registry.db import connect, utc_now
from fliptuned.services.jobs import JobInfo, _submit
from fliptuned.services.review import open_registry
from fliptuned.services.runs import METADATA_FILE, RunArtifacts, load_run
from fliptuned.training.backends import get_backend, load_model
from fliptuned.training.backends.base import GenerationConfig, TokenScores

EXPORT_FILE = "export.json"
CHECK_FILE = "merge_check.json"
CHECK_PROMPTS = 5
CHECK_MAX_NEW_TOKENS = 64

HOW_TO_USE = {
    "hf_peft": (
        "Load the base model (repo at revision) with Transformers, then "
        "peft.PeftModel.from_pretrained(model, 'adapter'). Build prompts with the model's chat "
        "template (with chat_template_kwargs) and exactly this system_prompt. If task_instructions is "
        "not empty, the user message is the task's instruction, a blank line, then the question."
    ),
    "mlx": (
        "mlx_lm.load(<base model folder>, adapter_path='adapter'). Build prompts with the model's "
        "chat template (with chat_template_kwargs) and exactly this system_prompt. If "
        "task_instructions is not empty, the user message is the task's instruction, a blank "
        "line, then the question."
    ),
}


class GgufChoice(StrEnum):
    """GGUF weight types FlipTuned can write (pure Python, no llama.cpp tools needed)."""

    F16 = "f16"
    Q8_0 = "q8_0"


class ExportRequest(BaseModel):
    home: str | None = None
    run_id: str = Field(description="The training run to export (it must have finished).")
    config_path: str | None = Field(default=None, description="Export config (YAML).")
    merge: bool | None = Field(
        default=None,
        description="Also build a merged standalone model. Empty = the config's value.",
    )
    allow_download: bool = Field(default=False, description="Download model files if missing.")
    gguf: Literal["none", "f16", "q8_0"] | None = Field(
        default=None,
        description="Also write a GGUF file with an Ollama Modelfile. Empty = the config's value.",
    )


class GgufExport(BaseModel):
    file: str = Field(description="The GGUF file.")
    gguf_type: str
    size_bytes: int
    modelfile: str = Field(description="The Ollama Modelfile next to it.")
    ollama_name: str
    ollama_command: str = Field(description="Command that adds the model to Ollama.")
    has_template: bool
    has_system: bool


class CheckItem(BaseModel):
    prompt_id: str
    identical: bool
    before_tokens: int
    after_tokens: int
    first_difference: int | None = Field(description="Character where the answers first differ.")
    top_token_agreement: float | None = Field(
        default=None,
        description="Share of the adapter's answer tokens where the merged model's top choice "
        "is the same (teacher-forced).",
    )
    max_logprob_change: float | None = Field(
        default=None, description="Largest change in an answer token's log-probability."
    )


class MergeCheckSummary(BaseModel):
    prompts: int
    identical: int
    top_token_agreement: float | None = None
    max_logprob_change: float | None = None


class MergeCheck(BaseModel):
    prompts: int
    identical: int
    max_new_tokens: int
    items: list[CheckItem]
    scored_tokens: int = Field(
        default=0, description="Answer tokens scored by both models (0: backend can't score)."
    )
    top_token_agreement: float | None = Field(
        default=None, description="Over all scored tokens; 1.0 means no greedy choice changed."
    )
    mean_logprob_change: float | None = Field(
        default=None, description="Mean absolute change in an answer token's log-probability."
    )
    max_logprob_change: float | None = None


class ExportResult(BaseModel):
    export_id: str
    run_id: str
    kind: Literal["adapter", "merged"]
    path: str
    files: list[str]
    merged_path: str | None = None
    merged_precision: str | None = None
    check: MergeCheck | None = None
    gguf: GgufExport | None = None
    notes: list[str] = Field(default_factory=list)


class ExportStart(BaseModel):
    export_id: str
    path: str
    merge: bool
    result: ExportResult | None = Field(description="Ready now when no merge was asked for.")
    job: JobInfo | None = Field(description="The merge job, when a merge was asked for.")


def new_export_id() -> str:
    return f"ex_{datetime.now(UTC):%Y%m%d%H%M%S}_{secrets.token_hex(3)}"


def _write_json(path: Path, data: Any) -> None:
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _export_manifest(run: RunArtifacts, export_id: str, kind: str, files: list[str]) -> dict:
    selection = run.selection
    entry = get_entry(run.catalog_id)
    source = entry.sources[selection.backend.value]
    model = run.meta.get("model", {})
    return {
        "export_id": export_id,
        "run_id": run.run_id,
        "created_at": utc_now(),
        "kind": kind,
        "base_model": {
            "catalog_id": entry.id,
            "repo": source.repo,
            "revision": source.revision,
            "license": entry.license,
            "model_card_url": entry.model_card_url,
        },
        "backend": selection.backend.value,
        "device": selection.device,
        "precision": selection.precision,
        "artifact_format": get_backend(selection.backend).artifact_format(),
        "chat_template_kwargs": entry.chat_template_kwargs,
        "template_checksum": model.get("template_checksum"),
        "system_prompt": run.system_prompt,
        "system_prompt_sha256": hashlib.sha256(run.system_prompt.encode("utf-8")).hexdigest(),
        "task_instructions": run.plan.get("task_instructions") or {},
        "files": files,
        "how_to_use": HOW_TO_USE[selection.backend.value],
        "license_note": f"The base model's license ({entry.license}) applies to this export.",
        "merged": None,
    }


def export_run(request: ExportRequest, *, detach: bool) -> ExportStart:
    """Write the adapter export now; with merge, submit the merge job (refused while another job
    holds the model)."""
    paths = open_registry(request.home)
    run = load_run(paths, request.run_id)
    assert run.adapter is not None
    get_backend(run.selection.backend)  # fails clearly off-platform
    config = (
        load_config(Path(request.config_path).expanduser().resolve(), ExportConfig)
        if request.config_path
        else ExportConfig()
    )
    gguf = config.gguf if request.gguf is None else request.gguf
    merge = (config.merge if request.merge is None else request.merge) or gguf != "none"
    export_id = new_export_id()
    root = (
        Path(config.out_dir).expanduser().resolve() if config.out_dir else run.run_dir / "exports"
    )
    out = root / (export_id if not config.out_dir else f"{run.run_id}-{export_id}")
    out.mkdir(parents=True)

    shutil.copytree(run.adapter, out / "adapter")
    files = ["adapter/"]
    backend_config = run.meta.get("backend_config_file")
    if backend_config and (run.run_dir / backend_config).exists():
        shutil.copyfile(run.run_dir / backend_config, out / backend_config)
        files.append(backend_config)
    shutil.copyfile(run.run_dir / METADATA_FILE, out / "run_metadata.json")
    files += ["run_metadata.json", EXPORT_FILE]
    kind = "merged" if merge else "adapter"
    manifest = _export_manifest(run, export_id, kind, files)
    _write_json(out / EXPORT_FILE, manifest)
    with connect(paths.db) as conn:
        repositories.insert_export(
            conn,
            export_id=export_id,
            run_id=run.run_id,
            kind=kind,
            status="queued" if merge else "succeeded",
            path=str(out),
            metadata={"files": files, "gguf_type": gguf},
        )
    if not merge:
        result = ExportResult(
            export_id=export_id, run_id=run.run_id, kind="adapter", path=str(out), files=files
        )
        return ExportStart(export_id=export_id, path=str(out), merge=False, result=result, job=None)
    params = {"export_id": export_id, "allow_download": request.allow_download, "gguf": gguf}
    try:
        job = _submit(request.home, JobType.MERGE_EXPORT, params, detach, run_id=run.run_id)
    except FlipTunedError:
        with connect(paths.db) as conn:
            repositories.update_export(conn, export_id, status="failed")
        raise
    return ExportStart(export_id=export_id, path=str(out), merge=True, result=None, job=job)


def _first_difference(a: str, b: str) -> int | None:
    if a == b:
        return None
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def _drift(before: TokenScores | None, after: TokenScores | None) -> tuple[int, list[float]] | None:
    """(positions where both models' top token agree, |log-prob change| per answer token)."""
    if before is None or after is None or len(before.logprobs) != len(after.logprobs):
        return None
    same = sum(x == y for x, y in zip(before.top_ids, after.top_ids, strict=True))
    return same, [abs(x - y) for x, y in zip(before.logprobs, after.logprobs, strict=True)]


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 6) if whole else None


def execute_merge(ctx: JobContext) -> dict[str, Any]:
    """Handler of the ``merge_export`` job."""
    paths: AppPaths = ctx.paths
    export_id = ctx.params["export_id"]
    allow_download = bool(ctx.params.get("allow_download"))
    gguf_type = ctx.params.get("gguf") or "none"
    with connect(paths.db) as conn:
        row = repositories.get_export(conn, export_id)
        repositories.update_export(conn, export_id, status="running")
    out = Path(row["path"])
    status = "failed"
    gguf_export: GgufExport | None = None
    gguf_notes: list[str] = []
    try:
        run = load_run(paths, row["run_id"])
        assert run.adapter is not None
        selection = run.selection
        entry = get_entry(run.catalog_id)
        backend = get_backend(selection.backend)
        model_dir = model_files(entry, selection.backend.value, allow_download=allow_download)
        if gguf_type != "none":
            gguf_writer.architecture_of(model_dir)  # unsupported model: fail before merging
        merged_dir = out / "merged"
        if merged_dir.exists():
            remove_tree(merged_dir)
        ctx.progress(0, CHECK_PROMPTS * 2 + 1, "merging the adapter into the model")
        merged = backend.merge(
            entry,
            selection,
            model_dir,
            out / "adapter",
            merged_dir,
            dequantize=gguf_type != "none",
        )
        ctx.progress(1, CHECK_PROMPTS * 2 + 1, "merged")

        prompts = load_regression_set().items[:CHECK_PROMPTS]
        generation = GenerationConfig(max_new_tokens=CHECK_MAX_NEW_TOKENS)
        answers: dict[str, list] = {}
        scores: dict[str, list[TokenScores | None]] = {"before": [], "after": []}
        step = 1
        for label, load in (
            ("before", lambda: load_model(entry, selection, adapter_path=run.adapter)),
            (
                "after",
                lambda: (
                    backend,
                    backend.load_for_inference(
                        entry,
                        selection.model_copy(update={"precision": merged.precision}),
                        merged_dir,
                    ),
                ),
            ),
        ):
            model_backend, loaded = load()
            try:
                answers[label] = []
                for index, item in enumerate(prompts):
                    ctx.check_cancel()
                    messages = chat_messages(
                        run.system_prompt, [{"role": "user", "content": item.prompt}]
                    )
                    reply = model_backend.generate(loaded, messages, generation)
                    answers[label].append(reply)
                    # Both models score the adapter's ("before") answer tokens.
                    tokens = answers["before"][index].token_ids
                    scores[label].append(
                        model_backend.score_tokens(loaded, messages, tokens)
                        if tokens is not None
                        else None
                    )
                    step += 1
                    ctx.progress(step, CHECK_PROMPTS * 2 + 1, f"{label} merge: prompt {step - 1}")
            finally:
                model_backend.unload(loaded)
        drift = [_drift(b, a) for b, a in zip(scores["before"], scores["after"], strict=True)]
        items = [
            CheckItem(
                prompt_id=item.id,
                identical=before.text == after.text,
                before_tokens=before.completion_tokens,
                after_tokens=after.completion_tokens,
                first_difference=_first_difference(before.text, after.text),
                top_token_agreement=_share(d[0], len(d[1])) if d else None,
                max_logprob_change=round(max(d[1]), 6) if d and d[1] else None,
            )
            for item, before, after, d in zip(
                prompts, answers["before"], answers["after"], drift, strict=True
            )
        ]
        changes = [c for d in drift if d for c in d[1]]
        same = sum(d[0] for d in drift if d)
        scored = all(d is not None for d in drift)
        check = MergeCheck(
            prompts=len(items),
            identical=sum(i.identical for i in items),
            max_new_tokens=CHECK_MAX_NEW_TOKENS,
            items=items,
            scored_tokens=len(changes) if scored else 0,
            top_token_agreement=_share(same, len(changes)) if scored and changes else None,
            mean_logprob_change=round(sum(changes) / len(changes), 6)
            if scored and changes
            else None,
            max_logprob_change=round(max(changes), 6) if scored and changes else None,
        )
        _write_json(out / CHECK_FILE, check.model_dump(mode="json"))
        if gguf_type != "none":
            gguf_export, gguf_notes = _write_gguf(ctx, run, entry, merged_dir, out, gguf_type)
        manifest = json.loads((out / EXPORT_FILE).read_text(encoding="utf-8"))
        manifest["files"] = [*manifest["files"], "merged/", CHECK_FILE]
        if gguf_export is not None:
            manifest["files"].append("gguf/")
            manifest["gguf"] = {
                "file": f"gguf/{Path(gguf_export.file).name}",
                "type": gguf_export.gguf_type,
                "size_bytes": gguf_export.size_bytes,
                "modelfile": "gguf/Modelfile",
                "ollama_name": gguf_export.ollama_name,
                "template_in_modelfile": gguf_export.has_template,
                "system_prompt_in_modelfile": gguf_export.has_system,
            }
        manifest["merged"] = {
            "path": "merged/",
            "precision": merged.precision,
            "notes": merged.notes,
            "check": {
                "prompts": check.prompts,
                "identical": check.identical,
                "top_token_agreement": check.top_token_agreement,
                "max_logprob_change": check.max_logprob_change,
            },
        }
        _write_json(out / EXPORT_FILE, manifest)
        status = "succeeded"
    except (JobCancelled, KeyboardInterrupt):
        status = "cancelled"
        raise
    finally:
        metadata = None
        if status == "succeeded":
            metadata = {
                "files": manifest["files"],
                "gguf_type": gguf_type,
                "check": manifest["merged"]["check"],
            }
            if gguf_export is not None:
                metadata["gguf"] = gguf_export.model_dump(mode="json")
        with connect(paths.db) as conn:
            repositories.update_export(conn, export_id, status=status, metadata=metadata)
    notes = list(merged.notes)
    if check.identical < check.prompts:
        notes.append(
            f"{check.prompts - check.identical} of {check.prompts} check answers differ between "
            "the adapter and the merged model; see merge_check.json."
        )
    if check.top_token_agreement is not None and check.max_logprob_change is not None:
        notes.append(
            f"Drift on {check.scored_tokens} answer tokens: the merged model's top choice matches "
            f"the adapter's at {check.top_token_agreement:.1%} of them; the largest change in a "
            f"token's log-probability is {check.max_logprob_change:.4f}."
        )
    return ExportResult(
        export_id=export_id,
        run_id=run.run_id,
        kind="merged",
        path=str(out),
        files=manifest["files"],
        merged_path=str(merged_dir),
        merged_precision=merged.precision,
        check=check,
        gguf=gguf_export,
        notes=notes + gguf_notes,
    ).model_dump(mode="json")


def _write_gguf(
    ctx: JobContext, run: RunArtifacts, entry: Any, merged_dir: Path, out: Path, gguf_type: str
) -> tuple[GgufExport, list[str]]:
    """Write ``gguf/<name>.gguf`` and ``gguf/Modelfile`` from the merged model; returns the
    export's details and notes for the user."""
    from transformers import AutoTokenizer

    name = ollama.model_name(str(run.plan.get("config", {}).get("name") or run.run_id))
    folder = out / "gguf"
    if folder.exists():
        remove_tree(folder)
    folder.mkdir(parents=True)
    needed = gguf_writer.estimated_size(merged_dir, gguf_type)
    drive, free_gb = free_disk_gb(folder)
    if free_gb is not None and free_gb * GIB < needed * 1.05 + 64 * 1024**2:
        raise NotAvailableError(
            f"Not enough free disk space for the GGUF file: it needs about "
            f"{needed / GIB:.1f} GB and {drive} has {free_gb:g} GB free.",
            hint="Free some space, or pick q8_0 (about half the size of f16).",
        )
    target = folder / f"{name}-{gguf_type}.gguf"

    def progress(done: int, total: int) -> None:
        ctx.check_cancel()
        ctx.progress(done, total, f"writing the GGUF file: tensor {done} of {total}")

    written = gguf_writer.write_gguf(
        merged_dir,
        target,
        gguf_type,
        name=name,
        chat_template_kwargs=entry.chat_template_kwargs,
        progress=progress,
    )
    back = gguf_writer.read_back(target)
    if back["architecture"] != written.architecture or len(back["tensors"]) != written.tensors:
        raise FlipTunedError(
            "The GGUF file didn't read back as written.",
            hint=f"Delete {target} and export again.",
        )
    tokenizer = AutoTokenizer.from_pretrained(merged_dir, local_files_only=True)
    template = ollama.go_template(tokenizer, entry.chat_template_kwargs)
    modelfile = ollama.build_modelfile(
        gguf_name=target.name,
        system_prompt=run.system_prompt,
        template=template,
        license_name=entry.license,
        run_id=run.run_id,
        ollama_name=name,
        task_instructions=run.plan.get("task_instructions") or None,
    )
    (folder / "Modelfile").write_bytes(modelfile.text.encode("utf-8"))
    return GgufExport(
        file=str(target),
        gguf_type=gguf_type,
        size_bytes=written.size_bytes,
        modelfile=str(folder / "Modelfile"),
        ollama_name=name,
        ollama_command=f'ollama create {name} -f "{folder / "Modelfile"}"',
        has_template=modelfile.has_template,
        has_system=modelfile.has_system,
    ), modelfile.notes


class ExportInfo(BaseModel):
    id: str
    run_id: str
    kind: str
    status: str
    path: str
    created_at: str
    gguf_type: str = Field(default="none", description="GGUF type asked for: none, f16 or q8_0.")
    gguf: GgufExport | None = None
    check: MergeCheckSummary | None = Field(
        default=None, description="The before/after merge check (merged exports)."
    )


def list_exports(home: str | None, run_id: str | None = None) -> list[ExportInfo]:
    paths = open_registry(home)
    with connect(paths.db) as conn:
        rows = repositories.list_exports(conn, run_id)
    return [
        ExportInfo(
            id=r["id"],
            run_id=r["run_id"],
            kind=r["kind"],
            status=r["status"],
            path=r["path"],
            created_at=r["created_at"],
            gguf_type=json.loads(r["metadata_json"] or "{}").get("gguf_type") or "none",
            gguf=_gguf_info(r["metadata_json"]),
            check=_check_info(r["metadata_json"]),
        )
        for r in rows
    ]


def _check_info(metadata_json: str | None) -> MergeCheckSummary | None:
    data = json.loads(metadata_json or "{}").get("check")
    return MergeCheckSummary.model_validate(data) if data else None


def _gguf_info(metadata_json: str | None) -> GgufExport | None:
    data = json.loads(metadata_json or "{}").get("gguf")
    return GgufExport.model_validate(data) if data else None
