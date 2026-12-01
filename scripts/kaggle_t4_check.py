"""Check FlipTuned's NVIDIA path on a Kaggle T4 (or any Linux NVIDIA machine), synthetic data only.

Paste this file into one Kaggle notebook cell (Settings: Accelerator "GPU T4 x1", Internet on) after
adding the FlipTuned source as a private Kaggle dataset named ``fliptuned-src`` (see docs/kaggle.md).

It uses only the synthetic fixtures in ``tests/fixtures/`` and the sample configs. Never point it
at real data: Kaggle is a cloud service. Each step has a time budget, and the whole run stops
starting new steps after ``--budget-min`` minutes (default 60). Results go to
``fliptuned_t4_summary.txt``: exit codes, durations, counts and the last lines of each step's
output; no Q&A text.

    python kaggle_t4_check.py --dry-run     # list the steps, run nothing
    python kaggle_t4_check.py               # run on Kaggle
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROMPT = "Write a Python function that returns the sum of a list of numbers."
TAIL_LINES = 15
FAILED_TAIL_LINES = 60


@dataclass
class Step:
    name: str
    argv: list[str]
    budget_min: float
    cwd: str = "repo"  # "repo" or "work"
    capture_json: bool = False  # parse the JSON result printed on stdout


@dataclass
class Context:
    work: Path
    repo: Path
    home: Path
    summary: Path
    deadline: float
    env: dict[str, str] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    run_ids: dict[str, str] = field(default_factory=dict)

    def log(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)
        self.summary.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _yaml(path: Path, data: dict) -> str:
    """JSON is valid YAML, so configs are written without needing PyYAML here."""
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return str(path)


def _configs(ctx: Context) -> dict[str, str]:
    folder = ctx.work / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    base = {
        "kind": "dataset",
        "split": {"train": 0.8, "valid": 0.1, "test": 0.1},
        "seed": 42,
        "max_seq_length": 1024,
    }
    train = {
        "kind": "train",
        "backend": "hf_peft",
        "device": "cuda",
        "preset": "quick",
        "training": {"max_epochs": 1, "eval_every_steps": 10},
    }
    return {
        "dataset_05b": _yaml(
            folder / "dataset_05b.yaml",
            {**base, "name": "t4-qwen05b", "model_catalog_id": "qwen2.5-coder-0.5b"},
        ),
        "train_fp16": _yaml(
            folder / "train_fp16.yaml",
            {
                **train,
                "name": "t4-auto",
                "precision": "auto",
                "model": {"catalog_id": "qwen2.5-coder-0.5b"},
            },
        ),
        "dataset_15b": _yaml(
            folder / "dataset_15b.yaml",
            {**base, "name": "t4-qwen15b", "model_catalog_id": "qwen2.5-coder-1.5b"},
        ),
        "train_qlora": _yaml(
            folder / "train_qlora.yaml",
            {
                **train,
                "name": "t4-qlora",
                "precision": "qlora_4bit",
                "model": {"catalog_id": "qwen2.5-coder-1.5b"},
            },
        ),
    }


TORCH_CHECK = (
    "import torch; ok = torch.cuda.is_available(); "
    "print('torch', torch.__version__, 'cuda runtime', torch.version.cuda, 'available', ok); "
    "ok and print('device', torch.cuda.get_device_name(0), "
    "'capability', torch.cuda.get_device_capability(0), "
    "'native bf16', torch.cuda.is_bf16_supported(including_emulation=False))"
)


def _training(fliptuned: list[str], home: list[str], label: str, dataset: str, train: str):
    return [
        Step(
            f"build dataset ({label})",
            [*fliptuned, "build-dataset", "--config", dataset, "--allow-download", *home],
            3,
        ),
        Step(
            f"train ({label})",
            [*fliptuned, "train", "--config", train, "--allow-download", "--json", *home],
            10,
            capture_json=True,
        ),
    ]


def steps(ctx: Context, cfg: dict[str, str]) -> list[Step]:
    """Most valuable first: if time runs out, the long CPU test suites are what gets skipped."""
    home = ["--home", str(ctx.home)]
    uv = [sys.executable, "-m", "uv"]  # works even when pip's script folder isn't on PATH
    uv_run = [*uv, "run", "--no-sync"]
    fliptuned = [*uv_run, "fliptuned"]
    run_05b = "{run:0.5B auto precision}"
    extras = ["--extra", "cuda", "--extra", "qlora", "--extra", "web", "--extra", "dev"]
    gpu_query = ["--query-gpu=name,memory.total,driver_version", "--format=csv"]
    out = [
        Step("gpu", ["nvidia-smi", *gpu_query], 1, "work"),
        Step("install uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], 3, "work"),
        Step("python 3.12", [*uv, "python", "install", "3.12"], 3),
        Step("uv sync", [*uv, "sync", *extras], 12),
        Step("torch sees the GPU", [*uv_run, "python", "-c", TORCH_CHECK], 2),
        Step("doctor", [*fliptuned, "doctor", *home], 2),
        Step(
            "pytest -m cuda", [*uv_run, "pytest", "-m", "cuda", "-q", "-s", "-rf", "--tb=short"], 10
        ),
    ]
    for config in ("configs/ingest.sample.yaml", "configs/ingest-synthetic.sample.yaml"):
        name = f"ingest {Path(config).name}"
        out.append(Step(name, [*fliptuned, "ingest", "--config", config, *home], 2))
    label = "0.5B auto precision"
    out += _training(fliptuned, home, label, cfg["dataset_05b"], cfg["train_fp16"])
    out += [
        Step(
            "evaluate 5 items (0.5B run)",
            [*fliptuned, "evaluate", "--run", run_05b, "--limit", "5", "--allow-download", *home],
            6,
        ),
        Step(
            "chat one prompt (0.5B run)",
            [*fliptuned, "chat", "--run", run_05b, "--prompt", PROMPT, *home],
            3,
        ),
        Step(
            "export --merge (0.5B run)",
            [*fliptuned, "export", "--run", run_05b, "--merge", "--allow-download", *home],
            5,
        ),
    ]
    label = "1.5B QLoRA 4-bit"
    out += _training(fliptuned, home, label, cfg["dataset_15b"], cfg["train_qlora"])
    out += [
        Step(
            "pytest (offline suite)",
            [*uv_run, "pytest", "-q", "-p", "no:cacheprovider", "-rf", "--tb=short"],
            8,
        ),
        Step(
            "pytest -m 'tiny and not e2e'",
            [*uv_run, "pytest", "-m", "tiny and not e2e", "-q", "-rf", "--tb=short"],
            15,
        ),
    ]
    return out


def _resolve(argv: list[str], ctx: Context) -> list[str] | None:
    out = []
    for arg in argv:
        if arg.startswith("{run:") and arg.endswith("}"):
            run_id = ctx.run_ids.get(arg[5:-1])
            if run_id is None:
                return None
            arg = run_id
        out.append(arg)
    return out


def _stop_tree(proc: subprocess.Popen) -> None:
    if hasattr(os, "killpg"):  # Linux (Kaggle): the whole process group, so no GPU job lingers
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        proc.kill()


def _train_summary(stdout: str) -> tuple[str | None, str]:
    try:
        data = json.loads(stdout[stdout.index("{") :])
    except ValueError:
        return None, "could not read the training result JSON"
    result = data.get("result") or {}
    keep = (
        "status",
        "steps_done",
        "total_steps",
        "stopped_early",
        "best_eval_loss",
        "best_step",
        "peak_memory_gb",
    )
    stats = {k: result.get(k) for k in keep if k in result}
    return data.get("run_id"), f"run {data.get('run_id')} ({data.get('status')}): {stats}"


def run_step(step: Step, ctx: Context) -> None:
    remaining_min = (ctx.deadline - time.monotonic()) / 60
    ctx.log(f"== {step.name}")
    argv = _resolve(step.argv, ctx)
    if argv is None:
        ctx.log("   skipped (the training run it needs didn't finish)")
        return
    if remaining_min < step.budget_min * 0.5:
        ctx.log(f"   skipped (time budget: {remaining_min:.1f} min left)")
        return
    if shutil.which(argv[0]) is None and not Path(argv[0]).exists():
        ctx.log(f"   failed: '{argv[0]}' not found")
        return
    timeout = min(step.budget_min, remaining_min) * 60
    cwd = ctx.repo if step.cwd == "repo" else ctx.work
    start = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=ctx.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        status = "passed" if proc.returncode == 0 else f"failed (exit {proc.returncode})"
    except subprocess.TimeoutExpired:
        _stop_tree(proc)
        stdout, stderr = proc.communicate()
        status = f"timed out after {timeout / 60:.1f} min"
    ctx.log(f"   {status} in {time.monotonic() - start:.0f} s")
    if step.capture_json and proc.returncode == 0:
        run_id, line = _train_summary(stdout)
        ctx.log(f"   {line}")
        if run_id:
            ctx.run_ids[step.name.removeprefix("train (").removesuffix(")")] = run_id
        stdout = ""
    failed = status != "passed"
    tail = (
        (stdout + "\n" + stderr)
        .strip()
        .splitlines()[-(FAILED_TAIL_LINES if failed else TAIL_LINES) :]
    )
    if step.name.startswith("chat"):  # the reply itself stays out of the summary
        tail = [f"(reply hidden; {len(stdout)} characters of output)"] + stderr.splitlines()[-3:]
    for line in tail:
        ctx.log(f"   | {line[:300]}")
    if failed:  # the job log has the traceback; FlipTuned logs hold no Q&A text
        for match in re.finditer(r"See the job log: (\S+log\.txt)", stdout + stderr):
            log = Path(match.group(1))
            if log.is_file():
                ctx.log(f"   job log {log.parent.name} (last {FAILED_TAIL_LINES} lines):")
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[-FAILED_TAIL_LINES:]:
                    ctx.log(f"   ! {line[:300]}")


def find_source(input_root: Path) -> Path:
    candidates = sorted(
        p.parent for p in input_root.rglob("pyproject.toml") if p.parent.name != "web"
    )
    if not candidates:
        raise SystemExit(
            f"No FlipTuned source (pyproject.toml) under {input_root}. See docs/kaggle.md."
        )
    return min(candidates, key=lambda p: len(p.parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="List the steps and run nothing.")
    parser.add_argument("--input", default="/kaggle/input/fliptuned-src", help="Uploaded source.")
    parser.add_argument("--work", default="/kaggle/working", help="Writable folder.")
    parser.add_argument("--budget-min", type=float, default=60.0, help="Overall time budget.")
    args = parser.parse_args(argv)

    work = Path(args.work)
    ctx = Context(
        work=work,
        repo=work / "fliptuned",
        home=work / "dev-home",
        summary=work / "fliptuned_t4_summary.txt",
        deadline=time.monotonic() + args.budget_min * 60,
    )
    if args.dry_run:
        print(f"Steps (overall budget {args.budget_min:.0f} min):")
        names = ("dataset_05b", "train_fp16", "dataset_15b", "train_qlora")
        for step in steps(ctx, {k: f"<{k}.yaml>" for k in names}):
            print(f"  {step.budget_min:>4.0f} min  {step.name}: {' '.join(step.argv)}")
        return 0

    work.mkdir(parents=True, exist_ok=True)
    source = find_source(Path(args.input))
    if not ctx.repo.exists():
        shutil.copytree(source, ctx.repo)
    ctx.env = {
        **os.environ,
        "FLIPTUNED_HOME": str(ctx.home),
        "UV_CACHE_DIR": "/tmp/uv-cache",
        "UV_LINK_MODE": "copy",
        "PYTHONUTF8": "1",
        "COLUMNS": "250",  # pytest summaries are not cut off
    }
    ctx.log("FlipTuned NVIDIA check (synthetic fixtures only)")
    ctx.log(f"source: {source.name}; budget {args.budget_min:.0f} min")
    cfg = _configs(ctx)
    for step in steps(ctx, cfg):
        run_step(step, ctx)
    ctx.log(f"== done; summary in {ctx.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
