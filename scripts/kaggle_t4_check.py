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
    python kaggle_t4_check.py --suite methods   # KTO and GRPO training instead of the full check
    python kaggle_t4_check.py --suite variants  # DoRA and rsLoRA instead of the full check
    python kaggle_t4_check.py --suite multitask # task instructions and balancing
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
    run_label: str | None = None  # remember the run ID under this label (with capture_json)
    config: tuple[str, dict] | None = None  # written just before the step, {run:...} resolved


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
        _train_step(fliptuned, home, label, train, 10),
    ]


def _train_step(
    fliptuned: list[str],
    home: list[str],
    label: str,
    train: str,
    budget_min: float,
    config: dict | None = None,
) -> Step:
    return Step(
        f"train ({label})",
        [*fliptuned, "train", "--config", train, "--allow-download", "--json", *home],
        budget_min,
        capture_json=True,
        run_label=label,
        config=(train, config) if config is not None else None,
    )


def _setup(ctx: Context, extras: list[str]) -> tuple[list[str], list[str], list[Step]]:
    home = ["--home", str(ctx.home)]
    uv = [sys.executable, "-m", "uv"]  # works even when pip's script folder isn't on PATH
    uv_run = [*uv, "run", "--no-sync"]
    gpu_query = ["--query-gpu=name,memory.total,driver_version", "--format=csv"]
    setup = [
        Step("gpu", ["nvidia-smi", *gpu_query], 1, "work"),
        Step("install uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], 3, "work"),
        Step("python 3.12", [*uv, "python", "install", "3.12"], 3),
        Step("uv sync", [*uv, "sync", *extras], 12),
        Step("torch sees the GPU", [*uv_run, "python", "-c", TORCH_CHECK], 2),
    ]
    return uv_run, home, setup


def method_steps(ctx: Context) -> list[Step]:
    """KTO and GRPO on the 0.5B model: from the base model and after a supervised (SFT) run."""
    folder = ctx.work / "configs"
    extras = ["--extra", "cuda", "--extra", "web", "--extra", "dev"]
    uv_run, home, out = _setup(ctx, extras)
    fliptuned = [*uv_run, "fliptuned"]
    dataset = {
        "kind": "dataset",
        "name": "t4-methods",
        "model_catalog_id": "qwen2.5-coder-0.5b",
        "split": {"train": 0.8, "valid": 0.1, "test": 0.1},
        "seed": 42,
        "max_seq_length": 1024,
        "preference": {"kto_undesirable_from_rejected": True},
    }
    base = {
        "kind": "train",
        "backend": "hf_peft",
        "device": "cuda",
        "precision": "auto",
        "preset": "quick",
        "model": {"catalog_id": "qwen2.5-coder-0.5b"},
    }
    sft = {**base, "name": "t4-sft", "training": {"max_epochs": 1, "eval_every_steps": 10}}
    kto_training = {"max_epochs": 1, "batch_size": 2, "learning_rate": 2.0e-5}
    kto = {**base, "method": "kto", "training": kto_training, "kto": {"beta": 0.1}}
    grpo_options = {"max_steps": 30, "num_generations": 4, "max_completion_length": 128}
    grpo = {**base, "method": "grpo", "training": {"learning_rate": 1.0e-5}, "grpo": grpo_options}
    after_sft = {"init_from_run": "{run:sft}"}

    def cfg(name: str) -> str:
        return str(folder / f"{name}.yaml")

    out += [
        Step("doctor", [*fliptuned, "doctor", *home], 2),
        Step(
            "ingest ingest-synthetic.sample.yaml",
            [*fliptuned, "ingest", "--config", "configs/ingest-synthetic.sample.yaml", *home],
            2,
        ),
        Step(
            "build dataset (with KTO undesirable examples)",
            [*fliptuned, "build-dataset", "--config", cfg("dataset"), "--allow-download", *home],
            3,
            config=(cfg("dataset"), dataset),
        ),
        _train_step(fliptuned, home, "sft", cfg("sft"), 10, sft),
        _train_step(fliptuned, home, "kto", cfg("kto"), 12, {**kto, "name": "t4-kto"}),
        _train_step(
            fliptuned,
            home,
            "kto after sft",
            cfg("kto_after_sft"),
            12,
            {**kto, **after_sft, "name": "t4-kto-after-sft"},
        ),
        _train_step(
            fliptuned,
            home,
            "grpo after sft",
            cfg("grpo_after_sft"),
            30,
            {**grpo, **after_sft, "name": "t4-grpo-after-sft"},
        ),
    ]
    for label in ("kto after sft", "grpo after sft"):
        run = f"{{run:{label}}}"
        out.append(
            Step(
                f"evaluate 5 items ({label})",
                [*fliptuned, "evaluate", "--run", run, "--limit", "5", "--allow-download", *home],
                6,
            )
        )
    out += [
        Step(
            "chat one prompt (grpo after sft)",
            [*fliptuned, "chat", "--run", "{run:grpo after sft}", "--prompt", PROMPT, *home],
            3,
        ),
        _train_step(
            fliptuned,
            home,
            "grpo from the base model",
            cfg("grpo"),
            20,
            {**grpo, "name": "t4-grpo", "grpo": {**grpo_options, "max_steps": 15}},
        ),
        Step(
            "pytest -m slow -k 'kto or grpo' (tiny model, CPU)",
            [*uv_run, "pytest", "-m", "slow", "-k", "kto or grpo", "-q", "-rf", "--tb=short"],
            15,
        ),
    ]
    return out


def steps(ctx: Context, cfg: dict[str, str]) -> list[Step]:
    """Most valuable first: if time runs out, the long CPU test suites are what gets skipped."""
    extras = ["--extra", "cuda", "--extra", "qlora", "--extra", "web", "--extra", "dev"]
    uv_run, home, out = _setup(ctx, extras)
    fliptuned = [*uv_run, "fliptuned"]
    run_05b = "{run:0.5B auto precision}"
    out += [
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


def variant_steps(ctx: Context) -> list[Step]:
    """DoRA and rsLoRA next to plain LoRA (0.5B in fp16, same data and seed), then with QLoRA
    4-bit on the 1.5B model."""
    folder = ctx.work / "configs"
    extras = ["--extra", "cuda", "--extra", "qlora", "--extra", "web", "--extra", "dev"]
    uv_run, home, out = _setup(ctx, extras)
    fliptuned = [*uv_run, "fliptuned"]
    split = {"train": 0.8, "valid": 0.1, "test": 0.1}
    dataset = {"kind": "dataset", "split": split, "seed": 42, "max_seq_length": 1024}
    base = {
        "kind": "train",
        "backend": "hf_peft",
        "device": "cuda",
        "precision": "fp16",
        "preset": "quick",
        "model": {"catalog_id": "qwen2.5-coder-0.5b"},
        "training": {"max_epochs": 1, "eval_every_steps": 10},
    }
    lora = {"rank": 8, "alpha": 16}
    variants = {
        "lora": {"variant": "lora"},
        "dora": {"variant": "dora"},
        "rslora": {"variant": "lora", "use_rslora": True},
        "dora + rslora": {"variant": "dora", "use_rslora": True},
    }

    def cfg(name: str) -> str:
        return str(folder / f"{name.replace(' + ', '_')}.yaml")

    def build(label: str, data: dict) -> Step:
        name = f"dataset_{label}"
        return Step(
            f"build dataset ({label})",
            [*fliptuned, "build-dataset", "--config", cfg(name), "--allow-download", *home],
            3,
            config=(cfg(name), data),
        )

    out += [
        Step("doctor", [*fliptuned, "doctor", *home], 2),
        Step(
            "ingest ingest-synthetic.sample.yaml",
            [*fliptuned, "ingest", "--config", "configs/ingest-synthetic.sample.yaml", *home],
            2,
        ),
        build("0.5B", {**dataset, "name": "t4-variants", "model_catalog_id": "qwen2.5-coder-0.5b"}),
    ]
    for label, options in variants.items():
        config = {**base, "name": f"t4-{label.replace(' + ', '-')}", "lora": {**lora, **options}}
        out.append(_train_step(fliptuned, home, label, cfg(f"train_{label}"), 10, config))
    for label in ("dora", "rslora"):
        run = f"{{run:{label}}}"
        out += [
            Step(
                f"export --merge ({label})",
                [*fliptuned, "export", "--run", run, "--merge", "--allow-download", *home],
                6,
            ),
            Step(
                f"chat one prompt ({label})",
                [*fliptuned, "chat", "--run", run, "--prompt", PROMPT, *home],
                3,
            ),
        ]
    kto = {
        **base,
        "name": "t4-kto-after-dora",
        "method": "kto",
        "init_from_run": "{run:dora}",
        "training": {"max_epochs": 1, "batch_size": 2, "learning_rate": 2.0e-5},
    }
    out += [
        Step(
            "build dataset (0.5B, with KTO undesirable examples)",
            [*fliptuned, "build-dataset", "--config", cfg("dataset_kto"), "--allow-download"]
            + home,
            3,
            config=(
                cfg("dataset_kto"),
                {
                    **dataset,
                    "name": "t4-variants-kto",
                    "model_catalog_id": "qwen2.5-coder-0.5b",
                    "preference": {"kto_undesirable_from_rejected": True},
                },
            ),
        ),
        _train_step(fliptuned, home, "kto after dora", cfg("train_kto_after_dora"), 12, kto),
        build(
            "1.5B", {**dataset, "name": "t4-variants-15b", "model_catalog_id": "qwen2.5-coder-1.5b"}
        ),
        _train_step(
            fliptuned,
            home,
            "1.5B QLoRA 4-bit + DoRA",
            cfg("train_qlora_dora"),
            15,
            {
                **base,
                "name": "t4-qlora-dora",
                "precision": "qlora_4bit",
                "model": {"catalog_id": "qwen2.5-coder-1.5b"},
                "lora": {**lora, "variant": "dora"},
            },
        ),
        _train_step(
            fliptuned,
            home,
            "1.5B QLoRA 4-bit + rsLoRA",
            cfg("train_qlora_rslora"),
            12,
            {
                **base,
                "name": "t4-qlora-rslora",
                "precision": "qlora_4bit",
                "model": {"catalog_id": "qwen2.5-coder-1.5b"},
                "lora": {**lora, "use_rslora": True},
            },
        ),
    ]
    for label in ("dora", "rslora"):
        run = f"{{run:{label}}}"
        out.append(
            Step(
                f"evaluate 5 items ({label})",
                [*fliptuned, "evaluate", "--run", run, "--limit", "5", "--allow-download", *home],
                12,
            )
        )
    out.append(
        Step(
            "pytest -k 'dora or rslora' (unit tests)",
            [*uv_run, "pytest", "-k", "dora or rslora", "-q", "-rf", "--tb=short"],
            5,
        )
    )
    return out


TASK_INSTRUCTIONS = {
    "coding": "Answer with working code first, then a short explanation.",
    "conventions": "Answer with the team convention and one example.",
    "operations": "Answer with the exact steps, numbered.",
    "testing": "Answer with the test code and what it checks.",
}


def multitask_steps(ctx: Context) -> list[Step]:
    """Task instructions, then natural and temperature-balanced training (0.5B, fp16)."""
    folder = ctx.work / "configs"
    extras = ["--extra", "cuda", "--extra", "web", "--extra", "dev"]
    uv_run, home, out = _setup(ctx, extras)
    fliptuned = [*uv_run, "fliptuned"]
    dataset = {
        "kind": "dataset",
        "name": "t4-multitask",
        "model_catalog_id": "qwen2.5-coder-0.5b",
        "split": {"train": 0.8, "valid": 0.1, "test": 0.1},
        "seed": 42,
        "max_seq_length": 1024,
        "multitask": {"task_instructions": TASK_INSTRUCTIONS},
    }
    base = {
        "kind": "train",
        "backend": "hf_peft",
        "device": "cuda",
        "precision": "fp16",
        "preset": "quick",
        "model": {"catalog_id": "qwen2.5-coder-0.5b"},
        "training": {"max_epochs": 1, "eval_every_steps": 10},
    }
    balances = {
        "natural mix": {"balance": "natural"},
        "temperature 2": {"balance": "temperature", "temperature": 2.0},
    }

    def cfg(name: str) -> str:
        return str(folder / f"{name.replace(' ', '_')}.yaml")

    out += [
        Step("doctor", [*fliptuned, "doctor", *home], 2),
        Step(
            "ingest ingest-synthetic.sample.yaml",
            [*fliptuned, "ingest", "--config", "configs/ingest-synthetic.sample.yaml", *home],
            2,
        ),
        Step(
            "build dataset (task instructions)",
            [*fliptuned, "build-dataset", "--config", cfg("dataset"), "--allow-download", *home],
            3,
            config=(cfg("dataset"), dataset),
        ),
    ]
    for label, multitask in balances.items():
        config = {**base, "name": f"t4-{label.replace(' ', '-')}", "multitask": multitask}
        out.append(_train_step(fliptuned, home, label, cfg(f"train {label}"), 10, config))
    temperature = "{run:temperature 2}"
    out += [
        Step(
            "chat one prompt with --task testing (temperature 2)",
            [*fliptuned, "chat", "--run", temperature, "--task", "testing", "--prompt", PROMPT]
            + home,
            3,
        ),
        Step(
            "evaluate 5 items (temperature 2)",
            [*fliptuned, "evaluate", "--run", temperature, "--limit", "5"]
            + ["--allow-download", *home],
            8,
        ),
        Step(
            "pytest -k 'multitask or task_instruction' (unit tests)",
            [*uv_run, "pytest", "-k", "multitask or task_instruction", "-q", "-rf", "--tb=short"],
            3,
        ),
        Step(
            "evaluate 5 items (natural mix)",
            [*fliptuned, "evaluate", "--run", "{run:natural mix}", "--limit", "5"]
            + ["--allow-download", *home],
            8,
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


def _write_config(step: Step, ctx: Context) -> bool:
    """Write the step's config, with {run:...} values replaced; False if a run is missing."""
    if step.config is None:
        return True
    path, data = step.config
    values = list(data.values())
    resolved = _resolve([v for v in values if isinstance(v, str)], ctx)
    if resolved is None:
        return False
    it = iter(resolved)
    data = {k: next(it) if isinstance(v, str) else v for k, v in data.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _yaml(Path(path), data)
    return True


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
        "method",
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
    if argv is None or not _write_config(step, ctx):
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
        if run_id and step.run_label:
            ctx.run_ids[step.run_label] = run_id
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


SUITES = {"methods": method_steps, "variants": variant_steps, "multitask": multitask_steps}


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
    parser.add_argument(
        "--suite",
        choices=("full", "methods", "variants", "multitask"),
        default="full",
        help="'full': the NVIDIA check; 'methods': KTO and GRPO training on the 0.5B model; "
        "'variants': DoRA and rsLoRA next to plain LoRA, and with QLoRA 4-bit; "
        "'multitask': task instructions and task balancing.",
    )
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
        planned = (
            SUITES[args.suite](ctx)
            if args.suite in SUITES
            else steps(ctx, {k: f"<{k}.yaml>" for k in names})
        )
        for step in planned:
            print(f"  {step.budget_min:>4.0f} min  {step.name}: {' '.join(step.argv)}")
            if step.config is not None:
                print(f"            config: {json.dumps(step.config[1])}")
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
    ctx.log(f"source: {source.name}; suite {args.suite}; budget {args.budget_min:.0f} min")
    planned = SUITES[args.suite](ctx) if args.suite in SUITES else steps(ctx, _configs(ctx))
    for step in planned:
        run_step(step, ctx)
    ctx.log(f"== done; summary in {ctx.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
