"""Training without a real model: presets, step math, best checkpoint, early stop, generated
configs, preflight, config registry, runs and resume rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from fliptuned.cli import app
from fliptuned.config.models import Backend, TrainConfig
from fliptuned.diagnostics.backend_select import BackendSelection
from fliptuned.errors import ConfigError, FlipTunedError, NotAvailableError
from fliptuned.models.catalog import get_entry
from fliptuned.services import configs as configs_service
from fliptuned.services import preflight as preflight_service
from fliptuned.services import training as training_service
from fliptuned.services.datasets import BuildDatasetRequest, build_dataset
from fliptuned.training import backends as registry
from fliptuned.training.backends.base import ADAPTER_MARKER, TrainSpec
from fliptuned.training.backends.hf_peft_backend import (
    latest_checkpoint,
    lora_config_kwargs,
    loraplus,
    sft_config_kwargs,
)
from fliptuned.training.backends.mlx_backend import mlx_lora_config
from fliptuned.training.plan import BestTracker, plan_steps, resolve_training, select_best
from tests.helpers.pipeline import REPO, SAMPLE_DATASET, ingest_samples, use_fake_tokenizer
from tests.unit import profiles

SAMPLE_TRAIN = REPO / "configs" / "train.sample.yaml"
runner = CliRunner()
CPU = BackendSelection(backend=Backend.HF_PEFT, device="cpu", precision="fp32", reason="t")
MLX = BackendSelection(backend=Backend.MLX, device="apple_gpu", precision="model", reason="t")


def _config(**overrides) -> TrainConfig:
    data = yaml.safe_load(SAMPLE_TRAIN.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        if isinstance(value, dict):
            data[key] = {**data.get(key, {}), **value}
        else:
            data[key] = value
    return TrainConfig.model_validate(data)


def _minimal(**overrides) -> TrainConfig:
    """A config that sets only what it must, so presets show through."""
    return TrainConfig.model_validate(
        {"name": "m", "model": {"catalog_id": "tiny-qwen2"}, **overrides}
    )


# --------------------------------------------------------------------------- presets & plan


def test_presets_fill_only_what_the_user_left_out() -> None:
    quick = resolve_training(_minimal(preset="quick"), Backend.HF_PEFT)
    assert (quick.max_epochs, quick.patience, quick.eval_every_steps) == (1, 2, 10)
    standard = resolve_training(_minimal(), Backend.HF_PEFT)
    assert standard.max_epochs == 3 and standard.learning_rate == 1.0e-4
    mlx = resolve_training(_minimal(preset="thorough"), Backend.MLX)
    assert mlx.mlx.num_layers == 16 and mlx.max_epochs == 5
    mine = resolve_training(
        _minimal(preset="thorough", training={"max_epochs": 2, "mlx": {"num_layers": 2}}),
        Backend.MLX,
    )
    assert mine.max_epochs == 2 and mine.mlx.num_layers == 2 and mine.patience == 5


def test_step_plans_per_backend() -> None:
    training = _config(training={"batch_size": 2, "grad_accumulation_steps": 4}).training
    hf = plan_steps(Backend.HF_PEFT, 117, training)
    assert (hf.updates_per_epoch, hf.total_updates, hf.iterations) == (15, 45, None)
    mlx = plan_steps(Backend.MLX, 117, training)
    # C7: iters = floor(3 × floor(117 / 2)) = 174; C6: eval every 50 updates × 4 = 200 iterations
    assert (mlx.iterations, mlx.total_updates, mlx.steps_per_eval) == (174, 43, 200)
    fractional = _config(training={"max_epochs": 1.5}).training
    assert plan_steps(Backend.MLX, 10, fractional).iterations == 15
    with pytest.raises(ConfigError, match="fewer than batch_size"):
        plan_steps(Backend.HF_PEFT, 1, _config(training={"batch_size": 2}).training)


def test_best_checkpoint_and_early_stop_from_a_fake_loss_log() -> None:
    log = [(50, 2.0), (100, 1.5), (150, 1.6), (200, 1.4), (250, 1.45), (300, 1.41), (350, 1.5)]
    assert select_best(log) == (200, 1.4)
    assert select_best([(10, 1.0), (20, 1.0)]) == (10, 1.0)
    assert select_best([]) is None

    tracker = BestTracker(patience=3)
    decisions = [tracker.update(step, loss) for step, loss in log]
    assert [best for best, _ in decisions] == [True, True, False, True, False, False, False]
    assert [stop for _, stop in decisions] == [False] * 6 + [True]
    assert (tracker.best_step, tracker.best_loss) == (200, 1.4)
    strict = BestTracker(patience=1, min_delta=0.2)
    assert strict.update(1, 2.0) == (True, False) and strict.update(2, 1.9) == (False, True)


# --------------------------------------------------------------------------- generated configs


def test_hf_training_args(tmp_path: Path) -> None:
    training = resolve_training(_config(), Backend.HF_PEFT)
    args = sft_config_kwargs(training, CPU, tmp_path)
    assert args["report_to"] == "none" and args["completion_only_loss"] is True
    assert args["eval_steps"] == args["save_steps"] == training.eval_every_steps
    assert args["load_best_model_at_end"] and args["metric_for_best_model"] == "eval_loss"
    assert args["greater_is_better"] is False and args["use_cpu"] is True
    assert args["bf16"] is False and args["fp16"] is False  # C10: explicit, never TRL's default
    assert args["max_length"] == training.max_seq_length
    assert args["warmup_steps"] == 0.05
    assert args["save_total_limit"] == 3
    cuda_q = BackendSelection(
        backend=Backend.HF_PEFT, device="cuda", precision="qlora_4bit", reason="t"
    )
    q = sft_config_kwargs(training, cuda_q, tmp_path, bf16_supported=True)
    assert q["bf16"] and not q["fp16"] and not q["use_cpu"]
    lora = lora_config_kwargs(_config(), training)
    assert lora["lora_alpha"] == 16 and lora["r"] == 8 and lora["target_modules"] == "all-linear"


def test_mlx_config_has_no_report_to_and_uses_alpha_over_rank(tmp_path: Path) -> None:
    config = _config(training={"grad_accumulation_steps": 4, "eval_every_steps": 5})
    training = resolve_training(config, Backend.MLX)
    spec = TrainSpec(
        config=config,
        training=training,
        entry=get_entry("qwen2.5-coder-0.5b"),
        selection=MLX,
        model_dir=tmp_path / "model",
        dataset_dir=tmp_path / "data",
        run_dir=tmp_path / "run",
        system_prompt="s",
    )
    plan = plan_steps(Backend.MLX, 117, training)
    cfg = mlx_lora_config(spec, plan, iters=plan.iterations, resume_file=None)
    assert "report_to" not in cfg and "project_name" not in cfg
    assert not [k for k in cfg if k.startswith("report")]
    assert cfg["lora_parameters"] == {"rank": 8, "dropout": 0.05, "scale": 2.0}
    assert cfg["steps_per_eval"] == cfg["save_every"] == 20
    assert cfg["mask_prompt"] is True and cfg["val_batches"] == -1
    assert cfg["iters"] == plan.iterations == 3 * 117
    assert cfg["fine_tune_type"] == "lora"


def test_dora_on_both_backends(tmp_path: Path) -> None:
    from peft import LoraConfig

    training = resolve_training(_config(), Backend.HF_PEFT)
    assert lora_config_kwargs(_config(), training)["use_dora"] is False
    dora_config = _config(lora={"variant": "dora"})
    dora = lora_config_kwargs(dora_config, training)
    assert dora["use_dora"] is True
    LoraConfig(**dora)  # the installed PEFT accepts every key
    mlx_training = resolve_training(dora_config, Backend.MLX)
    spec = TrainSpec(
        config=dora_config,
        training=mlx_training,
        entry=get_entry("qwen2.5-coder-0.5b"),
        selection=MLX,
        model_dir=tmp_path / "m",
        dataset_dir=tmp_path / "d",
        run_dir=tmp_path / "r",
        system_prompt="s",
    )
    plan = plan_steps(Backend.MLX, 117, mlx_training)
    cfg = mlx_lora_config(spec, plan, iters=plan.iterations, resume_file=None)
    assert cfg["fine_tune_type"] == "dora"


def test_rslora_is_peft_only(built_home: Path) -> None:
    from peft import LoraConfig
    from pydantic import ValidationError

    training = resolve_training(_config(), Backend.HF_PEFT)
    rs = lora_config_kwargs(_config(lora={"use_rslora": True}), training)
    assert (
        rs["use_rslora"] is True and lora_config_kwargs(_config(), training)["use_rslora"] is False
    )
    LoraConfig(**rs)
    with pytest.raises(ValidationError, match="use_rslora"):
        TrainConfig.model_validate(
            {
                "name": "m",
                "model": {"catalog_id": "tiny-qwen2"},
                "backend": "mlx",
                "lora": {"use_rslora": True},
            }
        )
    config = _config(model={"catalog_id": "qwen2.5-coder-0.5b"}, lora={"use_rslora": True})
    result = _preflight(built_home, config, probe=profiles.mac_m1)
    assert result.selection is not None and result.selection.backend is Backend.MLX
    assert _status(result)["lora"] == "fail"


def test_neftune_and_loraplus(built_home: Path, tmp_path: Path) -> None:
    import torch
    from peft import LoraConfig
    from pydantic import ValidationError

    options = {"hf_peft": {"neftune_noise_alpha": 5.0, "loraplus_lr_ratio": 16.0}}
    config = _config(training=options)
    training = resolve_training(config, Backend.HF_PEFT)
    args = sft_config_kwargs(training, CPU, tmp_path)
    assert args["neftune_noise_alpha"] == 5.0
    plain = sft_config_kwargs(resolve_training(_config(), Backend.HF_PEFT), CPU, tmp_path)
    assert "neftune_noise_alpha" not in plain

    class Small(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x)

    peft_config = LoraConfig(r=2, lora_alpha=4, target_modules=["proj"])
    model, left, (optimizer, scheduler) = loraplus(Small(), peft_config, training, cuda=False)
    assert left is None and scheduler is None
    lr = training.learning_rate
    groups = {
        name.split(".")[-3]: group["lr"]
        for group in optimizer.param_groups
        for name, param in model.named_parameters()
        if any(param is q for q in group["params"])
    }
    assert groups == {"lora_A": lr, "lora_B": lr * 16}
    assert all(g["weight_decay"] == 0.0 for g in optimizer.param_groups)

    for bad, match in (
        ({"backend": "mlx", "training": options}, "not available on MLX"),
        (
            {"method": "grpo", "training": {"hf_peft": {"neftune_noise_alpha": 5.0}}},
            "supervised training",
        ),
        ({"training": {"hf_peft": {"loraplus_lr_ratio": 1.0}}}, "greater than 1"),
    ):
        with pytest.raises(ValidationError, match=match):
            TrainConfig.model_validate({"name": "m", "model": {"catalog_id": "tiny-qwen2"}, **bad})
    on_mac = _config(model={"catalog_id": "qwen2.5-coder-0.5b"}, training=options)
    result = _preflight(built_home, on_mac, probe=profiles.mac_m1)
    assert result.selection is not None and result.selection.backend is Backend.MLX
    assert _status(result)["hf_peft_options"] == "fail"
    assert "hf_peft_options" not in _status(_preflight(built_home, config))


# --------------------------------------------------------------------------- preflight


@pytest.fixture
def built_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    use_fake_tokenizer(monkeypatch)
    home = tmp_path / "home"
    ingest_samples(home)
    build_dataset(BuildDatasetRequest(config_path=str(SAMPLE_DATASET), home=str(home)))
    monkeypatch.setattr(preflight_service, "load_tokenizer", lambda entry, **kw: _Tok())
    monkeypatch.setattr(preflight_service, "is_cached", lambda source: True)
    return home


class _Tok:
    chat_template = "x"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict, **kw):
        roles = {"system": 1, "user": 2, "assistant": 3}
        ids = [x for m in messages for x in (roles[m["role"]], len(m["content"]))]
        return ids + ([3] if add_generation_prompt else [])


def _preflight(home: Path, config: TrainConfig, probe=profiles.linux_cpu, **kw):
    return preflight_service.run_preflight(config, home=str(home), probe_fn=probe, **kw)


def _status(result) -> dict[str, str]:
    return {c.name: c.status.value for c in result.checks}


def test_preflight_passes_with_warnings_on_cpu(built_home: Path) -> None:
    result = _preflight(built_home, _config())
    status = _status(result)
    assert result.ok and result.context is not None
    assert status["backend"] == status["memory"] == status["template"] == status["steps"] == "pass"
    assert status["model"] == "warn" and status["cpu_time"] == "warn"
    assert result.plan["total_updates"] == 84  # 109 examples: ceil(109 / 4) = 28 per epoch × 3
    assert all(c.fix is None for c in result.checks if c.status.value == "pass")


def test_preflight_fails_an_oversized_config_with_guidance(built_home: Path) -> None:
    small = profiles.linux_cpu().model_copy(
        update={"machine": profiles.linux_cpu().machine.model_copy(update={"ram_gb": 6.0})}
    )
    result = _preflight(
        built_home, _config(model={"catalog_id": "qwen3-1.7b"}), probe=lambda: small
    )
    failed = {c.name: c for c in result.checks if c.status.value == "fail"}
    assert not result.ok and result.context is None
    assert "won't fit" in failed["memory"].message and "estimate" in failed["memory"].message
    assert "smaller model" in failed["memory"].fix
    assert "CPU training limit" in failed["cpu_model_size"].message
    assert failed["cpu_model_size"].fix


def test_preflight_cpu_size_limit_follows_config(built_home: Path) -> None:
    config = _config(
        model={"catalog_id": "qwen3-1.7b"}, training={"hf_peft": {"cpu_max_params_b": 3.0}}
    )
    assert "cpu_model_size" not in _status(_preflight(built_home, config))


def test_preflight_other_failures(built_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status = _status(_preflight(built_home, _config(system_prompt="Something else.")))
    assert status["system_prompt"] == "fail"
    status = _status(_preflight(built_home, _config(backend="mlx")))
    assert status["backend"] == "fail"
    monkeypatch.setattr(preflight_service, "is_cached", lambda source: False)
    assert _status(_preflight(built_home, _config()))["model_files"] == "fail"
    assert _status(_preflight(built_home, _config(), allow_download=True))["model_files"] == "warn"
    late = _config(training={"eval_every_steps": 500})
    assert _status(_preflight(built_home, late))["validation"] == "warn"


def test_preflight_checks_max_seq_length_against_the_dataset(built_home: Path) -> None:
    assert _status(_preflight(built_home, _config()))["max_seq_length"] == "pass"
    short = _preflight(built_home, _config(training={"max_seq_length": 64}))
    failed = {c.name: c for c in short.checks if c.status.value == "fail"}
    assert not short.ok and "80 tokens" in failed["max_seq_length"].message
    assert "1024" in failed["max_seq_length"].fix


def test_kto_config_and_rows(tmp_path: Path) -> None:
    from trl import KTOConfig

    from fliptuned.config.models import KtoOptions
    from fliptuned.training.backends.hf_peft_backend import kto_config_kwargs, kto_rows

    training = resolve_training(_config(), Backend.HF_PEFT)
    kwargs = kto_config_kwargs(
        training, CPU, tmp_path, kto=KtoOptions(), n_desirable=100, n_undesirable=10
    )
    built = KTOConfig(**kwargs)  # the installed TRL accepts every key
    assert built.desirable_weight == 0.1 and built.undesirable_weight == 1.0
    assert built.train_sampling_strategy == "sequential" and built.report_to == []
    assert "completion_only_loss" not in kwargs

    data = tmp_path / "data"
    data.mkdir()
    msg = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    line = lambda a: json.dumps({"messages": [*msg, {"role": "assistant", "content": a}]})  # noqa: E731
    (data / "train.jsonl").write_text("\n".join(line(f"a{i}") for i in range(3)) + "\n", "utf-8")
    spec = TrainSpec(
        config=_config(method="kto"),
        training=training,
        entry=get_entry("tiny-qwen2"),
        selection=CPU,
        model_dir=tmp_path / "m",
        dataset_dir=data,
        run_dir=tmp_path / "r",
        system_prompt="s",
    )
    with pytest.raises(ConfigError, match="no undesirable"):
        kto_rows(spec, {}, [0, 1, 2])
    (data / "kto_undesirable.jsonl").write_text(line("bad") + "\n", "utf-8")
    rows, good, bad = kto_rows(spec, {}, [0, 1, 2])
    assert (len(rows), good, bad) == (4, 3, 1)
    assert sorted(r["label"] for r in rows) == [False, True, True, True]
    assert kto_rows(spec, {}, [0, 1, 2])[0] == rows  # same seed, same order


def test_grpo_config_and_rows(tmp_path: Path) -> None:
    from trl import GRPOConfig

    from fliptuned.config.models import GrpoOptions
    from fliptuned.training.backends.hf_peft_backend import grpo_config_kwargs, grpo_rows

    training = resolve_training(_config(training={"batch_size": 3}), Backend.HF_PEFT)
    kwargs = grpo_config_kwargs(training, CPU, tmp_path, grpo=GrpoOptions(), template_kwargs={})
    built = GRPOConfig(**kwargs)  # also proves the generation batch holds whole groups
    assert built.generation_batch_size == 12 and built.num_generations == 4
    assert built.log_completions is False and built.max_steps == 100
    assert kwargs["eval_strategy"] == "no" and kwargs["reward_weights"] == [
        1.0,
        1.0,
        0.5,
        0.5,
        1.0,
        0.5,
    ]

    data = tmp_path / "data"
    data.mkdir()
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "the answer"},
    ]
    (data / "train.jsonl").write_text(json.dumps({"messages": messages}) + "\n", "utf-8")
    spec = TrainSpec(
        config=_config(method="grpo"),
        training=training,
        entry=get_entry("tiny-qwen2"),
        selection=CPU,
        model_dir=tmp_path / "m",
        dataset_dir=data,
        run_dir=tmp_path / "r",
        system_prompt="s",
    )
    assert grpo_rows(spec, [0, 0]) == [{"prompt": messages[:2], "reference": "the answer"}] * 2


def test_preflight_checks_for_grpo(built_home: Path) -> None:
    from pydantic import ValidationError

    result = _preflight(built_home, _config(method="grpo"))
    status = _status(result)
    assert status["grpo_cpu"] == "warn" and status["steps"] == "pass"
    assert "cpu_time" not in status and result.plan["total_updates"] == 100
    with pytest.raises(ValidationError, match="hf_peft"):
        TrainConfig.model_validate(
            {"name": "m", "model": {"catalog_id": "tiny-qwen2"}, "backend": "mlx", "method": "grpo"}
        )


def test_preflight_checks_for_kto(built_home: Path, tmp_path: Path) -> None:
    from pydantic import ValidationError

    plain = _preflight(built_home, _config(method="kto"))
    status = _status(plain)
    assert status["batch_size"] == "fail" and status["kto_data"] == "fail"
    assert status["init_from_run"] == "warn" and status["learning_rate"] == "warn"
    kto_dataset = tmp_path / "kto.yaml"
    data = yaml.safe_load(SAMPLE_DATASET.read_text(encoding="utf-8"))
    data.update(name="kto", preference={"kto_undesirable_from_rejected": True})
    kto_dataset.write_text(yaml.safe_dump(data), encoding="utf-8")
    build_dataset(BuildDatasetRequest(config_path=str(kto_dataset), home=str(built_home)))
    ready = _preflight(
        built_home,
        _config(method="kto", training={"batch_size": 2, "learning_rate": 2e-5}),
    )
    status = _status(ready)
    assert "batch_size" not in status and status["kto_data"] in ("pass", "warn")
    with pytest.raises(ValidationError, match="hf_peft"):
        TrainConfig.model_validate(
            {"name": "m", "model": {"catalog_id": "tiny-qwen2"}, "backend": "mlx", "method": "kto"}
        )


def test_preflight_checks_init_from_run(built_home: Path) -> None:
    from pydantic import ValidationError

    from tests.helpers.runs import make_run

    missing = _preflight(built_home, _config(init_from_run="run_missing"))
    assert _status(missing)["init_from_run"] == "fail"
    run_id = make_run(built_home)
    good = _preflight(built_home, _config(init_from_run=run_id))
    assert _status(good)["init_from_run"] == "pass"
    assert good.context is not None and good.context.init_adapter.endswith("adapter")
    other = _config(model={"catalog_id": "qwen2.5-coder-0.5b"}, init_from_run=run_id)
    assert _status(_preflight(built_home, other))["init_from_run"] == "fail"
    with pytest.raises(ValidationError, match="init_from_run"):
        TrainConfig.model_validate(
            {
                "name": "m",
                "model": {"catalog_id": "tiny-qwen2"},
                "backend": "mlx",
                "init_from_run": run_id,
            }
        )


def test_preflight_reports_task_balancing(built_home: Path) -> None:
    natural = _preflight(built_home, _config())
    assert "multitask" not in _status(natural)
    result = _preflight(built_home, _config(multitask={"balance": "temperature"}))
    balance = next(c for c in result.checks if c.name == "multitask")
    assert balance.status.value == "pass" and "after balancing" in balance.message
    assert result.plan["train_examples"] > natural.plan["train_examples"]


def test_preflight_without_a_dataset(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ingest_samples(home, synthetic=False)
    result = _preflight(home, _config())
    assert not result.ok and _status(result)["dataset"] == "fail"


def test_dry_run_cli_and_refused_start(built_home: Path) -> None:
    cpu = built_home.parent / "cpu.yaml"  # the CPU path on every machine, GPU or not
    cpu.write_text(
        SAMPLE_TRAIN.read_text(encoding="utf-8").replace("device: auto", "device: cpu"),
        encoding="utf-8",
    )
    sample = str(cpu)
    dry = runner.invoke(app, ["train", "--config", sample, "--dry-run", "--home", str(built_home)])
    assert dry.exit_code == 0 and "ready to train" in dry.output and "[warn] cpu_time" in dry.output
    bad = built_home.parent / "bad.yaml"
    bad.write_text(
        SAMPLE_TRAIN.read_text(encoding="utf-8").replace("backend: auto", "backend: mlx"),
        encoding="utf-8",
    )
    refused = runner.invoke(app, ["train", "--config", str(bad), "--home", str(built_home)])
    assert (
        refused.exit_code == 5
        and "Preflight failed" in refused.output
        and "backend" in refused.output
    )
    assert not list((built_home / "runs").iterdir())


# --------------------------------------------------------------------------- config registry


def test_config_versions_and_duplicate(tmp_path: Path) -> None:
    home = str(tmp_path / "home")
    first = configs_service.save_config(home, _config())
    again = configs_service.save_config(home, _config())
    changed = configs_service.save_config(home, _config(training={"max_epochs": 2}))
    assert (first.version, again.version, changed.version) == (1, 1, 2)
    assert first.created and not again.created and changed.created
    copy = configs_service.duplicate_config(
        configs_service.DuplicateConfigRequest(home=home, name="fixtures-tiny", new_name="copy")
    )
    assert copy.version == 1
    listed = configs_service.list_configs(configs_service.ListConfigsRequest(home=home))
    assert [(c.name, c.version, c.versions) for c in listed] == [
        ("copy", 1, 1),
        ("fixtures-tiny", 2, 2),
    ]
    detail = configs_service.show_config(configs_service.ShowConfigRequest(home=home, name="copy"))
    assert detail.config["training"]["max_epochs"] == 2 and detail.parent_id == changed.id
    v1 = configs_service.show_config(
        configs_service.ShowConfigRequest(home=home, name="fixtures-tiny", version=1)
    )
    assert v1.config["training"]["max_epochs"] == 3
    with pytest.raises(FlipTunedError, match="already exists"):
        configs_service.duplicate_config(
            configs_service.DuplicateConfigRequest(home=home, name="copy", new_name="fixtures-tiny")
        )
    with pytest.raises(NotAvailableError):
        configs_service.show_config(configs_service.ShowConfigRequest(home=home, name="nope"))

    shown = runner.invoke(app, ["configs", "show", "copy", "--home", home])
    assert shown.exit_code == 0 and "name: copy" in shown.output
    assert "fixtures-tiny" in runner.invoke(app, ["configs", "list", "--home", home]).output
    dup = runner.invoke(app, ["configs", "duplicate", "copy", "copy2", "--home", home])
    assert dup.exit_code == 0 and "copy2 v1" in dup.output


def test_saved_configs_keep_the_preset_in_charge(tmp_path: Path) -> None:
    """Only fields the user set are stored, so a reloaded 'quick' config still trains as quick."""
    home = str(tmp_path / "home")
    configs_service.save_config(home, _minimal(preset="quick", training={"patience": 7}))
    stored = configs_service.show_config(
        configs_service.ShowConfigRequest(home=home, name="m")
    ).config
    assert stored == {
        "name": "m",
        "model": {"catalog_id": "tiny-qwen2"},
        "preset": "quick",
        "training": {"patience": 7},
    }
    effective = resolve_training(TrainConfig.model_validate(stored), Backend.HF_PEFT)
    assert (effective.max_epochs, effective.patience, effective.eval_every_steps) == (1, 7, 10)
    configs_service.duplicate_config(
        configs_service.DuplicateConfigRequest(home=home, name="m", new_name="m2")
    )
    copy = configs_service.show_config(configs_service.ShowConfigRequest(home=home, name="m2"))
    assert copy.config == {**stored, "name": "m2"}


@pytest.mark.parametrize(
    ("probe", "auto", "options"),
    [
        (profiles.mac_m1(), ("mlx", "apple_gpu"), {"apple_gpu": ["auto"], "cpu": ["auto", "fp32"]}),
        (
            profiles.windows_nvidia(),
            ("hf_peft", "cuda"),
            {"cuda": ["auto", "qlora_4bit", "bf16", "fp16"], "cpu": ["auto", "fp32"]},
        ),
        (
            profiles.windows_nvidia(bitsandbytes=False, bf16=False),
            ("hf_peft", "cuda"),
            {"cuda": ["auto", "fp16"], "cpu": ["auto", "fp32"]},
        ),
        (profiles.linux_cpu(), ("hf_peft", "cpu"), {"cpu": ["auto", "fp32"]}),
    ],
)
def test_training_choices_list_only_what_this_machine_has(probe, auto, options) -> None:
    choices = configs_service.training_choices(probe_fn=lambda: probe)
    assert choices.auto is not None
    assert (choices.auto.backend.value, choices.auto.device) == auto
    available = {o.device: o.precisions for o in choices.options if o.available}
    assert available == options
    assert all(o.precisions == [] and o.reason for o in choices.options if not o.available)


def test_training_choices_follow_the_model() -> None:
    """The tiny model has no MLX version, so 'auto' on a Mac picks CPU for it."""
    mac = profiles.mac_m1()
    choices = configs_service.training_choices("tiny-qwen2", probe_fn=lambda: mac)
    assert choices.auto is not None and choices.auto.device == "cpu"
    missing = configs_service.training_choices("nope", probe_fn=lambda: mac)
    assert missing.auto is None and missing.auto_error


# --------------------------------------------------------------------------- runs, adapters, resume


def test_adapter_from_another_backend_is_refused(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / ADAPTER_MARKER).write_text(json.dumps({"backend": "mlx"}), encoding="utf-8")
    with pytest.raises(NotAvailableError, match="trained with the mlx backend"):
        registry.load_model(get_entry("tiny-qwen2"), CPU, adapter_path=adapter)


def test_latest_checkpoint_picks_the_highest_step(tmp_path: Path) -> None:
    for step in (5, 40, 10):
        (tmp_path / "checkpoints" / f"checkpoint-{step}").mkdir(parents=True)
    (tmp_path / "checkpoints" / "checkpoint-x").mkdir()
    assert latest_checkpoint(tmp_path).name == "checkpoint-40"
    assert latest_checkpoint(tmp_path / "none") is None


def test_start_creates_run_and_resume_rules(
    built_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(preflight_service, "default_probe", profiles.linux_cpu)
    home = str(built_home)
    start = training_service.start_training(
        training_service.TrainRequest(config_path=str(SAMPLE_TRAIN), home=home), detach=False
    )
    run = training_service.get_run(home, start.run_id)
    assert run.status == "queued" and start.job.holds_model_lock and start.config_version == 1
    meta = json.loads((Path(run.run_dir) / "metadata.json").read_text(encoding="utf-8"))
    assert meta["lora"]["effective_scale"] == 2.0 and meta["seeds"]["training"] == 42
    assert meta["model"]["revision"] == get_entry("tiny-qwen2").sources["hf_peft"].revision
    assert meta["dataset"]["fingerprint"] and meta["attempts"] == []
    plan = json.loads((Path(run.run_dir) / "run_plan.json").read_text(encoding="utf-8"))
    assert plan["task_instructions"] == {}

    with pytest.raises(FlipTunedError, match="only interrupted, failed or cancelled"):
        training_service.resume_run(
            training_service.ResumeRequest(home=home, run_id=start.run_id), detach=False
        )
    # The runner ending the job (e.g. a forced cancel) carries over to the run.
    from fliptuned.services import jobs as jobs_service

    jobs_service.cancel_job(
        jobs_service.CancelJobRequest(home=home, job_id=start.job.id, timeout=0)
    )
    assert training_service.get_run(home, start.run_id).status == "cancelled"
    with pytest.raises(FlipTunedError, match="no checkpoint"):
        training_service.resume_run(
            training_service.ResumeRequest(home=home, run_id=start.run_id), detach=False
        )
    with pytest.raises(NotAvailableError):
        training_service.resume_run(
            training_service.ResumeRequest(home=home, run_id="run_x"), detach=False
        )


def test_then_evaluate_is_stored_as_the_jobs_follow_up(
    built_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fliptuned.config.app_home import AppPaths
    from fliptuned.registry import repositories
    from fliptuned.registry.db import connect

    monkeypatch.setattr(preflight_service, "default_probe", profiles.linux_cpu)
    home = str(built_home)

    def params(job_id: str) -> dict:
        with connect(AppPaths(built_home).db) as conn:
            return json.loads(repositories.get_job(conn, job_id)["params_json"])["params"]

    plain = training_service.start_training(
        training_service.TrainRequest(config_path=str(SAMPLE_TRAIN), home=home), detach=False
    )
    assert "then" not in params(plain.job.id)
    from fliptuned.services import jobs as jobs_service

    jobs_service.cancel_job(
        jobs_service.CancelJobRequest(home=home, job_id=plain.job.id, timeout=0)
    )
    chained = training_service.start_training(
        training_service.TrainRequest(
            config_path=str(SAMPLE_TRAIN), home=home, then_evaluate=True, allow_download=False
        ),
        detach=False,
    )
    assert params(chained.job.id)["then"] == {
        "type": "evaluate",
        "run_id": chained.run_id,
        "allow_download": False,
    }
