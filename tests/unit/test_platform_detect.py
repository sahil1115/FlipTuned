from __future__ import annotations

import re
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

from fliptuned.platform import detect


def test_bf16_counts_only_native_support(monkeypatch) -> None:
    """A T4 (compute capability 7.5) can emulate bf16; FlipTuned must use fp16 there."""
    calls: list[dict] = []

    def is_bf16_supported(**kwargs):
        calls.append(kwargs)
        return kwargs.get("including_emulation", True)  # like a T4: True only with emulation

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda index: "Tesla T4",
        is_bf16_supported=is_bf16_supported,
    )
    fake_torch = ModuleType("torch")
    fake_torch.__spec__ = ModuleSpec("torch", None)
    fake_torch.version = SimpleNamespace(cuda="12.8")
    fake_torch.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(detect, "package_versions", lambda names: {"torch": "2.14.1+cu128"})

    info = detect.probe_torch()

    assert info.error is None and info.cuda_available and info.device_name == "Tesla T4"
    assert info.bf16_supported is False
    assert calls == [{"including_emulation": False}]


def test_training_uses_one_gpu_on_multi_gpu_machines() -> None:
    from fliptuned.training.backends.hf_peft_backend import use_one_gpu

    class Args:  # like TrainingArguments: device setup (cached) sets _n_gpu
        def __init__(self, gpus: int) -> None:
            self.gpus, self.setups = gpus, 0

        @property
        def device(self) -> str:
            if not hasattr(self, "_n_gpu"):
                self.setups += 1
                self._n_gpu = self.gpus
            return "cuda:0"

        @property
        def n_gpu(self) -> int:
            _ = self.device
            return self._n_gpu

    two = Args(2)
    use_one_gpu(two)
    assert two.n_gpu == 1 and two.setups == 1  # no DataParallel; setup isn't redone
    one, none = Args(1), Args(0)
    use_one_gpu(one)
    use_one_gpu(none)
    assert (one.n_gpu, none.n_gpu) == (1, 0)


def test_trainable_weights_are_kept_in_fp32() -> None:
    import torch

    from fliptuned.training.backends.hf_peft_backend import trainable_in_fp32

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)).to(torch.bfloat16)
    for param in model[0].parameters():  # the frozen base
        param.requires_grad_(False)
    model[1].half()  # an adapter in fp16
    assert trainable_in_fp32(model) == 2
    assert {p.dtype for p in model[0].parameters()} == {torch.bfloat16}
    assert {p.dtype for p in model[1].parameters()} == {torch.float32}
    assert trainable_in_fp32(model) == 0  # nothing left to cast


def test_no_code_counts_emulated_bf16() -> None:
    """Every bf16 check asks for native support (the Kaggle T4 run found three that didn't)."""
    src = Path(__file__).resolve().parents[2] / "src" / "fliptuned"
    offenders = [
        f"{path.relative_to(src)}: {call.group(0)}"
        for path in src.rglob("*.py")
        for call in re.finditer(r"is_bf16_supported\(([^)]*)\)", path.read_text(encoding="utf-8"))
        if "including_emulation=False" not in call.group(1)
    ]
    assert offenders == []
