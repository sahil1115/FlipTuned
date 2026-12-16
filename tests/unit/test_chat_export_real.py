"""Chat and export with the tiny test model on CPU (marker ``tiny``): a quick training run, then
chat with its adapter (no data file opened) and a real merge with the before/after check."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fliptuned.config.app_home import AppPaths
from fliptuned.services import chat, export
from fliptuned.services import jobs as jobs_service
from fliptuned.services import training as training_service
from fliptuned.services.datasets import BuildDatasetRequest, build_dataset
from tests.helpers.pipeline import SAMPLE_DATASET, ingest_samples


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    tmp = tmp_path_factory.mktemp("tiny-run")
    home = tmp / "home"
    ingest_samples(home)
    build_dataset(
        BuildDatasetRequest(config_path=str(SAMPLE_DATASET), home=str(home), allow_download=True)
    )
    config = tmp / "train.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "kind": "train",
                "name": "chat-export",
                "model": {"catalog_id": "tiny-qwen2"},
                "backend": "hf_peft",
                "device": "cpu",
                "preset": "quick",
                "training": {"max_epochs": 1, "gradient_checkpointing": False},
            }
        ),
        encoding="utf-8",
    )
    start = training_service.start_training(
        training_service.TrainRequest(config_path=str(config), home=str(home), allow_download=True),
        detach=False,
    )
    assert jobs_service.run_inline(str(home), start.job.id).status == "succeeded"
    return home, start.run_id


@pytest.mark.tiny
def test_tiny_chat_with_trained_adapter(trained, file_access) -> None:
    home, run_id = trained
    paths = AppPaths(home)
    with file_access.recording():
        session = chat.start_chat(
            chat.ChatRequest(home=str(home), run_id=run_id, max_new_tokens=16), detach=False
        )
        session.wait_ready(timeout=300)
        reply = "".join(session.reply([{"role": "user", "content": "How do I read a file?"}]))
        session.close()
    assert reply  # the tiny random model writes something
    assert jobs_service.get_job(str(home), session.job_id).status == "succeeded"
    for folder in (paths.datasets, paths.sources, paths.uploads):
        assert [p for e, p in file_access.under(folder) if Path(p) != folder] == [], folder.name
    run_dir = paths.runs / run_id
    touched = {Path(p).relative_to(run_dir).parts[0] for _, p in file_access.under(run_dir)}
    assert touched <= {"run_plan.json", "metadata.json", "adapter"}, touched
    assert "adapter" in touched  # the trained adapter was really loaded


@pytest.mark.tiny
def test_tiny_merge_export(trained) -> None:
    home, run_id = trained
    start = export.export_run(
        export.ExportRequest(home=str(home), run_id=run_id, merge=True), detach=False
    )
    assert jobs_service.run_inline(str(home), start.job.id).status == "succeeded"
    result = jobs_service.job_result(str(home), start.job.id, export.ExportResult)
    merged = Path(result.merged_path)
    assert any(merged.glob("*.safetensors")) and (merged / "tokenizer_config.json").exists()
    assert result.merged_precision == "fp32" and result.check is not None
    assert result.check.prompts == 5
    # fp32 on CPU: merging is exact up to rounding, so the teacher-forced drift is tiny.
    check = result.check
    assert check.scored_tokens > 0 and check.top_token_agreement is not None
    assert check.max_logprob_change is not None and check.max_logprob_change < 1e-3
    print(f"\nmerge check: {result.check.identical} of 5 identical; notes: {result.notes}")


@pytest.mark.tiny
def test_tiny_gguf_export_reads_back_like_the_merged_model(trained) -> None:
    """The GGUF file, read back by Transformers' own GGUF loader (independent of FlipTuned's
    writer), gives the merged model's logits and the same tokens; the Modelfile carries the
    run's exact system prompt and a ChatML template."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    home, run_id = trained
    start = export.export_run(
        export.ExportRequest(home=str(home), run_id=run_id, gguf="f16"), detach=False
    )
    assert jobs_service.run_inline(str(home), start.job.id).status == "succeeded"
    result = jobs_service.job_result(str(home), start.job.id, export.ExportResult)
    assert result.gguf is not None and result.gguf.has_template and result.gguf.has_system
    gguf_file = Path(result.gguf.file)
    merged = Path(result.merged_path)

    reference = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32)
    back = AutoModelForCausalLM.from_pretrained(
        gguf_file.parent, gguf_file=gguf_file.name, dtype=torch.float32
    )
    text = "def read(path):\n    return open(path).read()  # héllo 世界 🚀"
    tokenizer = AutoTokenizer.from_pretrained(merged)
    back_tokenizer = AutoTokenizer.from_pretrained(gguf_file.parent, gguf_file=gguf_file.name)
    assert back_tokenizer.encode(text) == tokenizer.encode(text)
    ids = torch.tensor([tokenizer.encode(text)])
    with torch.no_grad():
        a, b = reference(ids).logits, back(ids).logits
    assert float((a - b).abs().max()) < 1e-2
    assert torch.equal(a.argmax(-1), b.argmax(-1))

    plan = yaml.safe_load((AppPaths(home).runs / run_id / "run_plan.json").read_text("utf-8"))
    modelfile = (gguf_file.parent / "Modelfile").read_text(encoding="utf-8")
    assert f'SYSTEM """{plan["system_prompt"]}"""' in modelfile
    assert "{{- range .Messages }}<|im_start|>{{ .Role }}" in modelfile
