"""Validated configuration models.

Field descriptions are written for non-experts: the web UI shows them next to each field
(via JSON Schema), so they explain *what the setting does and when to change it*.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful technical assistant. Follow the team's answer conventions, "
    "do not invent organization-specific facts, and state uncertainty when you are not sure."
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


# --------------------------------------------------------------------------- enums


class Backend(StrEnum):
    AUTO = "auto"
    MLX = "mlx"
    HF_PEFT = "hf_peft"


class Device(StrEnum):
    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


class Precision(StrEnum):
    AUTO = "auto"
    QLORA_4BIT = "qlora_4bit"
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"


class SourceFormat(StrEnum):
    AUTO = "auto"
    CSV = "csv"
    XLSX = "xlsx"
    MARKDOWN = "md"
    TXT = "txt"
    JSONL = "jsonl"


class RecordStatus(StrEnum):
    APPROVED = "approved"
    PENDING_REVIEW = "pending_review"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


class PrivacyPolicy(StrEnum):
    WARN = "warn"
    EXCLUDE = "exclude"
    STOP = "stop"


# --------------------------------------------------------------------------- ingest


class ColumnMapping(StrictModel):
    question: str = Field(description="Name of the column that holds the question text.")
    answer: str = Field(description="Name of the column that holds the approved answer text.")
    id: str | None = Field(
        default=None,
        description="Optional column with your own record IDs. Leave empty to generate stable IDs.",
    )
    tags: str | None = Field(default=None, description="Optional column with comma-separated tags.")
    category: str | None = Field(
        default=None,
        description="Optional column with a category, used to report results per category.",
    )
    status: str | None = Field(
        default=None,
        description=(
            "Optional column with a review status (approved, pending_review, rejected). "
            "Without it, every row gets the source's default status."
        ),
    )
    group: str | None = Field(
        default=None,
        description=(
            "Optional column that groups related rows. Rows in one group always land in the "
            "same split, so near-copies can't leak from training into the test set."
        ),
    )
    thread: str | None = Field(
        default=None,
        description="Optional thread or ticket column, used for grouping when no group column exists.",
    )


class QADelimiters(StrictModel):
    question_prefix: str = Field(
        default="Q:", description="Text that starts a question line in Markdown/TXT files."
    )
    answer_prefix: str = Field(
        default="A:", description="Text that starts the answer in Markdown/TXT files."
    )


class SourceSpec(StrictModel):
    path: str = Field(
        description="File or folder to read, relative to this config file or absolute."
    )
    format: SourceFormat = Field(
        default=SourceFormat.AUTO,
        description="File format. 'auto' decides from the file extension.",
    )
    columns: ColumnMapping | None = Field(
        default=None,
        description=(
            "Column mapping for CSV/XLSX files (required for those). For JSONL files it maps "
            "keys instead of columns; leave it empty for chat files with 'messages' or "
            "'prompt'/'completion' on each line."
        ),
    )
    sheet: str | None = Field(
        default=None, description="XLSX only: the sheet to read. Empty means every sheet."
    )
    delimiters: QADelimiters = Field(
        default_factory=QADelimiters,
        description="Markdown/TXT only: how questions and answers are marked.",
    )
    default_status: RecordStatus = Field(
        default=RecordStatus.PENDING_REVIEW,
        description=(
            "Status given to records without a status column. 'pending_review' means you approve "
            "them before they can train; use 'approved' only for already-vetted data."
        ),
    )
    group_by_source_file: bool = Field(
        default=False,
        description=(
            "Treat the whole file as one group. Only turn this on if every record in the file is "
            "about the same topic; otherwise it can make the split impossible."
        ),
    )
    encoding: str = Field(
        default="utf-8",
        description=(
            "Text encoding of CSV/JSONL/Markdown/TXT files. Keep 'utf-8' unless the scan reports an "
            "encoding problem (older Windows exports are often 'cp1252')."
        ),
    )


class QualityThresholds(StrictModel):
    min_question_chars: int = Field(
        default=8,
        ge=0,
        description="Questions shorter than this are flagged as suspiciously short.",
    )
    min_answer_chars: int = Field(
        default=3, ge=0, description="Answers shorter than this are flagged as suspiciously short."
    )
    max_question_chars: int = Field(
        default=4000,
        ge=1,
        description="Questions longer than this are flagged as suspiciously long.",
    )
    max_answer_chars: int = Field(
        default=20000,
        ge=1,
        description="Answers longer than this are flagged as suspiciously long.",
    )


class PrivacyConfig(StrictModel):
    policy: PrivacyPolicy = Field(
        default=PrivacyPolicy.EXCLUDE,
        description=(
            "What to do when a record looks like it contains a secret (API key, password, token). "
            "'warn' keeps it, 'exclude' leaves it out of training, 'stop' halts ingestion."
        ),
    )
    extra_patterns: list[str] = Field(
        default_factory=list,
        description="Additional regular expressions to treat as secrets, e.g. internal token formats.",
    )


class IngestConfig(StrictModel):
    kind: Literal["ingest"] = Field(
        default="ingest", description="Config type. Must be 'ingest' for this file."
    )
    name: str = Field(description="A short name for this data source.")
    sources: Annotated[list[SourceSpec], Field(min_length=1)] = Field(
        description="Files or folders to read."
    )
    privacy: PrivacyConfig = Field(
        default_factory=PrivacyConfig, description="Secret scanning before records are stored."
    )
    quality: QualityThresholds = Field(
        default_factory=QualityThresholds, description="Limits for the automatic quality flags."
    )
    debug_log_content: bool = Field(
        default=False,
        description="Write record text to debug logs. Off by default to keep content out of logs.",
    )

    @model_validator(mode="after")
    def _tabular_sources_need_columns(self) -> IngestConfig:
        for spec in self.sources:
            if spec.format in (SourceFormat.CSV, SourceFormat.XLSX) and spec.columns is None:
                raise ValueError(
                    f"source '{spec.path}' is {spec.format.value} but has no 'columns' mapping"
                )
        return self


# --------------------------------------------------------------------------- dataset


class SplitRatios(StrictModel):
    train: float = Field(default=0.8, gt=0, lt=1, description="Share of groups used for training.")
    valid: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description="Share used to pick the best checkpoint and stop early. Never trained on.",
    )
    test: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description="Share held back to judge the final model. Never used for training or tuning.",
    )

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitRatios:
        total = self.train + self.valid + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split ratios must add up to 1.0 (got {total:.3f})")
        return self


class DatasetThresholds(StrictModel):
    min_train_examples_warn: int = Field(
        default=200,
        ge=1,
        description="Below this many training examples, expect only style-level improvements.",
    )
    min_test_examples_conclusive: int = Field(
        default=50,
        ge=1,
        description="Below this many test examples, the evaluation verdict is 'inconclusive'.",
    )


class DatasetMultiTask(StrictModel):
    task_instructions: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Category → instruction placed before the question of every record in that "
            "category (a blank line separates them). Chat and evaluation use the same text. "
            "Empty = no instructions."
        ),
    )

    @model_validator(mode="after")
    def _clean(self) -> DatasetMultiTask:
        for category, text in self.task_instructions.items():
            if not category.strip() or not text.strip():
                raise ValueError("each task instruction needs a category and a text")
            if len(text) > 2000:
                raise ValueError(f"the instruction for '{category}' is longer than 2000 characters")
        return self


class DatasetPreference(StrictModel):
    kto_undesirable_from_rejected: bool = Field(
        default=False,
        description=(
            "Also write rejected Q&A records as 'undesirable' examples for KTO training. Records "
            "with privacy findings, records whose question is in the validation or test split, "
            "and records longer than max_seq_length are never used."
        ),
    )
    kto_undesirable_from_evaluations: list[
        Annotated[str, StringConstraints(pattern=r"^ev_\w+$")]
    ] = Field(
        default_factory=list,
        max_length=50,
        description=(
            "Evaluation IDs whose blind review is used: where the base model's answer was "
            "judged better, the fine-tuned model's answer becomes an 'undesirable' example for "
            "KTO. Those questions are moved to train, so they're never test material again; "
            "the test set gets smaller. Losing answers with privacy findings, for questions "
            "that changed, or for records no longer approved are never used."
        ),
    )


class DatasetConfig(StrictModel):
    kind: Literal["dataset"] = Field(
        default="dataset", description="Config type. Must be 'dataset' for this file."
    )
    name: str = Field(description="A short name for this dataset build.")
    source_ids: list[str] = Field(
        default_factory=list,
        description="Data sources to include. Empty means every ingested source.",
    )
    model_catalog_id: str = Field(
        description="Model whose tokenizer measures sequence length. Use the model you will train."
    )
    system_prompt: str = Field(
        default=DEFAULT_SYSTEM_PROMPT,
        min_length=1,
        description="Instruction placed before every question. Chat uses exactly the same text.",
    )
    split: SplitRatios = Field(default_factory=SplitRatios, description="How groups are split.")
    seed: int = Field(default=42, description="Random seed so the same input gives the same split.")
    max_seq_length: int = Field(
        default=1024,
        ge=64,
        le=32768,
        description="Longest example in tokens. Longer examples are set aside (quarantined).",
    )
    truncate_long_records: bool = Field(
        default=False,
        description="Cut long examples instead of setting them aside. Truncated answers can teach bad habits.",
    )
    near_duplicate_threshold: float | None = Field(
        default=0.65,
        gt=0,
        le=1,
        description=(
            "How alike two questions' wording must be (0–1, character overlap) to count as "
            "near-duplicates: reworded copies, or one template with a word changed. They stay in "
            "the dataset but share a group, so they land in the same split (unless your own "
            "group or thread columns say otherwise) and a copy can't make the test set look "
            "better; they're listed for review. Lower finds more but may join merely similar "
            "questions. Empty turns this off."
        ),
    )
    thresholds: DatasetThresholds = Field(
        default_factory=DatasetThresholds, description="Size warnings."
    )
    multitask: DatasetMultiTask = Field(
        default_factory=DatasetMultiTask,
        description="Several tasks in one dataset: one instruction per task (category).",
    )
    preference: DatasetPreference = Field(
        default_factory=DatasetPreference, description="Preference data for KTO."
    )


# --------------------------------------------------------------------------- train


class ModelRef(StrictModel):
    catalog_id: str = Field(description="Which model from the catalog to fine-tune.")


class MlxTrainingOptions(StrictModel):
    num_layers: int = Field(
        default=8,
        ge=-1,
        description="How many of the model's last layers get LoRA adapters (Apple Silicon). -1 means all.",
    )


class HfPeftTrainingOptions(StrictModel):
    target_modules: Literal["auto"] | list[str] = Field(
        default="auto",
        description="Which layers get LoRA adapters (NVIDIA/CPU). 'auto' picks them for the model architecture.",
    )
    cpu_max_params_b: float = Field(
        default=1.0,
        gt=0,
        description="Largest model, in billions of parameters, allowed to train on CPU. CPU training is very slow.",
    )
    neftune_noise_alpha: float | None = Field(
        default=None,
        gt=0,
        le=50,
        description=(
            "NEFTune: add random noise to the word embeddings while training (the paper used 5). "
            "Can make answers to small instruction datasets fuller and more natural; check with "
            "an evaluation. Empty turns it off. SFT and KTO only; not on MLX."
        ),
    )
    loraplus_lr_ratio: float | None = Field(
        default=None,
        gt=1,
        le=64,
        description=(
            "LoRA+: the adapter's B matrices learn this many times faster than its A matrices "
            "(the paper suggests 16). Often reaches the same loss in fewer steps; lower the "
            "learning rate if training gets unstable. Empty turns it off. Not on MLX."
        ),
    )


class TrainingOptions(StrictModel):
    max_epochs: float = Field(
        default=3,
        gt=0,
        le=100,
        description="Most passes over the training data. Training may stop earlier if validation stops improving.",
    )
    patience: int = Field(
        default=3,
        ge=1,
        description="Stop after this many validation checks in a row without improvement.",
    )
    batch_size: int = Field(
        default=1, ge=1, description="Examples processed together. Higher uses more memory."
    )
    grad_accumulation_steps: int = Field(
        default=4,
        ge=1,
        description="Batches combined before each update. Raises the effective batch size without extra memory.",
    )
    learning_rate: float = Field(
        default=1.0e-4,
        gt=0,
        lt=1,
        description="How big each update step is. Too high can make training unstable.",
    )
    max_seq_length: int = Field(
        default=1024,
        ge=64,
        le=32768,
        description="Longest example in tokens. Must match the dataset build.",
    )
    eval_every_steps: int = Field(
        default=50,
        ge=1,
        description="Check validation loss (and save a checkpoint) every this many weight updates.",
    )
    gradient_checkpointing: bool = Field(
        default=True, description="Save memory at the cost of roughly 20% slower training."
    )
    seed: int = Field(default=42, description="Random seed for reproducible training.")
    mlx: MlxTrainingOptions = Field(
        default_factory=MlxTrainingOptions, description="Settings used only on Apple Silicon (MLX)."
    )
    hf_peft: HfPeftTrainingOptions = Field(
        default_factory=HfPeftTrainingOptions,
        description="Settings used only on NVIDIA GPUs and CPU (Transformers + PEFT).",
    )


class LoraOptions(StrictModel):
    rank: int = Field(
        default=8,
        ge=1,
        le=256,
        description="Size of the adapter. Bigger can learn more but uses more memory.",
    )
    alpha: float = Field(
        default=16,
        gt=0,
        description=(
            "Strength of the adapter. The effective scale is alpha / rank (alpha / sqrt(rank) "
            "with use_rslora); MLX receives scale = alpha / rank."
        ),
    )
    dropout: float = Field(
        default=0.05,
        ge=0,
        lt=1,
        description="Randomly ignores part of the adapter while training to reduce overfitting.",
    )
    variant: Literal["lora", "dora"] = Field(
        default="lora",
        description=(
            "'lora' (default) or 'dora' (weight-decomposed LoRA: often better at low ranks, "
            "slower and uses somewhat more memory). Works on every backend."
        ),
    )
    use_rslora: bool = Field(
        default=False,
        description=(
            "Rank-stabilized LoRA: scale = alpha / sqrt(rank) instead of alpha / rank; steadier "
            "at high ranks. Transformers + PEFT only (not MLX)."
        ),
    )


class TrainMultiTask(StrictModel):
    balance: Literal["natural", "temperature"] = Field(
        default="natural",
        description=(
            "'natural' trains on every example once per epoch. 'temperature' repeats examples "
            "of smaller tasks (categories) so they aren't drowned out; no example is dropped, "
            "and validation and test never change."
        ),
    )
    temperature: float = Field(
        default=2.0,
        ge=1.0,
        le=10.0,
        description="With 'temperature': 1 keeps the natural mix; higher evens the tasks out more.",
    )


class GrpoRewardWeights(StrictModel):
    format: float = Field(
        default=1.0,
        ge=0,
        le=10,
        description="A code block when the approved answer has one; closed fences; not empty.",
    )
    syntax: float = Field(
        default=1.0, ge=0, le=10, description="Python and JSON blocks parse (they are never run)."
    )
    language: float = Field(
        default=0.5, ge=0, le=10, description="The code block uses the approved answer's language."
    )
    no_repetition: float = Field(default=0.5, ge=0, le=10, description="No looping, repeated text.")
    reference_f1: float = Field(
        default=1.0,
        ge=0,
        le=10,
        description="Word overlap with the approved answer (token F1).",
    )
    length: float = Field(
        default=0.5, ge=0, le=10, description="Not much longer than the approved answer."
    )


class GrpoOptions(StrictModel):
    num_generations: int = Field(
        default=4,
        ge=2,
        le=16,
        description="Answers generated per question; rewards are compared within each group. "
        "More is steadier but slower.",
    )
    max_completion_length: int = Field(
        default=256,
        ge=16,
        le=4096,
        description="Longest generated answer during training, in tokens.",
    )
    max_steps: int = Field(
        default=100,
        ge=1,
        le=100000,
        description="Optimizer updates to run. GRPO uses this instead of epochs.",
    )
    temperature: float = Field(
        default=1.0,
        gt=0,
        le=2,
        description="Sampling temperature while generating answers to score.",
    )
    beta: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="KL penalty towards the starting model. 0 (default) needs no reference model "
        "and less memory.",
    )
    rewards: GrpoRewardWeights = Field(
        default_factory=GrpoRewardWeights,
        description="Weights of the verifiable rewards (they never run generated code).",
    )


class KtoOptions(StrictModel):
    beta: float = Field(
        default=0.1,
        gt=0,
        le=1,
        description="How far training may move from the starting model. Lower moves further.",
    )


_BACKEND_DEVICES = {
    Backend.MLX: {Device.AUTO},
    Backend.HF_PEFT: {Device.AUTO, Device.CUDA, Device.CPU},
    Backend.AUTO: {Device.AUTO, Device.CUDA, Device.CPU},
}


class TrainConfig(StrictModel):
    kind: Literal["train"] = Field(
        default="train", description="Config type. Must be 'train' for this file."
    )
    name: str = Field(description="A short name for this training configuration.")
    dataset_id: str | None = Field(
        default=None, description="Dataset build to train on. Empty means the most recent one."
    )
    init_from_run: str | None = Field(
        default=None,
        description=(
            "Continue training from a finished run's adapter (same model; Transformers + PEFT "
            "backend). Use it to run KTO or GRPO after supervised training. The LoRA settings "
            "then come from that adapter."
        ),
    )
    model: ModelRef = Field(description="The base model.")
    backend: Backend = Field(
        default=Backend.AUTO,
        description="Training engine. 'auto' picks MLX on Apple Silicon, otherwise Transformers + PEFT.",
    )
    device: Device = Field(
        default=Device.AUTO,
        description="Hardware for Transformers + PEFT. 'auto' uses an NVIDIA GPU if present, else the CPU.",
    )
    precision: Precision = Field(
        default=Precision.AUTO,
        description="Number format. 'auto' picks 4-bit QLoRA or bf16/fp16 on NVIDIA, fp32 on CPU.",
    )
    preset: Literal["quick", "standard", "thorough"] = Field(
        default="standard",
        description=(
            "Starting point for the training settings. 'quick' checks that everything works, "
            "'standard' is a sensible default, 'thorough' trains longer and more carefully. "
            "Settings you write under 'training' override the preset."
        ),
    )
    training: TrainingOptions = Field(default_factory=TrainingOptions, description="Training loop.")
    lora: LoraOptions = Field(default_factory=LoraOptions, description="LoRA adapter shape.")
    multitask: TrainMultiTask = Field(
        default_factory=TrainMultiTask,
        description="How tasks (categories) are mixed while training.",
    )
    method: Literal["sft", "kto", "grpo"] = Field(
        default="sft",
        description=(
            "'sft' learns the approved answers (default). 'kto' also learns from answers marked "
            "bad (rejected). 'grpo' generates several answers per question and learns from "
            "verifiable rewards (format, syntax, overlap with the approved answer). KTO and GRPO "
            "run on Transformers + PEFT only and work best after an SFT run (init_from_run); "
            "GRPO is slow on a CPU."
        ),
    )
    kto: KtoOptions = Field(
        default_factory=KtoOptions, description="Settings used only with method 'kto'."
    )
    grpo: GrpoOptions = Field(
        default_factory=GrpoOptions, description="Settings used only with method 'grpo'."
    )
    system_prompt: str = Field(
        default=DEFAULT_SYSTEM_PROMPT,
        min_length=1,
        description="Must be identical to the dataset's system prompt; chat uses it too.",
    )

    @model_validator(mode="after")
    def _compatible_choices(self) -> TrainConfig:
        if self.device not in _BACKEND_DEVICES[self.backend]:
            raise ValueError(
                f"device '{self.device.value}' can't be used with backend '{self.backend.value}'"
            )
        if self.backend is Backend.MLX and self.precision not in (Precision.AUTO,):
            raise ValueError(
                "MLX picks precision from the model files (4-bit models train as QLoRA); "
                "leave precision on 'auto'"
            )
        if self.device is Device.CPU and self.precision in (Precision.QLORA_4BIT, Precision.FP16):
            raise ValueError(f"precision '{self.precision.value}' is not supported on CPU")
        if self.backend is Backend.MLX and self.lora.use_rslora:
            raise ValueError(
                "use_rslora is not available on MLX (mlx-lm has no rank-stabilized LoRA); "
                "turn it off or use backend 'hf_peft'"
            )
        hf_only = [
            name
            for name in ("neftune_noise_alpha", "loraplus_lr_ratio")
            if getattr(self.training.hf_peft, name) is not None
        ]
        if self.backend is Backend.MLX and hf_only:
            raise ValueError(
                f"{', '.join(hf_only)} is not available on MLX (mlx-lm has neither); "
                "turn it off or use backend 'hf_peft'"
            )
        if self.method == "grpo" and self.training.hf_peft.neftune_noise_alpha is not None:
            raise ValueError(
                "neftune_noise_alpha is for supervised training (methods 'sft' and 'kto'); "
                "turn it off for 'grpo'"
            )
        if self.backend is Backend.MLX and self.method != "sft":
            raise ValueError(
                f"method '{self.method}' needs backend 'hf_peft' "
                f"(mlx-lm has no {self.method.upper()})"
            )
        if self.backend is Backend.MLX and self.init_from_run:
            raise ValueError(
                "init_from_run needs backend 'hf_peft' (MLX can't load a PEFT adapter)"
            )
        return self


# --------------------------------------------------------------------------- evaluate


class AcceptanceCriteria(StrictModel):
    min_test_items: int = Field(
        default=50, ge=1, description="Fewer test items than this gives an 'inconclusive' verdict."
    )
    min_review_coverage: float = Field(
        default=1.0,
        gt=0,
        le=1,
        description="Share of test pairs that must be reviewed (1.0 = all).",
    )
    min_non_tied_pairs: int = Field(
        default=20,
        ge=1,
        description="Reviews that picked a winner (not a tie) needed for a verdict.",
    )
    sign_test_alpha: float = Field(
        default=0.05,
        gt=0,
        lt=1,
        description="Significance level of the sign test. Lower demands stronger evidence.",
    )
    max_category_net_loss_share: float = Field(
        default=0.20,
        ge=0,
        le=1,
        description="Reject if, in any category with 5+ items, (losses - wins) / items exceeds this.",
    )
    max_deterministic_drop_pts: float = Field(
        default=2.0,
        ge=0,
        description="Reject if automatic checks pass this many points less often.",
    )
    max_regression_set_drop_pts: float = Field(
        default=5.0,
        ge=0,
        description="Reject if the general coding prompts pass this many points less often.",
    )


class GenerationOptions(StrictModel):
    max_new_tokens: int = Field(
        default=512, ge=1, le=8192, description="Longest answer the model may write, in tokens."
    )


# Thresholds each evidence level sets (decided 2026-12-01 for datasets of 100–500 pairs). Alpha
# stays 0.05 at every level, so 10 decisive reviews still need at least 9 wins.
EVIDENCE_LEVELS: dict[str, dict[str, int]] = {
    "standard": {"min_test_items": 50, "min_non_tied_pairs": 20},
    "small_dataset": {"min_test_items": 20, "min_non_tied_pairs": 10},
}


class EvaluateConfig(StrictModel):
    kind: Literal["evaluate"] = Field(
        default="evaluate", description="Config type. Must be 'evaluate' for this file."
    )
    evidence_level: Literal["standard", "small_dataset", "custom"] = Field(
        default="standard",
        description=(
            "How much evidence a verdict needs. 'standard': 50 test items and 20 decisive reviews. "
            "'small_dataset': 20 and 10, for 100–250 pairs; weaker evidence. 'custom': the "
            "values under 'acceptance'."
        ),
    )
    acceptance: AcceptanceCriteria = Field(
        default_factory=AcceptanceCriteria, description="Rules for the accept/reject verdict."
    )
    generation: GenerationOptions = Field(
        default_factory=GenerationOptions,
        description="Answer generation (always greedy, so results are repeatable).",
    )
    include_regression_set: bool = Field(
        default=True,
        description="Also run the bundled general coding prompts to catch regressions.",
    )
    review_seed: int = Field(
        default=1234, description="Seed for the hidden A/B order in blind review."
    )
    consistency_repeats: int = Field(
        default=3,
        ge=0,
        le=10,
        description=(
            "Pairs shown a second time at the end of the blind review, with A and B swapped and "
            "unmarked, to measure how consistent your judging is (at most a fifth of the test "
            "items). Only the first judgement counts for the verdict. 0 turns this off."
        ),
    )
    base_system_prompt: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
        | None
    ) = Field(
        default=None,
        description=(
            "Compare against the base model given this system prompt instead of the training "
            "one, to see whether fine-tuning beats simply prompting the base model well. The "
            "fine-tuned model keeps the training prompt. Empty: both use the training prompt."
        ),
    )
    extra_questions: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
    ] = Field(
        default_factory=list,
        max_length=500,
        description=(
            "Your own test questions, without answers. Both models answer them and they join the "
            "blind review and the verdict (category 'extra'). They must not repeat or closely "
            "reword a dataset question."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_evidence_level(cls, data: Any) -> Any:
        """A named level sets its thresholds. Configs saved before levels existed have no
        ``evidence_level``: they keep their acceptance values ('custom' when they differ)."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        acceptance = dict(data.get("acceptance") or {})
        level = data.get("evidence_level")
        if level is None:
            standard = EVIDENCE_LEVELS["standard"]
            differs = any(k in acceptance and acceptance[k] != v for k, v in standard.items())
            level = data["evidence_level"] = "custom" if differs else "standard"
        if level in EVIDENCE_LEVELS:
            data["acceptance"] = {**acceptance, **EVIDENCE_LEVELS[level]}
        return data


# --------------------------------------------------------------------------- export


class ExportConfig(StrictModel):
    kind: Literal["export"] = Field(
        default="export", description="Config type. Must be 'export' for this file."
    )
    merge: bool = Field(
        default=False,
        description="Also build a standalone model with the adapter merged in. Uses more disk.",
    )
    gguf: Literal["none", "f16", "q8_0"] = Field(
        default="none",
        description=(
            "Also write the merged model as one GGUF file with an Ollama Modelfile, for Ollama, "
            "llama.cpp or LM Studio. 'f16' keeps 16-bit weights; 'q8_0' is about half the size "
            "with answers that can differ slightly. Implies merge (Qwen2 and Qwen3 models)."
        ),
    )
    out_dir: str | None = Field(
        default=None, description="Where to write the export. Empty means inside the run folder."
    )


CONFIG_MODELS: dict[str, type[StrictModel]] = {
    "ingest": IngestConfig,
    "dataset": DatasetConfig,
    "train": TrainConfig,
    "evaluate": EvaluateConfig,
    "export": ExportConfig,
}
