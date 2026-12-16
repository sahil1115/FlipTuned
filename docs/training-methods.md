# Training methods

FlipTuned's defaults are plain LoRA, supervised training (SFT) and one mixed dataset. Everything
below is optional. You choose it on the training-config screen under **Fine-tuning technique**,
on the Dataset screen under **Several tasks and KTO**, or in the config files.

**Status:** added in v0.4.0 and unit-tested. KTO and GRPO were also run with a real model on an
NVIDIA T4 on Kaggle (2026-12-11, synthetic fixtures only, `qwen2.5-coder-0.5b`, fp16): KTO from the
base model and after an SFT run, GRPO after an SFT run and from the base model. All four finished,
and evaluation and chat on the results worked. That check shows the methods run; with 6 rejected
answers and 15–30 GRPO updates it doesn't show how much they improve answers.

DoRA and rsLoRA were run on the same T4 the same day: on `qwen2.5-coder-0.5b` in fp16 and in QLoRA
4-bit, and on `qwen2.5-coder-1.5b` in QLoRA 4-bit, each alone and together, then merged, chatted
with and evaluated, plus KTO started from a DoRA run. All finished. Task instructions with the
natural mix and with temperature balancing were run there too: training, chat with a task, and
evaluation all finished. The MLX paths are **not run** with a real model. Please report what you
find.

## LoRA variants

- **DoRA** (`lora.variant: dora`): weight-decomposed LoRA. It often does better at low ranks, but
  it's slower and uses somewhat more memory. It works on every backend. On a T4, training took
  about 20% longer than LoRA in fp16 and over twice as long with QLoRA 4-bit; answering before the
  adapter is merged was also slower (evaluation about 1.9× as long).
- **rsLoRA** (`lora.use_rslora: true`): rank-stabilized scaling, alpha / sqrt(rank) instead of
  alpha / rank, which is steadier at high ranks. Transformers + PEFT only. At low ranks it makes
  the adapter's updates larger (at rank 8 and alpha 16, a scale of 5.7 instead of 2), much like a
  higher learning rate, so validation loss falls faster; that alone doesn't mean better answers.

## Training tweaks (Transformers + PEFT)

Both are off by default and set under Advanced settings (`training.hf_peft.*`). Neither exists in
mlx-lm, so on Apple Silicon they need Transformers + PEFT; the config check and preflight say so.

- **NEFTune** (`training.hf_peft.neftune_noise_alpha`, e.g. `5`): adds small random noise to the
  word embeddings during training only (Jain et al., 2023, "NEFTune: Noisy Embeddings Improve
  Instruction Finetuning"; the paper used 5). It acts against overfitting a small dataset and can
  make answers fuller. It may also make them longer, so compare with an evaluation. Chat, export and
  evaluation never add noise. SFT and KTO only; it is hidden and refused with GRPO.
- **LoRA+** (`training.hf_peft.loraplus_lr_ratio`, e.g. `16`): the adapter's B matrices learn this
  many times faster than its A matrices (Hayou et al., 2024, "LoRA+: Efficient Low Rank Adaptation
  of Large Models"; the authors suggest 16 as a starting point). It often reaches the same loss in
  fewer updates. Because it raises the effective learning rate, lower `training.learning_rate` if
  the loss jumps around.

## Methods (`method`)

| Method | What it learns from | Needs |
|---|---|---|
| `sft` (default) | Your approved answers | Nothing extra |
| `kto` | Approved answers (desirable), and as undesirable: answers you rejected in Review and/or answers a fine-tuned model lost in blind review | A dataset built with `preference.kto_undesirable_from_rejected: true` and/or `preference.kto_undesirable_from_evaluations: [<evaluation IDs>]`; `training.batch_size` of 2 or more |
| `grpo` | Several generated answers per question, scored by verifiable rewards | Time: it generates `grpo.num_generations` answers at every step, so use an NVIDIA GPU if you can |

KTO and GRPO work best after a supervised run. Set **Start from** (`init_from_run`) to a finished
SFT run of the same model, and its adapter becomes the starting point. Both usually need a lower
learning rate, 1e-5 to 5e-5; preflight warns otherwise. GRPO runs for `grpo.max_steps` updates and
has no validation or early stopping.

KTO never uses a rejected record that has a privacy finding. It also never uses one whose question
is in the validation or test split, or one identical to an approved record.

**Answers lost in blind review.** After you judge an evaluation, every pair where you preferred the
base model's answer holds a fine-tuned answer that is worse than the base model's. List the
evaluation in `preference.kto_undesirable_from_evaluations` (or tick it under "Several tasks and
KTO" on the Dataset screen) and the next build writes those answers as undesirable examples, next
to the approved answer for the same question (your own extra test questions are skipped: they have
no approved answer). Those questions were test items, so the build
**moves their groups to train**: they are never test material again, the new test set is smaller,
and the new evaluation doesn't compare one to one with the old one (the build warns
`judged_losses_in_train`). A loss is left out when its record is no longer approved, its question
(or task instruction) changed, the answer equals the approved one, the record or the answer has a
privacy finding (built-in patterns), it is a repeat, or it is too long; the manifest counts each
reason under `preference`. Judgements are part of the dataset fingerprint, so judging more pairs
and rebuilding gives a new dataset.

## Verifiable rewards (RLVR) for GRPO

| Reward (`grpo.rewards.*`) | 1.0 when |
|---|---|
| `format` | The answer isn't empty, has a code block when the approved answer has one, and closes its fences |
| `syntax` | Every Python and JSON block parses |
| `language` | The code block uses the approved answer's language |
| `no_repetition` | The text doesn't loop |
| `reference_f1` | Word overlap (token F1) with the approved answer, from 0 to 1 |
| `length` | The answer is at most twice the approved answer's length plus 200 characters; less above that |

FlipTuned never runs generated code. The rewards parse Python and JSON but never execute them, so
unit tests as rewards are not offered: running model-written code on your machine would be unsafe.
Set a weight to 0 to switch a reward off.

## Multi-task

- **Task instructions** (dataset `multitask.task_instructions`, or the Dataset screen): a task is a
  record's `category`. Its instruction goes before every question in that category, separated by
  a blank line. Evaluation uses it automatically, chat applies it when you pick the task, and the
  export records it.
- **Task balancing** (training `multitask.balance: temperature`, or **Balance tasks**): repeats
  examples of smaller tasks while training, so large tasks don't drown them out. No example is
  dropped, and the dataset files never change. `multitask.temperature` (1–10) sets how evenly the
  tasks are mixed.
- **Per-task results:** `report.md` and `metrics.json` show each task's automatic-check pass rates
  and word overlap.

## What runs where

| Option | Transformers + PEFT (CPU, NVIDIA) | MLX (Apple Silicon) |
|---|---|---|
| LoRA | yes | yes |
| DoRA | yes (run on an NVIDIA T4) | yes (not run) |
| rsLoRA | yes (run on an NVIDIA T4) | no |
| SFT | yes | yes |
| KTO | yes (run on an NVIDIA T4) | no |
| GRPO | yes (run on an NVIDIA T4) | no |
| Start from a run | yes | no |
| NEFTune, LoRA+ | yes (tiny model on CPU only) | no |
| Task instructions and balancing | yes (run on an NVIDIA T4) | yes (balancing not run) |

On Apple Silicon, choose Transformers + PEFT under Advanced settings to use KTO, GRPO, rsLoRA,
NEFTune, LoRA+ or Start from. It runs on the CPU there.
