# Training methods

FlipTuned's defaults are plain LoRA, supervised training (SFT) and one mixed dataset. Everything
below is optional. You choose it on the training-config screen under **Fine-tuning technique**,
on the Dataset screen under **Several tasks and KTO**, or in the config files.

**Status:** added in v0.4.0. These options are unit-tested, but they haven't been run with a real
model yet: tiny, e2e, CUDA and MLX runs are **not run**. Please report what you find.

## LoRA variants

- **DoRA** (`lora.variant: dora`): weight-decomposed LoRA. It often does better at low ranks, but
  it's slower and uses somewhat more memory. It works on every backend.
- **rsLoRA** (`lora.use_rslora: true`): rank-stabilized scaling, alpha / sqrt(rank) instead of
  alpha / rank, which is steadier at high ranks. Transformers + PEFT only.

## Methods (`method`)

| Method | What it learns from | Needs |
|---|---|---|
| `sft` (default) | Your approved answers | Nothing extra |
| `kto` | Approved answers (desirable) and answers you rejected in Review (undesirable) | A dataset built with `preference.kto_undesirable_from_rejected: true`; `training.batch_size` of 2 or more |
| `grpo` | Several generated answers per question, scored by verifiable rewards | Time: it generates `grpo.num_generations` answers at every step, so use an NVIDIA GPU if you can |

KTO and GRPO work best after a supervised run. Set **Start from** (`init_from_run`) to a finished
SFT run of the same model, and its adapter becomes the starting point. Both usually need a lower
learning rate, 1e-5 to 5e-5; preflight warns otherwise. GRPO runs for `grpo.max_steps` updates and
has no validation or early stopping.

KTO never uses a rejected record that has a privacy finding. It also never uses one whose question
is in the validation or test split, or one identical to an approved record.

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
| DoRA | yes | yes (not run) |
| rsLoRA | yes | no |
| SFT | yes | yes |
| KTO | yes (not run) | no |
| GRPO | yes (not run) | no |
| Start from a run | yes | no |
| Task instructions and balancing | yes | yes (balancing not run) |

On Apple Silicon, choose Transformers + PEFT under Advanced settings to use KTO, GRPO, rsLoRA or
Start from. It runs on the CPU there.
