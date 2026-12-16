# Checking the NVIDIA path on a free Kaggle T4

FlipTuned is developed on machines without an NVIDIA GPU, so its CUDA path (fp16 training, QLoRA
4-bit, merging) needs a real GPU to be verified. A free Kaggle notebook with a T4 (16 GB, Linux) is
enough. `scripts/kaggle_t4_check.py` runs the whole check in about an hour.

## Synthetic data only

The check uses only the synthetic fixtures in `tests/fixtures/` and the sample configs. **Never
upload your own Q&A to Kaggle**: Kaggle is a cloud service, and FlipTuned's promise is that your
data stays on your machine. Train on your real data on your own computer.

## What it does

In this order, each step with a time budget. If the hour runs out, the last steps are skipped and
marked so.

1. Shows the GPU and driver (`nvidia-smi`), installs uv and Python 3.12, and runs
   `uv sync --extra cuda --extra qlora --extra web --extra dev`.
2. Checks that PyTorch sees the GPU and whether it has native bf16. A T4 doesn't, so FlipTuned
   picks fp16.
3. `fliptuned doctor`, then `pytest -m cuda`.
4. Ingests the synthetic fixtures and fine-tunes `qwen2.5-coder-0.5b` with `precision: auto`
   (preset `quick`, 1 epoch). Then it evaluates 5 test items, asks one chat question and exports a
   merged model.
5. Fine-tunes `qwen2.5-coder-1.5b` with QLoRA 4-bit.
6. If time is left: the offline test suite and the `tiny` tests on Linux.

## How to run it

1. On your computer, download the source zip of the latest FlipTuned release from GitHub.
2. On Kaggle: **Datasets → New dataset**, upload the zip, name it `fliptuned-src`, and keep it
   **private**.
3. Create a notebook. In **Settings**, set **Accelerator: GPU T4 x1** and turn **Internet** on.
4. **Add input → Datasets → fliptuned-src**.
5. Paste the contents of `scripts/kaggle_t4_check.py` into one cell and run it. Optional
   arguments: `--budget-min 60`, `--input /kaggle/input/fliptuned-src`, `--work /kaggle/working`.
   For a first look, run it with `--dry-run`, which only lists the steps.
6. Download `/kaggle/working/fliptuned_t4_summary.txt` (Output panel) and share it. It holds exit
   codes, durations, training statistics (loss, updates, peak GPU memory) and the last lines of each
   step's output. The chat reply is left out.

### With the Kaggle CLI instead of the web page

Upload the source (`git archive --format=tar.gz -o <folder>/fliptuned-src.tar.gz HEAD` plus a
`dataset-metadata.json`) with `kaggle datasets create -p <folder>`; datasets are private by default.
Then push a script kernel whose metadata has `"enable_gpu": "true"`, `"enable_internet": "true"`
and `"dataset_sources": ["<user>/fliptuned-src"]`:
`kaggle kernels push -p <kernel-folder> --accelerator NvidiaTeslaT4 -t 3600`. The kernel unpacks
the archive (Kaggle may leave it packed) and runs the script. Follow it with `kaggle kernels status`
and fetch the summary with `kaggle kernels output`. A new version of an existing kernel can wait in
the queue for a long time; deleting the kernel and pushing it again started it at once (2026-12-01).

## KTO and GRPO only

`--suite methods` replaces the steps above with a shorter check of the preference and reward
methods on `qwen2.5-coder-0.5b`: it builds a dataset with KTO's undesirable examples, trains SFT,
then KTO (from the base model and from the SFT run), GRPO (from the SFT run and from the base
model), evaluates 5 test items and asks one chat question on the KTO and GRPO runs, and finishes
with `pytest -m slow -k "kto or grpo"`. On a T4 it took about 24 minutes (2026-12-11). The
synthetic fixtures have only 6 rejected answers, so it shows that the methods run, not how much
they help.

## DoRA and rsLoRA only

`--suite variants` trains `qwen2.5-coder-0.5b` four times in fp16 on the same data and seed: LoRA,
DoRA, rsLoRA, and DoRA with rsLoRA. It then exports merged models and asks one chat question for
DoRA and rsLoRA, runs KTO from the DoRA run, trains `qwen2.5-coder-1.5b` with QLoRA 4-bit plus DoRA
and plus rsLoRA, and evaluates 5 test items on the DoRA and rsLoRA runs. On a T4 it took about 33
minutes (2026-12-11).

## Several tasks only

`--suite multitask` builds a dataset with an instruction for each of the fixtures' four categories,
trains `qwen2.5-coder-0.5b` in fp16 with the natural mix and with temperature balancing, asks one
chat question with `--task`, evaluates 5 test items on both runs and runs the multi-task unit
tests. On a T4 it took about 15 minutes (2026-12-11).

## GGUF and Ollama export

`scripts/ollama_check.py` checks the GGUF + Modelfile export in a real Ollama. It needs no GPU, so
run it in a **CPU** notebook (Accelerator: None, Internet on): install Ollama with its official
script (`curl -fsSL https://ollama.com/install.sh | sh`; Kaggle's image needs `apt-get install -y
zstd` first), copy the source out of `/kaggle/input` (read-only), run `uv sync --extra cpu`, then
`uv run python scripts/ollama_check.py --work /kaggle/working/ollama-check --allow-download`. It
starts its own `ollama serve` on a free port with its own model folder, converts
`qwen2.5-coder-0.5b` (f16 and q8_0) and `qwen3-0.6b`, and compares Ollama's prompts and greedy
answers with Transformers'. About 10 minutes (2026-12-16). The same command works on any computer
with Ollama installed.

## If something fails

- **`torch sees the GPU` prints `available False`.** FlipTuned's CUDA build of PyTorch uses CUDA 13.0,
  which needs NVIDIA driver 580 or newer. The `gpu` step shows the driver version. An older driver
  can't run it. Note this in the results; on your own computer, update the NVIDIA driver.
- **A step timed out.** The summary says which. Run the notebook again with a larger
  `--budget-min` if your Kaggle quota allows.
- **`No FlipTuned source`.** The dataset isn't attached, or it has a different name. Check
  **Add input**, or pass `--input`.
