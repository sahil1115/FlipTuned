# FlipTuned

Version **v0.5.11** · Apache-2.0 · by Sahil ([@sahil1115](https://github.com/sahil1115))

**Limits first.** Fine-tuning does not reliably memorize documents or recall facts, and because FlipTuned
prohibits retrieval at inference time, this is a structural limit, not a tuning problem. The model keeps its
pretraining knowledge, so its answers do not come only from your organization's data. It cannot check its
answers against sources and must not be trusted to produce citations, policies, API names, file paths or
decisions. New data means rebuilding the dataset and retraining.

FlipTuned turns approved historical Q&A into a fine-tuning dataset, fine-tunes a small open-weight model
with LoRA on the hardware you have (NVIDIA CUDA, Apple Silicon MLX, or CPU), measures whether fine-tuning
helped, and lets you chat with the result. Everything runs on your machine: the data, training,
evaluation, chat and the web UI. Nothing is sent anywhere except package installs and model downloads
from Hugging Face that you allow.

What it's good for: adapting a small code model to your approved answer style, coding conventions and
recurring solution patterns. What it isn't: a search engine over your documents.

## 1. Platforms and hardware

| Machine | Backend | What you get |
|---|---|---|
| Windows 10/11 x64 or Linux with an NVIDIA GPU (driver ≥ 580, RTX 20-series / T4 or newer) | `hf_peft` on CUDA | 4-bit QLoRA; models up to a few billion parameters depending on VRAM |
| macOS 14+ on Apple Silicon | `mlx` | LoRA on 4-bit models in unified memory |
| Anything else (Windows, macOS, Linux, CPU only) | `hf_peft` on CPU | testing and models up to about 1B parameters; slow |

FlipTuned picks the backend automatically and `fliptuned doctor` tells you which one and why. You
need about 40 GB of free disk for real fine-tuning (model cache, checkpoints, exports).

**Run so far:** Windows 11 on CPU only. The CUDA and MLX paths are written and unit-tested with fakes,
but have **never been run** on real hardware. See [section 13](#13-known-limitations).

Details (CUDA drivers, bitsandbytes, memory tips per device, the Rosetta check on Macs):
[docs/platforms.md](docs/platforms.md).

## 2. Install

You need [uv](https://docs.astral.sh/uv/) and git; uv installs Python 3.12 itself if needed.
[Node.js](https://nodejs.org/) 22 is needed only to build the web UI. Get the source (clone or unzip),
open a terminal in the folder, and ask FlipTuned which install fits this machine:

```text
uv run fliptuned doctor --suggest-install
```

Then run the matching command:

| OS and hardware | Command |
|---|---|
| Windows or Linux, NVIDIA GPU | `uv sync --extra cuda --extra qlora --extra web` |
| macOS on Apple Silicon | `uv sync --extra mlx --extra cpu --extra web` |
| Windows, macOS or Linux, CPU only | `uv sync --extra cpu --extra web` |

Add `--extra dev` for the test tools. Build the web UI once:

```text
npm --prefix web ci
npm --prefix web run build
```

Check the result with `uv run fliptuned doctor`. Installed and run so far: Windows 11 CPU
(`--extra cpu --extra web --extra dev`). The CUDA and MLX commands resolve (`uv sync --dry-run`
on Windows) but have **not been installed** on matching hardware.

**One-command start, and shortcuts.** `uv run fliptuned serve` starts the app on every OS. Optional
shortcuts so you don't need a terminal in the project folder:

- **macOS / Linux:** add an alias to `~/.zshrc` or `~/.bashrc`, with your project path, then open a
  new terminal and run `fliptuned-ui`:

  ```text
  alias fliptuned-ui='uv run --project ~/FlipTuned fliptuned serve'
  ```

- **Windows:** double-click `scripts\fliptuned-serve.cmd` (extra arguments go to `serve`, e.g.
  `scripts\fliptuned-serve.cmd --port 8780`). To add it to the Start menu, run this once in
  PowerShell with your project path:

  ```text
  $s = (New-Object -ComObject WScript.Shell).CreateShortcut("$env:APPDATA\Microsoft\Windows\Start Menu\Programs\FlipTuned.lnk")
  $s.TargetPath = "C:\path\to\FlipTuned\scripts\fliptuned-serve.cmd"
  $s.Save()
  ```

  Close the console window (or press Ctrl+C) to stop the server; running jobs keep going.

The alias was tested in Git Bash on Windows (not yet on macOS or Linux); the `.cmd` and the shortcut
snippet were tested on Windows 11.

## 3. Quick start on synthetic data

The repository ships synthetic Q&A in `tests/fixtures/`. Use the app home `./.dev-home` for trying
things out, so nothing mixes with your real data in `~/.fliptuned`:

```text
uv run fliptuned serve --home ./.dev-home
```

In the browser: **Settings** → turn on developer mode (shows the tiny test model) → **Data sources** →
add the `tests/fixtures` folder → scan → ingest → **Review** → approve → **Dataset** → build with
`tiny-qwen2` → **Training config** → save and preflight → start → watch the **run monitor** →
**Evaluation** → **Chat**. On a laptop CPU this takes a few minutes; the tiny model's answers are
nonsense, it's only there to exercise the pipeline.

The same on the command line is in [section 5](#5-cli-pipeline).

## 4. The web app

```text
uv run fliptuned serve                                    # opens http://127.0.0.1:8765/#token=...
uv run fliptuned serve --home ./.dev-home --no-browser    # print the link instead
```

The server listens on 127.0.0.1 only, answers only requests for `127.0.0.1:<port>` or
`localhost:<port>`, and every API call needs the access token in the printed link (new for every
launch). If port 8765 is taken it uses the next free one; the port can be changed in Settings or with
`--port`. Without a UI build, `serve` shows a placeholder page.

The dashboard leads with what you came for: the next step, then **your latest model**: whether
fine-tuning helped, how its loss went against the run before, and one click to chat with it, compare
it or export it. While its evaluation still needs judging, you judge the blind pairs right there:
the question, answer A and answer B side by side, and **A is better**, **B is better** or **Tie**
(keys 1, 2 and 3). After the last pair the verdict appears in the same place, with the comparisons
as a bar.

![Judging blind pairs on the dashboard (the answers in this picture are synthetic demo text)](docs/screenshots/v0.5.10/judge-on-dashboard.png)

![The verdict after judging, in the dark theme](docs/screenshots/v0.5.10/verdict-dark.png)

| Screen | What you do there |
|---|---|
| Dashboard | The next step, your latest model (judge its blind pairs, then did fine-tuning help, loss, chat/compare/export), the live job, runs, data, this machine |
| Data sources | Allow a folder or upload files, scan, map columns, ingest with live progress |
| Review | Filter, read and approve or reject records (one at a time or in bulk); privacy findings are redacted |
| Dataset | Build grouped train/valid/test splits; statistics, warnings and exclusions |
| Models | The catalog, what fits on this machine (estimates), downloads |
| Training config | Beginner view, Advanced settings with an explanation for every field, versioned configs |
| Preflight | Every check with pass/warn/fail and what to do; Start training |
| Run monitor | Live loss chart, best checkpoint, ETA, peak memory, log, Cancel and Resume |
| Evaluation | Base vs fine-tuned, blind A/B review with keys 1/2/3, the verdict and why |
| Chat | Streamed chat with the fine-tuned or base model; nothing is logged |
| Runs | History, compare two runs, artifacts, export, archive, delete |
| Settings | Allowed folders, idle timeout, port, developer mode, the doctor report |

The full walkthrough with screenshots from the end-to-end tests: [docs/ui-guide.md](docs/ui-guide.md).
The HTTP API: [docs/api.md](docs/api.md).

## 5. CLI pipeline

Every command has `--help`, prints counts and statistics (never record text), exits non-zero on
failure, and accepts `--home` (default `~/.fliptuned`, or `FLIPTUNED_HOME`).

| Command | What it does |
|---|---|
| `doctor [--suggest-install]` | Machine, accelerator, installed packages, chosen backend and why |
| `status` | Datasets, runs, active job, latest verdicts, disk use |
| `scan <dir>` | Counts and types of files in a folder, without reading their content |
| `ingest --config <file>` | CSV / XLSX / JSONL / Markdown / TXT → normalized records, with quality and privacy flags |
| `data-audit [--processed <dataset>]` | Statistics about the records or a built dataset |
| `review export --out <file>` / `review import <file>` | Approve or reject records in a spreadsheet |
| `review decide --set <decision> [--source …] [--status …] [--flag …] [--category …] --yes` | Approve, reject or reset every matching record at once (without `--yes`, only counts) |
| `build-dataset --config <file>` / `validate-dataset <dataset>` | Grouped train/valid/test splits |
| `models list` | The model catalog and what fits on this machine (estimates) |
| `train --config <file> [--dry-run] [--then-evaluate]` | Preflight checks, then LoRA training as a job; `--then-evaluate` generates the evaluation answers right after (also on `jobs resume`) |
| `retrain <run> [--yes]` | Train a run again on your latest approved data with exactly the same settings (without `--yes`, only what changed) |
| `configs list \| show <name> \| duplicate <name> <new>` | Saved, versioned training configs |
| `sources list` / `sources delete <name> --confirm <name>` | List data sources; permanently delete one with its ingested records, uploads and review decisions |
| `jobs list \| follow <job> \| cancel <job> \| resume <run> \| selftest` | Background jobs |
| `evaluate --run <run>` / `--score <sheet>` / `--baseline-only --dataset <dataset>` | Base vs fine-tuned, blind review, verdict |
| `chat --run <run> [--base] [--prompt "..."]` | Talk to the model (weights only, nothing logged) |
| `export --run <run> [--merge] [--gguf f16\|q8_0]` | Adapter + metadata; optionally a merged standalone model, and a GGUF file with an Ollama Modelfile |
| `serve [--port 8765] [--no-browser]` | The local web app and API on 127.0.0.1 only |

**JSONL files** (`.jsonl`, one JSON object per line) are read two ways:

- lines with your own keys go through a mapping like CSV columns, with keys in place of column
  names (`columns: {question: prompt, answer: completion}`); a list of tags becomes the tags;
- chat lines, `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`, and plain
  `{"prompt": ..., "completion": ...}` lines need no mapping. System messages are ignored, because
  FlipTuned trains with its own fixed system prompt.

A line that isn't a JSON object, or a conversation with more than one user turn, is reported with
its line number and counted under rows not ingested, never dropped silently.

The whole pipeline on the synthetic fixtures (every line was run in a fresh `./.dev-home` on Windows 11
CPU, about 25 minutes in all, most of it the evaluation's generation):

```text
uv run fliptuned scan tests/fixtures --home ./.dev-home
uv run fliptuned ingest --config configs/ingest.sample.yaml --home ./.dev-home
uv run fliptuned ingest --config configs/ingest-synthetic.sample.yaml --home ./.dev-home
uv run fliptuned review export --out ./.dev-home/review.csv --status pending_review --home ./.dev-home
#   fill in the 'decision' column (approved / rejected / pending_review), then:
uv run fliptuned review import ./.dev-home/review.csv --home ./.dev-home
#   or decide every matching record at once (shows the count first; add --yes to apply):
uv run fliptuned review decide --set approved --source synthetic --status pending_review --home ./.dev-home
uv run fliptuned build-dataset --config configs/dataset.sample.yaml --allow-download --home ./.dev-home
uv run fliptuned validate-dataset fixtures --home ./.dev-home
uv run fliptuned train --config configs/train.sample.yaml --allow-download --home ./.dev-home
uv run fliptuned evaluate --run <run_id> --config configs/evaluate.sample.yaml --home ./.dev-home
#   fill in the 'judgement' column of the review sheet it prints (A, B or tie), then:
uv run fliptuned evaluate --run <run_id> --score <review_sheet.csv> --home ./.dev-home
uv run fliptuned chat --run <run_id> --prompt "How do I read a CSV file in Python?" --home ./.dev-home
uv run fliptuned export --run <run_id> --home ./.dev-home
```

`ingest`, `build-dataset`, `train` and `evaluate` run as jobs: the command waits and prints the
result, or returns at once with `--detach`. Jobs keep running if the terminal closes:

```text
uv run fliptuned jobs list --home ./.dev-home
uv run fliptuned jobs follow <job_id> --home ./.dev-home      # Ctrl+C stops following, not the job
uv run fliptuned jobs cancel <job_id> --home ./.dev-home      # stops at the next step, keeps a checkpoint
uv run fliptuned jobs resume <run_id> --home ./.dev-home      # continue a cancelled or interrupted run
```

Only one job that loads a model (training, evaluation, chat, merge) runs at a time; a second one is
refused with the ID of the job holding the model.

For real data, leave out `--home` and keep your own configs in `configs/local/` (git-ignored).

## 6. Checks before you train: doctor, data-audit, preflight

```text
uv run fliptuned doctor --home ./.dev-home                      # the machine; never opens data folders
uv run fliptuned data-audit --home ./.dev-home                  # records: counts, lengths, flags, duplicates
uv run fliptuned data-audit --processed fixtures --home ./.dev-home    # a built dataset
uv run fliptuned train --config configs/train.sample.yaml --dry-run --home ./.dev-home   # preflight only
```

- **doctor:** OS, CPU, RAM, accelerator, packages, disk space for the app home and the model cache,
  which backend will be used and why, and warnings (e.g. Windows long paths).
- **data-audit:** numbers only, never text: records by status, length percentiles, quality flags,
  privacy findings by type, duplicates; for a dataset, per-split sizes, token lengths and
  reworded-copy pairs.
- **Preflight:** dataset, system prompt, model, backend, memory (estimate), CPU size limit, model
  files, disk, the chat-template test on real training examples, the update count and a CPU time
  estimate. Training doesn't start while any check fails.

Secrets (API keys, tokens, passwords, private keys, connection strings) are found during ingest;
by default (`privacy.policy: exclude`) such records are left out, and reports show only the type and
location, never the value.

## 7. Choosing a model

```text
uv run fliptuned models list --home ./.dev-home
```

| Catalog ID | Parameters | License | Notes |
|---|---|---|---|
| `qwen2.5-coder-0.5b` | 0.49B | Apache-2.0 | fits a CPU; good first try |
| `qwen3-0.6b` | 0.60B | Apache-2.0 | |
| `qwen2.5-coder-1.5b` | 1.54B | Apache-2.0 | over the default CPU limit |
| `qwen3-1.7b` | 2.03B | Apache-2.0 | |
| `qwen3.5-2b` | 2.27B | Apache-2.0 | |
| `tiny-qwen2` | 0.002B | none stated | test-only; shown in developer mode |

All catalog models are public (Apache-2.0) and need no Hugging Face account. A starting point per
machine, from the catalog's training-memory estimates (`models list` shows how they fit yours):

| Your machine | Start with | Estimated training memory |
|---|---|---|
| Laptop without a usable GPU, 8–16 GB RAM | `qwen2.5-coder-0.5b` or `qwen3-0.6b` | 3.0 / 3.5 GB (CPU, fp32) |
| Apple Silicon, 8 GB | `qwen2.5-coder-0.5b` or `qwen2.5-coder-1.5b` | 1.5 / 3.0 GB (MLX, 4-bit) |
| Apple Silicon, 16 GB or more | `qwen3-1.7b` or `qwen3.5-2b` | 3.5 / 4.0 GB (MLX, 4-bit) |
| NVIDIA, 6–8 GB | `qwen2.5-coder-1.5b` | 5.0 GB fp16, 3.0 GB QLoRA 4-bit |
| NVIDIA, 12–16 GB (a T4 included) | `qwen3-1.7b` or `qwen3.5-2b` | 6.0 / 6.5 GB (fp16) |

GPUs without native bf16 (T4, GTX 16-series, RTX 20-series) train in fp16; `precision: auto`
picks it.

**Training methods.** Beyond plain LoRA with supervised training, you can choose DoRA, rsLoRA,
KTO (learns from answers you rejected), GRPO with verifiable rewards (generated code is never
run), and multi-task instructions and balancing. Choose them in the UI under **Fine-tuning
technique**, or in the config. See [docs/training-methods.md](docs/training-methods.md),
`configs/train-kto.sample.yaml`, `configs/train-grpo.sample.yaml` and
`configs/dataset-multitask.sample.yaml`.

`models list` (and the Models screen) shows, per model, the backends this machine has a version for,
the download size, whether it's downloaded, whether its chat template passed the prefix test, and
`fits` / `tight` / `won't fit` from the catalog's **estimate** of peak training memory. Start with the
smallest model that fits; a bigger one is worth it only if evaluation says the small one isn't good
enough. Models download only when you allow it (`--allow-download` or the UI's download button).

## 8. Evaluation and the verdict

```text
uv run fliptuned evaluate --run <run_id> --config configs/evaluate.sample.yaml --home ./.dev-home
uv run fliptuned evaluate --run <run_id> --score <review_sheet.csv> --home ./.dev-home
```

The base model and the fine-tuned model answer the held-out test set and about 20 general coding
prompts, with the same system prompt and greedy decoding, through the run's backend. Automatic checks
look at each answer's shape (empty, looping, cut off, code fences, language tag, Python/JSON syntax;
code is parsed, never run). Then you compare the two answers for every test item **blind**: they appear
as A and B in random order, and which model wrote which is revealed only when scoring. Review in the
UI (keys 1/2/3) or fill in `review_sheet.csv`.

The verdict is `accepted`, `rejected` or `inconclusive`, from an exact sign test and the limits in
the evaluate config (at least 50 test items, every pair reviewed, at least 20 non-tied pairs, no
category losing badly, automatic checks and general coding not dropping more than allowed).
`report.md` lists every input to it. With fewer than 50 test items (as with the fixtures) the verdict
is always `inconclusive`. When the fine-tuned model is ahead but the evidence is too thin, the result
says roughly how many test items a clear verdict would need. You can add your own test questions
(without answers) to an evaluation; ones already in the dataset are refused. To check whether you
needed to fine-tune at all, give the base model your own system prompt (`base_system_prompt`) and
see whether the fine-tuned model still wins. A few pairs are shown twice with A and B swapped, so the
result can say how consistent your judging was. Falling training loss alone doesn't mean the model got better. Details:
[docs/evaluation.md](docs/evaluation.md).

![An evaluation's results: the fine-tuned model ahead 9 to 2, how consistent the judging was, and how much more evidence a clear verdict needs (synthetic judgements on the fixture data)](docs/screenshots/v0.5.11/evaluation-evidence.png)

![Starting an evaluation with your own test questions and a system prompt for the base model](docs/screenshots/v0.5.11/evaluation-start.png)

## 9. Chat and export

```text
uv run fliptuned chat --run <run_id> --home ./.dev-home                  # interactive; /reset, /exit
uv run fliptuned chat --run <run_id> --prompt "How do I ...?" --home ./.dev-home
uv run fliptuned chat --run <run_id> --base --prompt "How do I ...?" --home ./.dev-home   # the base model
uv run fliptuned export --run <run_id> --home ./.dev-home                # adapter + metadata
uv run fliptuned export --run <run_id> --merge --home ./.dev-home        # also a merged standalone model
uv run fliptuned export --run <run_id> --gguf q8_0 --home ./.dev-home    # also GGUF + Ollama Modelfile
```

Chat sends the model only the fixed system prompt (the one it was trained with) and your
conversation: no documents, no dataset records, no search, no external service. Nothing you type is
written to disk. The model stays loaded while you chat and is released after 10 minutes without a
message (the idle timeout in Settings).

An export holds the adapter, the training config, the run metadata and `export.json` (base model repo
and exact revision, license, backend, chat-template settings and the exact system prompt to use).
`--merge` adds `merged/`, a standalone model, and compares five greedy answers before and after
merging (`merge_check.json`). QLoRA runs are merged into the full-precision base, so their answers can
differ slightly; the check shows by how much. On Transformers + PEFT it also measures drift on the
adapter's own answer tokens: how often the merged model's top token is still the same, and the
largest change in a token's log-probability. A greedy answer can split at a near-tie while both
numbers stay tiny; real drift moves them. The Runs screen shows both under each merged export.

**Run it in Ollama, llama.cpp or LM Studio.** `--gguf f16` (16-bit, closest to your model) or
`--gguf q8_0` (8-bit, about half the size) also writes the merged model as one GGUF file in `gguf/`,
with an Ollama `Modelfile` next to it. In the web app it's **Export for Ollama** on the Runs screen,
which shows the command to copy. Then:

![Export for Ollama on the Runs screen, with the ollama create command to copy](docs/screenshots/v0.5.11/export-ollama.png)

```text
ollama create fliptuned-<run-name> -f "<export folder>/gguf/Modelfile"
ollama run fliptuned-<run-name>
```

The Modelfile holds the exact system prompt the model was trained with, a chat template that
FlipTuned checks renders exactly like the model's own, and greedy decoding (the same as FlipTuned's
chat). If the system prompt has characters Ollama's Modelfile format would change (tabs, carriage
returns), it's left out with a note: send it with each request instead. The GGUF file's own chat
template has the model's template options built in (Qwen3: thinking off), so llama.cpp and LM Studio
build the same prompt; recent Ollama versions (0.40) use that template too, older ones the
Modelfile's. FlipTuned writes GGUF itself (with llama.cpp's `gguf` Python package), so no
llama.cpp tools are needed; smaller types such as `Q4_K_M` need llama.cpp's `llama-quantize` on the
f16 file. Supported: the Qwen2.5 and Qwen3 models in the catalog (not Qwen3.5 yet). On a Mac, the
MLX merge is done unquantized when GGUF is asked for.

## 10. Retraining

The model only knows what it was trained on. When you have new or changed Q&A:

```text
uv run fliptuned ingest --config configs/ingest-synthetic.sample.yaml --overwrite --home ./.dev-home
uv run fliptuned review export --out ./.dev-home/review-new.csv --status pending_review --home ./.dev-home
uv run fliptuned review import ./.dev-home/review-new.csv --home ./.dev-home
uv run fliptuned retrain <run_id> --home ./.dev-home        # what changed since that run
uv run fliptuned retrain <run_id> --yes --home ./.dev-home  # rebuild its dataset and train again
uv run fliptuned evaluate --run <new_run_id> --config configs/evaluate.sample.yaml --home ./.dev-home
```

- `ingest --overwrite` replaces that source's records; earlier review decisions stay with records
  whose content didn't change, and changed records go back to review.
- `retrain` rebuilds the run's dataset with exactly the settings it was built with (name, sources,
  split, seed, length limit, task instructions, KTO option), saves the run's own training config,
  pointing at the new dataset, as that config's next version, runs preflight and trains. The new run
  differs from the old one only in its data, so the comparison is fair. It refuses when nothing
  changed, and when another job holds the model it builds nothing. In the web app: **Runs → Retrain
  on your latest data**, or the dashboard's **Your data changed since your latest model** notice.
  To change settings as well, use `build-dataset` and `train` as before.
- A dataset's ID comes from its inputs, so changed data gives a new dataset; the old one and the runs
  trained on it stay. If nothing changed, `build-dataset` says so.
- A training config without `dataset_id` uses the most recent dataset. Every run records the exact
  dataset and config version it used.
- Compare the old and new run in **Runs → Compare**: metrics, verdicts and every setting that differs.
- If you looked at test-set results and then changed the data, the evaluation report notes it.

## 11. Licensing

- FlipTuned itself is licensed under Apache-2.0 (see [LICENSE](LICENSE)).
- Each base model has its own license, shown in `models list`, on the Models screen and in every
  export's `export.json`. The catalog's models are Apache-2.0; the tiny test model states no license
  and is for tests only.
- You are responsible for having permission to use your Q&A data and for following the base model's
  license when you use or share a fine-tuned model.

## 12. Privacy

- No telemetry: `HF_HUB_DISABLE_TELEMETRY=1`, `report_to="none"`, no trackers, no crash reporters.
  The web UI bundles every asset (no CDNs or web fonts).
- Model commands run offline (`HF_HUB_OFFLINE=1`); downloads happen only when you allow them.
- Logs hold counts, metrics and messages, never record or chat text (unless you explicitly turn on
  content debug logging for an ingest).

More: [docs/privacy.md](docs/privacy.md) and [docs/architecture.md](docs/architecture.md).

## 13. Known limitations

- **Never run on real hardware:** the `mlx` backend (Apple Silicon) and `hf_peft` on CUDA (training,
  QLoRA, evaluation, chat, merge). Both are written from the libraries' documentation and source and
  tested with fakes only. Expect fixes on first use.
- **Never run on macOS or Linux** at all; CI is configured for all three OSes but its results are not
  part of this record.
- CPU training is slow and limited to about 1B parameters by default.
- Fine-tuning shapes style and recurring patterns; it doesn't make the model know your documents
  (see the first paragraph).
- With fewer than 50 test items the verdict is always `inconclusive`.
- One user, one machine: the server binds 127.0.0.1 only, with no option to share it.
- One model job at a time (training, evaluation, chat or merge).
- Two tests that create symlinks are skipped on Windows without Developer Mode.

## 14. Tests

```text
uv sync --extra cpu --extra web --extra dev    # or the extras for your machine
uv run ruff check .
uv run ruff format --check .
uv run pytest                                  # offline suite; never downloads a model
uv run pytest -m tiny                          # downloads a tiny test model (a few MB)
uv run pytest -m "mlx or cuda or slow"         # hardware-specific and long tests
npm --prefix web ci
npm --prefix web run lint
npm --prefix web run test
npm --prefix web run build
uv run playwright install chromium             # once, for the end-to-end tests
uv run pytest -m e2e                           # Playwright against a real server
```

Results for v0.5.11 (2026-12-16):

| Check | Windows 11, CPU (`hf_peft`) | macOS, Apple Silicon (`mlx`) | Linux, NVIDIA T4 on Kaggle (`hf_peft` CUDA) |
|---|---|---|---|
| `ruff check .` | passed | not run | not run |
| `pytest` (offline suite) | 611 passed, 2 skipped (symlinks need Developer Mode) | not run | 469 passed, 3 skipped (Windows-only tests; Node not installed) |
| `pytest -m tiny` | 18 passed (CPU training → cancel → resume → evaluate → chat → merge, sampling with a seed, plus the UI flows marked `tiny`). The first run had 1 failure: the evaluation test still expected 14 review rows, before the 2 consistency repeats; the test was updated and passed on rerun. `test_full_workflow_in_the_ui` timed out intermittently before v0.5.9; not seen since | not run | 14 passed (without the browser tests) |
| `pytest -m cuda` | skipped (no GPU) | not run | 2 passed (load + generate; training job with cancel and resume) |
| `pytest -m "mlx or slow"` | not rerun since v0.1.0 (6 passed, 5 skipped; MLX needs Apple Silicon) | not run | not run |
| Web lint / Vitest / build | passed / 132 passed / passed | not run | not run |
| `pytest -m e2e` | 4 passed, 1 skipped (the MLX variant: needs Apple Silicon) | not run | not run |

Real fine-tuning on the Kaggle T4 (synthetic fixtures only, `scripts/kaggle_t4_check.py`, see
`docs/kaggle.md`): `qwen2.5-coder-0.5b` with `precision: auto` (QLoRA 4-bit, because bitsandbytes
was installed) trained 28 updates in 82 s, peak GPU memory 0.95 GB; `qwen2.5-coder-1.5b` with QLoRA
4-bit trained 28 updates in 105 s, peak 2.0 GB. Chat and the merged export (with its before/after
check) passed. Evaluation was still running when the check's 6-minute step limit stopped it: 27 of
50 answers, about 13 s per answer of up to 512 tokens with the 4-bit model.

GGUF + Ollama export (2026-12-16, `scripts/ollama_check.py` on a Kaggle CPU notebook, Linux,
Ollama 0.40.22, synthetic prompts only): `ollama create` accepted the GGUF files of
`qwen2.5-coder-0.5b` (f16 and q8_0) and `qwen3-0.6b` (f16). For all 9 questions Ollama's prompt had
the same number of tokens as FlipTuned's, system prompt included. Greedy answers matched
Transformers on the original weights in 3 of 3 for Qwen3 and 1 of 3 for Qwen2.5 (both types); the
other two split 45–62 characters in, where the original model's top two choices were within
0.07–0.15 logits (16-bit arithmetic decides a near-tie differently). The tiny test model exports and
imports, but llama.cpp can't run it (its 2-number attention heads break an alignment check). Not
run: Ollama on Windows and macOS, LM Studio, llama.cpp on its own, and the MLX merge for GGUF.

Added in v0.4.0 (DoRA, rsLoRA, multi-task, KTO, GRPO): unit tests passed. KTO and GRPO on the
Kaggle T4 (2026-12-11, `scripts/kaggle_t4_check.py --suite methods`, `qwen2.5-coder-0.5b`, fp16):
SFT 26 updates in 72 s; KTO 14 updates (from the base model in 50 s, after the SFT run in 56 s);
GRPO after the SFT run 30 updates in 217 s and from the base model 15 updates in 153 s; peak GPU
memory about 1.05 GB each. Evaluating 5 test items and chat on the KTO and GRPO runs passed, and so
did `pytest -m slow -k "kto or grpo"` (2 passed, tiny model on the CPU). DoRA and rsLoRA on the
same T4 (`--suite variants`, 26 updates each, best validation loss): `qwen2.5-coder-0.5b` in fp16,
LoRA 2.35 in 86 s, DoRA 2.31 in 102 s, rsLoRA 1.69 in 65 s, both 1.68 in 101 s (peak 1.03 GB, 1.20
GB with DoRA); `qwen2.5-coder-1.5b` in QLoRA 4-bit, DoRA 2.34 in 196 s (2.3 GB), rsLoRA 1.61 in 89 s
(2.0 GB). The 0.5B runs also passed in QLoRA 4-bit. Merged export, chat and evaluating 5 test items
passed for DoRA and rsLoRA, and KTO started from a DoRA run passed. Task instructions on the same
T4 (`--suite multitask`, 0.5B in fp16): the natural mix trained 26 updates in 75 s, temperature
balancing (2.0) 29 updates in 64 s, because the smallest task is repeated; chat with `--task` and
evaluating 5 test items passed on both runs.
The `tiny`, `e2e`, `cuda` and Kaggle rows above are from v0.3.0; the Kaggle offline-suite figure too.

No browser request in the E2E runs left `127.0.0.1`.

Development and tests use `./.dev-home` or pytest temp folders, never `~/.fliptuned`.

## Contributors

- Sahil ([@sahil1115](https://github.com/sahil1115)): author and maintainer

## Changelog

- **v0.5.11** (2026-12-16): Ollama export, safer splits and evaluations you can trust more.
  - **Export for Ollama:** `fliptuned export --gguf f16|q8_0` and **Export for Ollama** on the Runs
    screen write the merged model as one GGUF file with an Ollama Modelfile (the exact system
    prompt, a chat template checked to render like the model's own, greedy decoding). The Runs
    screen shows the `ollama create` command with a copy button. Qwen2 and Qwen3 models only.
  - **Merge drift as numbers:** the merge check also scores the adapter's own answers with the
    adapter and the merged model: how often the top token agrees, and the mean and largest change
    in log-probability. Shown on the Runs screen and by the CLI (Transformers + PEFT; MLX reports
    it as not measured).
  - **Near-duplicate questions share a group:** reworded copies (character 5-gram similarity of at
    least `near_duplicate_threshold`, default 0.65) are kept in one split, so a copy can't be in
    training while its twin is in the test set. They are never removed; the build lists them in
    `near_duplicates.json` and Review can show each cluster.
  - **JSONL import:** `.jsonl` files are a fifth input format. Lines with their own keys use the
    column mapping; chat lines (`messages`: user, assistant) and `prompt`/`completion` lines need
    none. Bad lines and multi-turn conversations are reported by line number.
  - **Answers lost in blind review become KTO examples:**
    `preference.kto_undesirable_from_evaluations` turns each pair the base model won into an
    undesirable example for that question, and pins those questions to training.
  - **NEFTune and LoRA+** (Transformers + PEFT): `training.hf_peft.neftune_noise_alpha` and
    `training.hf_peft.loraplus_lr_ratio`, off by default, under Advanced on the Training screen.
  - **Train, then evaluate:** `fliptuned train --then-evaluate` (and a Preflight checkbox) starts
    the evaluation as its own job once training succeeds.
  - **How much more evidence a verdict needs:** when the fine-tuned model is ahead but there is too
    little evidence, the result says about how many pairs with a winner, and test items, would give
    an 80% chance of a clear result.
  - **Your own test questions:** `extra_questions` adds questions without approved answers to an
    evaluation (a text box on the Evaluation screen). A question that repeats or rewords a dataset
    question is refused before the job starts.
  - **Did you need to fine-tune?** `base_system_prompt` lets the base model answer with a system
    prompt you write, so the verdict compares fine-tuning with a well-prompted base model.
  - **Judging consistency:** by default 3 pairs come back at the end of the blind review with A and
    B swapped. Only the first judgement counts; the result says how many repeats got the same
    result. A 14-item evaluation now has 16 pairs to review.
  - New README screenshots in `docs/screenshots/v0.5.11/`: the evaluation results and start form,
    and Export for Ollama.
- **v0.5.10** (2026-12-15): judge the blind pairs on the dashboard.
  - The dashboard could say "Your model is ready" while its own card said "0 of 16 test answers
    judged", and finishing meant leaving for the Evaluation screen. Now, while your newest model's
    evaluation needs judging, the Your model card holds the blind review: the question, answer A
    and answer B side by side, **A is better**, **B is better** or **Tie** (keys 1, 2 and 3 while
    the card has focus), and a bar of the pairs judged. After the last pair FlipTuned scores the
    evaluation and the verdict appears in the same place. While the answers are still being
    generated, the card shows that job's progress.
  - **Measure it** on the guided path is done only once the verdict is settled. Until then its button
    is **Finish judging**, which on the dashboard scrolls to the review and focuses it.
  - Web tests wait up to 5 s for the UI before failing (was 1 s): with every core busy, a Review
    test failed 1 run in 3.
  - Version note: this release is v0.5.10 because v0.5.7 already exists (the "Your model" dashboard).
- **v0.5.9** (2026-12-12): steadier end-to-end tests.
  - The full-workflow UI test sometimes timed out reaching the Preflight screen, with no config
    saved and nothing kept to show why. The browser tests now wait for each screen's heading after
    a menu click, because the previous screen can still be showing for a moment (Dataset and
    Training config both have "Name" and "Model" fields). After "Save and preflight" the test
    checks that Preflight opened.
  - If the full-workflow test fails, it keeps a screenshot, the browser console and the server
    output in its temp folder and prints where.
  - Tests only; the app itself is unchanged from v0.5.8.
- **v0.5.8** (2026-12-12): "Measure it" follows your newest model.
  - The guided path counted "Measure it" as done once any model had a verdict, so after a retrain
    the dashboard said "Your model is ready" while the new model was unmeasured. The step now looks
    at your newest finished model (the one under Your model): "Your newest model isn't measured yet"
    with **Evaluate the newest model**, or **Finish the evaluation** when one was started. The sidebar
    follows, and the Chat step opens the newest model.
- **v0.5.7** (2026-12-11): a dashboard built around your model.
  - The dashboard used to show eight equal cards (machine specs, an empty "Active job" box, a job
    log, disk use), and the model you trained showed up only as a small "verdict" badge. Now, under
    the path to a fine-tuned model, **Your model** shows your newest finished model:
    - whether fine-tuning helped, in plain words: helped, no clear difference yet, not enough
      judged yet, didn't help enough, or not measured yet;
    - the blind comparisons as a bar: fine-tuned better, tie, base model better, each with its count;
    - its best validation loss and how it moved against the run before, with a small loss chart;
    - **Chat with this model**, **Compare with the run before** and **Export or retrain**, plus the
      one next step its verdict calls for (measure it, finish judging, or see the evaluation).
  - While a job runs, a live strip shows it in plain words with a progress bar; for training it also
    shows the step, the time left and a link to the run monitor. It's gone when nothing runs.
  - Machine, backend, models, disk and recent jobs moved into one compact **This machine** strip at
    the bottom; recent jobs and disk use per folder open on demand.
  - Runs opens with two runs ticked for comparison from a `#/runs?compare=a,b` link.
- **v0.5.6** (2026-12-11): retrain on your latest data.
  - New or changed answers used to mean filling in the dataset form again, pointing the training
    config at the new dataset, then preflight and start; any slip made the new run differ from the
    old one in more than its data. Now one confirmed action rebuilds a run's dataset with exactly
    the settings it was built with, saves the run's training config pointing at it as the next
    version, runs preflight and starts training. The old run stays, so the two compare fairly.
  - **Runs → Retrain on your latest data** shows what changed since the run was trained (approved
    answers then and now, new or removed sources, answers still waiting for review). The dashboard
    shows **Your data changed since your latest model** when it did, with the same action.
  - CLI: `fliptuned retrain <run>` shows what changed; add `--yes` to retrain. API:
    `GET /api/runs/{id}/data-changes`, `POST /api/runs/{id}/retrain`.
  - Refused when nothing changed, or when the data changed again after you looked; when another job
    holds the model, nothing is built. A dataset builder update alone isn't reported as a data
    change.
- **v0.5.5** (2026-12-11): fast review.
  - **Keyboard triage** on the Review screen: `J` / `K` next and previous record, `A` approve,
    `R` reject, `P` back to pending, `X` tick, `U` undo. After every decision the next record opens
    by itself, with the keys or the buttons, so you can read and decide one after another.
  - **Undo** for every decision, single or bulk: each record goes back to the status it had (the
    last 20 decisions).
  - **Approve or reject every matching record**, on all pages, after confirming the count:
    **Approve all matching…** / **Reject all matching…** in the UI, `fliptuned review decide --set
    approved --source … --yes` on the command line (without `--yes` it only shows the counts), and
    `POST /api/records/decisions/matching`. If the records changed in the meantime, nothing is
    changed.
- **v0.5.4** (2026-12-11): a workflow sidebar replaces the row of twelve tabs.
  - The screens are grouped into the three stages of the path: **Prepare your data**, **Train**
    and **Use your model**. Each stage shows how many of its steps are done, and each step shows
    whether it's done, next or still to come, worked out from what FlipTuned holds.
  - Live badges: **N waiting** on Review when answers wait for your decision, **Running** on Run
    monitor while training runs.
  - **Evaluation** and **Chat** open on your latest fine-tuned model instead of an empty picker.
  - Each screen's title names its stage; the privacy note and the theme button sit at the bottom
    of the sidebar; on a narrow window it folds into a **Menu** button. Checked in Google Chrome in
    light and dark themes, at laptop and phone widths.
  - Fixed: record counts are no longer requested for a folder that is scanned but not yet
    ingested (the request answered 404).
  - There is no v0.5.3.
- **v0.5.2** (2026-12-11): every v0.4.0 training option has now been run with a real model on an
  NVIDIA T4 (Kaggle, synthetic fixtures only): KTO, GRPO, DoRA, rsLoRA, and task instructions with
  temperature balancing. Training, merged export, chat and evaluation passed for each; results
  are under "Results" and in `docs/training-methods.md`. `scripts/kaggle_t4_check.py` has three
  shorter checks for this: `--suite methods`, `--suite variants` and `--suite multitask`. The
  training methods guide adds DoRA's extra time and rsLoRA's larger scale at low ranks.
- **v0.5.1** (2026-12-11): a favicon for the web app (a blue "F" with a green tick), so
  browser tabs show FlipTuned and the browser no longer logs a 404 for `/favicon.ico`.
- **v0.5.0** (2026-12-11): a guided path on the dashboard.
  - **Your path to a fine-tuned model**, at the top of the dashboard: the seven steps from your
    Q&A to a model you can chat with (add your Q&A, approve answers, build a dataset, choose how
    to train, fine-tune, measure it, chat and export). Each step's state comes from what
    FlipTuned already holds, with live counts, and one button opens the next step, for example
    **Review 4 answers** or **Check and start training**.
  - Works in light and dark themes and at phone width; checked in Google Chrome.
- **v0.4.0** (2026-12-05): training options for the community, chosen on screen.
  - A **Fine-tuning technique** section on the training-config screen: method (Supervised, KTO,
    GRPO), adapter (LoRA, DoRA), rsLoRA, start from a finished run, and task balancing. Options a
    machine can't run are greyed out with the reason. The Runs screen shows each run's method.
  - DoRA on every backend; rsLoRA on Transformers + PEFT.
  - KTO: learns from answers rejected in Review, never ones with privacy findings or questions from
    the validation or test split.
  - GRPO with verifiable rewards (format, syntax, code language, no repetition, overlap with the
    approved answer, length); generated code is never run.
  - Multi-task: an instruction per category in dataset builds, used by training, evaluation, the
    chat Task picker (`chat --task`) and exports; task balancing while training; per-task check
    pass rates and word overlap in the report.
  - Unit-tested; training with these options has not been run with a real model yet.
- **v0.3.0** (2026-12-01): laptops of every kind, small datasets, and a verified NVIDIA path.
  - NVIDIA: verified on a Kaggle T4 (CUDA tests, QLoRA fine-tuning of 0.5B and 1.5B models, chat,
    merged export). GPUs without native bf16 (T4, GTX 16, RTX 20) now train in fp16 instead of
    emulated bf16; machines with several GPUs train on GPU 0 instead of failing; LoRA weights are
    kept in fp32 under fp16 mixed precision. `scripts/kaggle_t4_check.py` and `docs/kaggle.md` run
    the same check on a free Kaggle T4 with synthetic data only.
  - Datasets of 100–500 pairs: dataset size presets (70/10/20, 75/10/15, 80/10/10) with a live
    estimate of the train/valid/test counts, and `configs/dataset-small.sample.yaml`.
  - Evaluation: an evidence level, `standard` (50 test items, 20 decisive reviews) or
    `small_dataset` (20 and 10, labelled as weaker evidence in the report and the UI).
  - Chat: replies are Exact (greedy, the default, same as evaluation) or Varied (sampling with
    temperature, top-p and seed), in the UI, the CLI (`chat --sampling`) and the API. Evaluation and
    export stay greedy.
  - Docs: model recommendations per machine.
- **v0.2.1** (2026-11-18): documentation. The README, UI guide, evaluation, privacy and
  troubleshooting guides now describe the v0.2.0 changes (chat Stop and cut-off notice, new dataset
  warnings, the `max_seq_length` preflight check, the Wilson interval and word overlap, forced
  offline mode, the wider secret scan, `sources delete`, and the out-of-memory and `serve` messages).
- **v0.2.0** (2026-11-18): reliability, data-quality and evaluation improvements.
  - Chat: recovers after a failed or empty reply, never hangs on a generation error, stops
    generating when the client disconnects, refuses conversations longer than the model's context
    window, has a Stop button, says when a reply was cut off at the length limit, and announces
    streamed replies to screen readers.
  - Training: 5% learning-rate warmup on `hf_peft`; at most three checkpoints kept per run;
    out-of-memory failures get a clear message; preflight checks `max_seq_length` against the
    dataset and checks free disk space before a model download; the offline, no-token environment
    is forced for every entry point.
  - Data: questions that differ only in case or Unicode form are grouped together; a warning when one
    question has different approved answers or a category has no test examples; review decisions
    follow rows that moved in a source file; every spreadsheet formula prefix is guarded in review
    sheets; more secret formats detected (URL credentials, more token types); a broken `.xlsx` or
    duplicate column names are reported instead of aborting or silently merging.
  - Evaluation: Wilson confidence interval for the fine-tuned win rate, a token-F1 word-overlap score
    against approved answers, and a note when answers were cut off at the token limit, all in
    `report.md` and `metrics.json`.
  - CLI: `fliptuned sources list` and `fliptuned sources delete <name> --confirm <name>`; `serve`
    gives an install hint when the `web` extra is missing.
  - Tests: E2E screenshots go to a temp folder unless `FLIPTUNED_E2E_SCREENSHOTS=1`.
- **v0.1.0** (2026-10-31): first release. Data ingestion with quality and secret checks, review,
  grouped dataset builds, LoRA training (`hf_peft` on CPU/CUDA, `mlx` on Apple Silicon), blind
  evaluation with a verdict, chat and export, the CLI and the local web UI.
