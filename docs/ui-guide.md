# Web UI guide

Start the app with `uv run fliptuned serve` (add `--home ./.dev-home` for the synthetic fixtures).
It opens `http://127.0.0.1:8765/#token=…` in your browser. Only this computer can reach it, and
the token in the link changes every launch: if the page says it needs the token, open the link the
command printed again.

The UI needs a build first: `npm --prefix web ci && npm --prefix web run build`. Without one, `serve`
shows a placeholder page.

The screens (screenshots from the end-to-end tests are in `docs/screenshots/`). Every
step of the workflow can be done here without the CLI.

## Navigation

The sidebar on the left lists the screens in the order you use them, in three stages: **Prepare
your data** (Data sources, Review, Dataset), **Train** (Models, Training config, Preflight, Run
monitor) and **Use your model** (Evaluation, Chat, Runs). Each stage shows how many of its steps are
done (for example `2/3`), and each step shows its state: a green tick when done, a blue ring and
**Next** for the next step, an empty circle for later. Two live badges show what needs you:
**N waiting** on Review when answers are waiting for your decision, and **Running** on Run monitor
while training runs. **Evaluation** and **Chat** open on your latest fine-tuned model, so you don't
have to pick it again. Every screen's title says which stage it belongs to. On a narrow window the
sidebar folds into **Menu** at the top.

## Dashboard

- **Your path to a fine-tuned model** (at the top): the seven steps from your Q&A to a model you
  can chat with: add your Q&A, approve answers, build a dataset, choose how to train, fine-tune,
  measure it, chat and export. Each step shows whether it's done, worked out from what FlipTuned
  already holds, with a short count such as "120 approved answers · 4 waiting". One button takes you
  to the next step, for example **Review 4 answers** or **Check and start training** (which opens
  Preflight for your latest config). When every step is done, the button opens Chat.
  **Measure it** counts your newest model (the one under Your model): after a retrain it is the
  next step again, with **Evaluate the newest model**, even if an earlier model has a verdict. It
  is done only when the verdict is settled: while test answers are still unjudged, the button is
  **Finish judging**, and on the dashboard it takes you straight to the blind review in Your model
  (keys 1, 2 and 3 work at once).
- **Your data changed since your latest model** (only when it did): after you approve, reject or
  add answers, it says what changed since your latest finished run was trained (for example "134
  approved answers now, 120 when this run was trained (+14)") and offers **Retrain on your latest
  data…** (see Runs). It doesn't appear while a run is training.
- **Active job** (only while a job runs): what it is doing in plain words ("Training", "Building a
  dataset", …), a progress bar, and for training the step, the time left and **Open the run
  monitor**.
- **Your model:** your newest finished model (archived runs are skipped), with **Chat with this
  model**, **Compare with the run before** (opens Runs with both ticked) and **Export or retrain**.
  - *Judge the answers* (while the newest model's evaluation still needs judging): the blind review
    happens right in this card. You see the question (and, on demand, the approved answer), answer A
    and answer B side by side, and choose **A is better**, **B is better** or **Tie**; keys 1, 2
    and 3 do the same while the card has focus. A bar counts the pairs judged; your choices are saved
    as you go, so you can leave and come back. After the last pair FlipTuned scores the evaluation
    and the card shows the verdict. While the answers are still being generated, the card shows that
    job's progress instead. **Open the full review** goes to Evaluation (to go back to a pair, or to
    use the review sheet).
  - *Did fine-tuning help?* The latest verdict in plain words: **Fine-tuning helped**, **No clear
    difference yet**, **Not enough judged yet**, **Fine-tuning didn't help enough**, or **Not
    measured yet**. When pairs were judged, a bar splits them into fine-tuned better / tie / base
    model better, each with its count. One button leads to the next step: measure it, finish
    judging, or see the evaluation.
  - *Best validation loss* with its step and how it moved against the run before, a small train and
    validation loss chart, the number of updates, peak memory and exports.
- **Training runs:** the latest runs with their status, best validation loss, latest verdict and
  number of exports, each linking to its run monitor, plus a link to all runs.
- **Data:** data sources and datasets. **Training configs:** the latest saved configs, each with a
  link to its preflight.
- **This machine** (at the bottom): system, memory, accelerator, which backend Auto picks and why,
  how many models fit here, and disk used. **Recent jobs** (with the job holding the model) and
  **Disk use by folder** open on demand.

## Data sources

1. **Allowed folders.** Add the folder that holds your Q&A files (its full path). FlipTuned reads
   data only from allowed folders and from files you upload. The app home itself can't be added.
2. **Browse** to a folder and press **Scan this folder**. Or **upload** CSV, XLSX, JSONL, Markdown or TXT
   files: they're copied into the app home and scanned.
3. The **scan** shows:
   - file counts by type;
   - files FlipTuned won't read;
   - encoding problems;
   - for every CSV file, XLSX sheet or JSONL file with its own keys, a column mapping filled in
     with FlipTuned's suggestion (for JSONL, the keys of the first line are the columns);
   - files read without a mapping: Markdown and TXT with `Q:` / `A:`, and JSONL chat files (a
     `messages` list with one user and one assistant message per line).

   Question and answer are required. Every other field is optional, with an explanation under it.
4. **Ingest.** The progress bar follows the job. You can leave the page; the latest ingest is shown
   when you come back. When it finishes you see records by status, quality flags, privacy findings
   and exclusions.

## Review

- **Filter** by status, data source, flag (for example `exact_duplicate`), category, or duplicates:
  the same question, or a reworded copy (worded almost the same, or one template with a word
  changed). A record in a cluster says which kind it is; **Show only this cluster** lists just
  its members, **Show all again** goes back. Reject copies that add nothing; the dataset build
  keeps the rest in one split either way.
- **Read a record:** select it to see its question and answer. Code blocks are shown exactly as
  stored, with their language.
- **Privacy findings** show only the type and length of what was found, never the value.
- **Single decisions:** Approve, Reject or Back to pending. The next record then opens by itself,
  so you can read and decide one after another.
- **Keyboard:** `J` / `K` open the next / previous record, `A` approves, `R` rejects, `P` moves it
  back to pending, `X` ticks it, and `U` undoes the last decision. Keys typed into a filter field
  stay text.
- **Undo:** every decision, single or bulk, can be undone with **Undo** (or `U`): each record goes
  back to the status it had. The last 20 decisions can be undone, newest first.
- **Bulk decisions:** tick records, or "Select all on this page", then Approve or Reject.
- **Every matching record:** **Approve all matching…** or **Reject all matching…** decides every
  record that matches the filters, on every page, after you confirm the count. If the records
  changed in the meantime, nothing is changed and you're asked to check again.
- Quarantined records and text blocks can't be approved; bulk decisions skip them.

## Dataset

**Build a dataset:**
- **Name.**
- **Model:** the model you'll train. Its tokenizer measures sequence lengths, and only models
  whose template test passed are listed.
- **Sources:** none selected means all of them.
- **Dataset size:** fills the split shares for your amount of data: Small (100–250 pairs,
  70 / 10 / 20), Medium (250–500 pairs, 75 / 10 / 15) or Large (500+ pairs, 80 / 10 / 10, the
  default). Editing a share switches it to Custom. Below the split the page estimates how many
  train, valid and test examples your approved records give, and warns when the test set will be
  under 50 (the standard evidence level's minimum).
- **Split shares, seed and maximum sequence length:** each field has a hint and is checked before
  anything is sent.
- **Download the tokenizer:** tick this if the model's tokenizer isn't on this computer yet.

- **Several tasks and KTO** (optional, collapsed): task instructions, one per line as
  `category: instruction`, put before the questions of that category; and "Also write rejected
  answers as undesirable examples (for KTO training)". Evaluations you have judged with at least
  one loss are listed below it: tick one to use the fine-tuned answers that lost as undesirable
  examples too (their questions move to train). None of these is sent unless you use it, so a plain
  build keeps its dataset ID.

After the build:
- **Warnings:** for example a small test set, one group dominating a split, the same question
  with different approved answers, or a category with no test examples.
- **Statistics:** records considered and included, duplicates removed, reworded-copy pairs (kept
  in one group; `near_duplicates.json` lists them), the largest group, and per
  split the target vs actual share, examples, groups and token-length percentiles.
- **Exclusions,** with their reasons.
- **Check files** verifies the dataset on disk.

## Models

One card per catalog model:
- parameters, license, model card address;
- **backends here:** the backends this machine has that the model has a version for;
- **memory on this machine:** `fits`, `tight`, `won't fit` or `unknown`, from the catalog's
  estimate of peak training memory against this machine's memory (free VRAM, unified memory or RAM,
  minus room for the OS). It's always an estimate, never a measurement;
- download size and whether it's downloaded. **Download** runs as a job with progress; you can
  leave the page, and the latest download is shown when you come back;
- whether its chat template passed the prefix test (only those can be trained).

Tiny test-only models appear only with developer mode on (`dev_mode` in the settings).

## Training config

- **Saved configs:** every config with its latest version. **Edit** loads it into the form (saving
  a change makes the next version; old versions stay, and every run records the one it used).
  **Duplicate** copies it under a new name. **Preflight** checks it.
- **Beginner view** (what you see first): name, model, dataset (the most recent one if you don't
  pick), preset (quick / standard / thorough) and max epochs. Under them, the backend Auto picks on
  this machine, and why.
- **Fine-tuning technique** (also in the beginner view; see `docs/training-methods.md`):
  - **Method:** Supervised (SFT, the default), KTO or GRPO, each with what it needs. Picking KTO
    sets the batch size to 2 if you haven't set one.
  - **Adapter:** LoRA or DoRA.
  - **Rank-stabilized scaling (rsLoRA).**
  - **Start from:** the base model, or a finished run of the same model (Transformers + PEFT).
  - **Balance tasks:** repeat examples of smaller categories.

  On Apple Silicon (MLX), KTO, GRPO, rsLoRA and Start from are greyed out with the reason.
  KTO's and GRPO's own settings (beta, generations, reward weights…) appear under Advanced
  settings only when that method is chosen.
- **Advanced settings** (collapsed): backend and device, and precision, listing only what this
  machine has (and why the others aren't available), then every training, LoRA and prompt setting.
  Each field shows its explanation and the value it gets from the preset or default. Leave a field
  empty to keep that value, or type your own: it's checked as you type, marked "changed", and
  **Reset** puts it back.
- Only the fields you change are saved, so the preset keeps deciding everything else.
- **Save and preflight** saves, then opens Preflight for that version.

## Preflight

- Pick a saved config and a version (latest by default), and whether model files may be
  downloaded.
- Every check shows **pass**, **warn** or **fail**, its message and what to do: dataset, system
  prompt, model, backend, memory (estimate), CPU size limit, model files, disk, the chat-template
  test on real training examples, whether every example fits `max_seq_length`, the update count
  and the CPU time estimate.
- **Start training** stays disabled while any check fails; the server refuses too. Training runs as
  a background job, and the run monitor opens for it.
- If another job is using the model (training, evaluation, chat or merge), a notice at the top
  names it, links to it when it's a training run, and **Start training** stays disabled until it
  finishes. One model job runs at a time.
- **When training finishes, generate the evaluation answers too:** tick it before you start, and
  the evaluation job (base and fine-tuned answers to the test set and the regression prompts)
  starts by itself once training succeeds, so blind review is ready when you come back. It doesn't
  start if training fails or is cancelled; Measure it shows the evaluation as usual.

## Run monitor

- Pick a run (newest first; the running one is chosen when you open the screen). The run is in the
  address, so reloading the page shows the same run.
- **Status** in plain words for every state: queued, running, succeeded, failed (with the error and
  what to do), cancelled and interrupted (the process ended unexpectedly, e.g. the computer slept).
- **Step**, epoch, **time left** (counting down from the last report), the **best checkpoint**, and
  **peak memory** for the run's device: VRAM on NVIDIA, unified memory on Apple Silicon, RAM on the
  CPU, out of the machine's total.
- **Loss chart:** train and validation loss by optimizer update; a dashed line marks the best
  checkpoint (the lowest validation loss, "best so far" while training). The numbers are under
  "Loss values". Falling loss alone doesn't show the model got better; the evaluation does.
- **Warnings** from preflight and from the job (for example no keep-awake on this system).
- **Log:** status changes, losses and warnings as they happen ("● Live"). If the connection drops
  it says "Reconnecting…" and continues where it stopped. The log holds metrics and messages only,
  never record text.
- **Cancel** stops at the next step and saves a checkpoint (it is force-stopped if it doesn't stop
  within a minute). **Resume** continues an interrupted, failed or cancelled run from its last
  checkpoint; it is disabled, with the reason, when there is no checkpoint or another job is using
  the model. **Attempts** lists the first start and every resume.
- Training keeps going if you close the page or the browser, or restart `fliptuned serve`; open
  the new link and the run monitor shows it live again.

## Evaluation

- Pick a finished run (or follow "evaluate the run" from the run monitor). Its evaluations are
  listed with their status, verdict and how many pairs you have reviewed.
- **Start an evaluation:** both the base model and the fine-tuned model answer every held-out test
  question and about 20 general coding prompts, through the run's backend, with the same system
  prompt and greedy decoding. It runs as a background job under the model lock. "Only the first N
  test items" makes a quick check. **Evidence level:** Standard (50 test items, 20 decisive
  reviews) or Small dataset (20 and 10, for 100–250 pairs; weaker evidence). Fewer items than the
  level needs give "inconclusive". **Your own test questions** (optional): questions you write,
  separated by a line holding only `---`. Both models answer them and they count toward the
  verdict; a question already in your dataset is refused, with its number. **Compare with the base
  model given a system prompt I write:** the base model answers with your prompt, the fine-tuned
  model with its training prompt, so the verdict says whether fine-tuning beat prompting.
- **Blind review:** one pair at a time: the question, the approved answer (folded away), Answer A
  and Answer B, in random order. Press **1** (A is better), **2** (B is better) or **3** (tie), or use
  the buttons; "Previous pair" and "Next pair" let you revisit one. Judgements are saved as you go,
  so you can stop and come back. The page is never told which model wrote A or B. The last few
  pairs repeat earlier ones with A and B swapped, unmarked: the results say how consistently you
  judged them, and only your first judgement counts.
- **Or review in a spreadsheet:** fill in the evaluation's `review_sheet.csv` and upload it; it's
  scored the same way.
- **Results:** the verdict (accepted, rejected or inconclusive), its evidence level and why, every criterion with its
  value, the threshold and whether it was met, wins/losses/ties, the sign test, the automatic-check
  and general-coding pass rates for both models, regressions, results by category, the test-set
  size, a "More evidence" line when only the amount of evidence stands in the way (how many pairs
  with a winner, and test items, would likely give a clear result), any note that test results influenced earlier data changes, and the limitations.
- **Per task:** `report.md` adds a table of each task's automatic-check pass rates and word overlap
  when the test set has more than one category.

## Chat

- A permanent banner: **model weights only — no document retrieval**. Answers come from the model
  alone, and nothing you type is logged or saved.
- Pick a finished run and the fine-tuned model (base + adapter) or the base model alone, then
  **Load the model and chat**. Replies stream in; Enter sends, Shift+Enter adds a line. **Stop**
  ends a reply early and keeps what arrived. If a reply fails, your message goes back into the
  box to send again; if it hit the length limit, the page says it was cut off.
- **Replies:** Exact (greedy, the default) gives the same reply each time, like the evaluation.
  Varied (sampling) gives different replies, with Temperature (0–2, higher varies more) and Top-p
  (0–1); the page reminds you that varied replies differ from what the evaluation measured. The
  choice applies to each message you send. On the CLI: `chat --sampling --temperature 0.7
  --top-p 0.9 --seed 1`.
- **Task** (only for runs trained with task instructions): puts the chosen task's instruction
  before each message, exactly as in training. On the CLI: `chat --task <category>`.
- The model is released after the idle timeout (Settings) without a message; the page says so, and
  you load it again to continue (the conversation starts over). **Close and release the model**
  frees it at once; closing the tab does too. If another job holds the model, the screen names it,
  and offers to release it when it's an earlier chat.

## Runs

- **History** of training runs with filters (status, model, run ID or config name) and an option to
  show archived runs, with the training method (SFT, KTO or GRPO), the best validation loss and
  latest verdict.
- **Compare:** tick two runs to see their metrics and verdicts side by side and every setting that
  differs in their effective configs (with a note if they used different datasets).
- Open a run for its **artifacts** (the run folder's files with sizes; text files such as
  `metadata.json`, `report.md` and `review_sheet.csv` can be downloaded), links to its monitor,
  evaluation and chat, **Retrain on your latest data** (below), **export** (the adapter, a merged standalone model as a job with a 5-prompt
  check, or **Export for Ollama**: the merged model as one GGUF file, 16-bit or 8-bit, with an Ollama
  Modelfile; the finished export shows the `ollama create` command with a **Copy the command**
  button, then `ollama run`), **archive** (hides the run and keeps everything; **Restore** brings it back) and
  **Delete permanently**, which asks you to type the run ID and removes the run's adapter,
  checkpoints, evaluations with their judgements, exports in the run folder and job logs.
- **Retrain on your latest data:** what changed since the run was trained (approved answers then and
  now, the examples it trained on, new or removed sources, answers still waiting for review, with a
  link to Review). **Retrain on your latest data…** asks you to confirm, then rebuilds the run's
  dataset with exactly the settings it was built with, saves the run's training config pointing at
  the new dataset as its next version, runs the preflight checks and starts training; the run
  monitor opens for the new run. The old run stays, so you can compare the two. It's disabled, with
  the reason, when nothing changed or the run is still training. A failed preflight check or another
  job using the model is shown in place; when the model is busy, nothing is built.

## Settings

- **Allowed folders** (add or remove) and the **app home** (read-only; set with `--home` or
  `FLIPTUNED_HOME`).
- **Options:** chat idle timeout, largest upload, the **port** `fliptuned serve` tries first (from the
  next launch; `--port` overrides it) and developer mode (shows tiny test-only models).
- **This machine:** the doctor report (system, Python, CPU, memory, accelerator, the backend in use
  and why, every backend with whether it's available here, warnings, packages, disks and caches)
  and **install suggestions**: the exact `uv sync` command for this machine and what installing
  more would unlock.

## Everywhere

- **Errors** say what went wrong, then what to do; technical details are behind "Details".
- **Keyboard:** everything works with the keyboard. "Skip to content" is the first Tab stop.
- **Themes:** light and dark (the button at the bottom of the sidebar; the first visit follows your
  OS setting).
- **Paths** are shown the way your OS writes them.
