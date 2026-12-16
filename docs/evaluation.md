# Evaluation

How FlipTuned decides whether fine-tuning helped (SPEC §12). Code: `src/fliptuned/evaluation/`
(checks, blinding, sign test, verdict, metrics, report) and `src/fliptuned/services/evaluation.py`.

## What runs

`fliptuned evaluate --run <run_id>` starts an `evaluate` job. It holds the model lock, so no other
model-loading job can run at the same time. It keeps the machine awake while it runs.

1. **Base model**, through the run's backend, device and precision, answers every test item. If a
   baseline with exactly the same dataset, model revision, backend, device, precision, generation
   settings and `--limit` already exists, its answers are reused. Otherwise they are generated and
   saved as a new baseline, so the next evaluation can reuse them.
2. The base model also answers the **general-regression set**: 20 bundled synthetic coding prompts
   (`src/fliptuned/evaluation/regression_set.yaml`) across Python, JavaScript, TypeScript, SQL,
   Bash, JSON, Go, Rust, Java and one no-code question.
3. The base model is released, and the **fine-tuned model** (the base model plus the run's best
   adapter) answers both sets.
4. Both models get the run's system prompt, byte for byte, and greedy decoding. Nothing else goes
   into a prompt.
5. Every answer gets the deterministic checks, and every test item gets a hidden A/B order.
6. A first scoring runs. With no reviews yet, the verdict is `inconclusive`.

Cancel works like any job (`fliptuned jobs cancel <job_id>`). The evaluation is then marked
`cancelled`, and any baseline it already finished is kept.

`--limit N` evaluates only the first N test items. Use it for a quick look only: the report says the
set was cut short, and a verdict you rely on needs the full test set.

## Deterministic checks (no code is run)

| Check | Applies when | Passes when |
|---|---|---|
| `non_empty` | always | the answer has non-whitespace text |
| `not_truncated` | always | generation stopped before the token limit |
| `no_repetition` | always | no line makes up most of an answer of 8+ lines, and the answer doesn't end by repeating a short phrase 6+ times |
| `has_code_block` | the reference answer (test set) or the item (regression set) has code | the answer has a fenced code block |
| `code_language` | as above, and the language is known | a code block carries that language tag (aliases such as `py` → `python` are normalised) |
| `fences_closed` | the answer has a code block | every block is closed |
| `syntax` | the answer has a Python or JSON block | every such block parses (`ast.parse`, `json.loads`); other languages aren't checked |
| `required_patterns` / `forbidden_patterns` | regression-set items that list them | case-insensitive regexes, searched in the code blocks when code is expected, otherwise in the whole answer |

An item **passes** when every check that applies to it passes. The pass rate is the share of
passing items. The verdict compares the base and fine-tuned pass rates, separately for the test set
and for the regression set.

## Blind review

For each test item, a seeded coin flip (`review_seed` + evaluation ID + item ID) decides which
model's answer is shown as **A**. The mapping is stored only in the registry (`eval_items.a_model`).
The review sheet and the review payloads (`review_queue`, used by the UI later) contain A and B,
the question and the approved reference answer, and nothing that identifies the models. The
mapping is read back only when scoring.

There are two ways to give judgements. Both use one judgement service and store judgements in the
registry, and a later judgement for an item replaces an earlier one:

- **Review sheet.** Fill the `judgement` column of `review_sheet.csv` (in the evaluation folder) with
  `A`, `B` or `tie`. `1`, `2` and `3` also work. Then run
  `fliptuned evaluate --run <run_id> --score <sheet>`. Only `evaluation_id`, `item_id` and
  `judgement` are read. Blank rows count as not reviewed yet. Invalid words and unknown items are
  reported by spreadsheet row. Cells that start with `=`, `+` or `@` get a leading `'`, so
  spreadsheet apps don't run them as formulas.
- **One pair at a time** (the UI). It always shows the next unreviewed pair, so you can
  stop and come back later.

**Fine-tuning vs a well-prompted base model.** The standard comparison gives both models the
training system prompt. That shows whether fine-tuning changed the model, not whether you needed
it: a base model told your conventions might do as well. Set `base_system_prompt` in the evaluate
config (or tick "Compare with the base model given a system prompt I write" on the Evaluation
screen) and the base model answers the test items and extra questions with that prompt, while the
fine-tuned model keeps the training prompt. Then:

- an accepted verdict means fine-tuning beat that prompt on these questions; a rejected or
  inconclusive one means the prompt may be enough;
- the general coding prompts keep the training prompt on both sides, because they measure
  whether fine-tuning made the model worse at general coding;
- the base answers are cached in a baseline of their own (the prompt's SHA-256 is part of its
  key), so the standard baseline is untouched;
- `metadata.json` records `base_prompt: custom` and both prompts' SHA-256; the prompt text itself
  stays in the evaluation's config, not in the report.

**Your own test questions.** At 100–500 pairs the test split is small. `extra_questions` in the
evaluate config (or the "Your own test questions" box on the Evaluation screen, questions separated
by a line holding only `---`) adds questions you write, without answers, up to 500. Both models
answer them with the same system prompt and greedy decoding; they join the blind review and the
verdict as test items in category `extra`, after the test split's items. Because they have no
approved answer:

- the review shows no reference; you judge on what you know;
- only the automatic checks that need no reference apply (not empty, not cut off, not looping,
  closed code fences and Python/JSON syntax of any code block); "has a code block" and "code
  language" are left out;
- word overlap leaves them out;
- they never become KTO examples (`kto_undesirable_from_evaluations` skips them: there's no
  dataset record to attach them to);
- their base answers aren't stored in the reusable baseline, so they're generated every time.

Before the evaluation starts, each one is compared with every dataset question (train, validation
and test) and with the other extra questions, using the near-duplicate match from dataset building
(the dataset's threshold, or 0.65 if it switched the check off). A match is refused with its
number: a question the model trained on would make its answers look better than they are, and a
repeated one would count twice. `--limit` cuts only the test split's items.

**Judging consistency.** Blind review is only as good as the judging. By default 3 pairs (at most
a fifth of the test items; `consistency_repeats`, 0 turns it off) are shown a second time at the
end of the review, with A and B swapped and nothing marking them as repeats. They're chosen with
the review seed, so the same evaluation repeats the same pairs. Only your first judgement of a
pair counts for the verdict, its categories and the KTO losses; the repeats only feed a
"Judging consistency" line: how many of them got the same result (same winner, or tie both
times). A changed result usually means a close pair. In the review sheet the repeats are the last
rows, with item IDs `rp_<original item ID>`; their question is visibly the same, so the check is
weaker there than in the UI, where pairs come one at a time.

`results.jsonl` in the evaluation folder is *not* blind: it lists each model's answers by name.
Review from the sheet or the UI, not from that file.

## Verdict (SPEC §12.3)

Applied in order, with the limits from the evaluate config (`configs/evaluate.sample.yaml` holds
the defaults):

1. **inconclusive** if there are fewer than `min_test_items` test items, review coverage is below
   `min_review_coverage`, or fewer than `min_non_tied_pairs` reviews picked a winner;
2. **rejected** if any of these holds:
   - the fine-tuned model doesn't win more pairs than it loses;
   - the exact two-sided sign-test p-value is ≥ `sign_test_alpha`;
   - in any category with at least 5 reviewed items, (losses − wins) / reviewed items is above
     `max_category_net_loss_share`;
   - the test-set pass rate drops by more than `max_deterministic_drop_pts`;
   - the regression-set pass rate drops by more than `max_regression_set_drop_pts`;
3. **accepted** otherwise.

The **sign test** treats each non-tied pair as a coin flip under the null hypothesis:
p = min(1, 2 · P(X ≤ min(wins, losses))) with X ~ Binomial(wins + losses, ½), computed with exact
integers. Ties are left out.

The report also shows the fine-tuned model's **share of non-tied pairs** with a 95% Wilson
interval, so you can see how large the difference is, not only whether it is significant.
50% means no difference. The interval is information only; it is not a verdict criterion.

**How much more evidence.** When the verdict isn't `accepted`, the fine-tuned model is ahead, and
only the amount of evidence stands in the way (too few test items, unreviewed pairs, too few
pairs with a winner, or a sign test that isn't clear yet), the result adds a "More evidence" line.
It estimates the fine-tuned model's share of pairs with a winner as (wins + 1) / (decided + 2),
so 3 wins out of 3 isn't read as "always wins", and gives:

- the fewest pairs with a winner for an 80% chance that the exact sign test comes out below
  alpha in the fine-tuned model's favour, if it keeps winning at that rate (exact binomial sums,
  at least `min_non_tied_pairs`);
- the test items that would take at the share of ties so far (at least `min_test_items`).

Above 1000 pairs it says the lead is too small to confirm. It's a planning estimate from the
reviews so far, not a criterion; "rough" is added below 10 decided pairs. Rejections that more
items can't fix (a category losing badly, dropping checks or general coding) get no hint. To get
more test items, give the test split a larger share when you build the dataset.

**Word overlap.** `report.md` and `metrics.json` (`reference_overlap`) give the mean token F1
between each model's answers and the approved answers. It measures similarity of wording, not
correctness, and never affects the verdict.

Every criterion is evaluated and reported, including those that didn't decide the verdict.
Falling training loss never counts as success.

### Evidence levels

With 100–250 approved pairs the test set holds 20–50 items, so the standard thresholds can't be
met. You choose how much evidence a verdict needs (`evidence_level` in the evaluate config, or
**Evidence level** on the Evaluation screen):

| Level | `min_test_items` | `min_non_tied_pairs` | Use for |
|---|---|---|---|
| `standard` (default) | 50 | 20 | 500+ pairs, or a test share that gives 50+ items |
| `small_dataset` | 20 | 10 | 100–250 pairs; **weaker evidence** |
| `custom` | your `acceptance` values | your `acceptance` values | your own thresholds |

Every other criterion is the same at each level. The sign-test alpha stays 0.05, so with 10
decisive reviews the fine-tuned model still needs at least 9 wins. `report.md`, `metrics.json`,
`verdict.json` and the Results screen show the level. For anything but `standard`, the report adds
that the verdict is weaker evidence. A config without `evidence_level` (from before levels
existed) is `custom` when its thresholds differ from the standard ones, otherwise `standard`.

### Per task

When the test set has more than one category, `report.md` adds "Per task: automatic checks and
word overlap": each task's pass rate for both models and their word overlap with the approved
answers. `metrics.json` holds the same figures as `per_category_checks`. This is information
only; the verdict's per-category rule (blind review) is unchanged.

## Re-using a test set

If any test items were already in an earlier evaluation, the report and the verdict say how many
items were shared, and with which evaluations. If anything (data, review decisions, settings) was
changed after looking at those earlier results, the new evaluation is not independent evidence. The
test set should never be used to repair data or tune settings.

## Artifacts

`<app_home>/runs/<run_id>/evaluation/<eval_id>/`:

| File | Contents |
|---|---|
| `results.jsonl` | per item: question, reference, both answers, token counts, finish reason, check results (holds content; stays local) |
| `metadata.json` | model repo, revision and template checksum, adapter, backend, device, precision, package versions, generation settings, baseline used, config |
| `review_sheet.csv` | the blind A/B sheet |
| `metrics.json` | counts, pass rates per check, per category results, regressions (item IDs), generation stats, prior exposure, word overlap with the approved answers |
| `verdict.json` | verdict, reasons, every criterion with value and limit, inputs, limitations |
| `report.md` | all of the above, readable; statistics, item IDs and category labels only |

Scoring again (for example after more reviews) rewrites `metrics.json`, `verdict.json` and
`report.md`.

## Limits of this evaluation

- A test set of fewer than 50 items can't give a verdict with the default criteria (the fixtures
  have 14–15).
- Checks look at an answer's shape. Correctness comes from your blind review.
- Generated code is never run in v1 (sandboxed execution is planned for v2).
