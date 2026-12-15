// The dashboard's "Your model" spotlight: which run to show, and what its verdict means in plain words.
import type { Schemas } from "../api/client";
import { routeHref } from "./route";

type Run = Schemas["RunSummary"];

export type Tone = "good" | "warn" | "bad" | "none";

export interface VerdictView {
  tone: Tone;
  headline: string;
  detail: string;
  action: { label: string; href: string };
  /** Blind comparisons to draw as a bar, when any were judged. */
  split: { wins: number; ties: number; losses: number } | null;
}

/** The newest finished model (not archived) and the finished one before it, if any. */
export function pickSpotlight(runs: Run[]): { run: Run | null; previous: Run | null } {
  const done = runs.filter((r) => r.status === "succeeded" && !r.archived);
  return { run: done[0] ?? null, previous: done[1] ?? null };
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** A verdict to rely on: accepted or rejected, or inconclusive with every test answer judged. */
export function isSettled(v: Run["verdict"]): boolean {
  if (!v) return false;
  if (v.verdict !== "inconclusive") return true;
  const judged = v.judged ?? (v.wins ?? 0) + (v.losses ?? 0) + (v.ties ?? 0);
  return judged >= (v.test_items ?? judged);
}

/** The model has an evaluation still to judge (or whose answers are being written): judge it on the dashboard. */
export function needsJudging(run: Run): boolean {
  return run.verdict ? !isSettled(run.verdict) : run.evaluations > 0;
}

export function verdictView(run: Run): VerdictView {
  const evaluation = (evalId?: string) => routeHref("/evaluation", { run: run.id, eval: evalId });
  const v = run.verdict;
  if (!v) {
    if (run.evaluations > 0) {
      return {
        tone: "none",
        headline: "Being measured",
        detail: "An evaluation of this model was started but not scored yet. Finish judging the blind pairs, then score it.",
        action: { label: "Continue the evaluation", href: evaluation() },
        split: null,
      };
    }
    return {
      tone: "none",
      headline: "Not measured yet",
      detail:
        "You don't know yet whether fine-tuning helped. A blind side-by-side review against the base model tells you, on test questions the model never saw.",
      action: { label: "Measure it", href: evaluation() },
      split: null,
    };
  }
  const wins = v.wins ?? 0;
  const losses = v.losses ?? 0;
  const ties = v.ties ?? 0;
  const judged = v.judged ?? wins + losses + ties;
  const total = v.test_items ?? judged;
  const split = judged > 0 ? { wins, ties, losses } : null;
  const record = `It won ${wins}, lost ${losses} and tied ${ties} of ${plural(judged, "blind comparison")} with the base model.`;
  const open = evaluation(v.evaluation_id);
  if (v.verdict === "accepted") {
    return { tone: "good", headline: "Fine-tuning helped", detail: record, action: { label: "Chat with it", href: routeHref("/chat", { run: run.id }) }, split };
  }
  if (v.verdict === "rejected") {
    return {
      tone: "bad",
      headline: "Fine-tuning didn't help enough",
      detail: `${record} Look at the answers it lost, add or fix data, then retrain.`,
      action: { label: "See what it lost", href: open },
      split,
    };
  }
  if (!isSettled(v)) {
    return {
      tone: "warn",
      headline: "Not enough judged yet",
      detail: `${judged} of ${plural(total, "test answer")} judged so far. Judge the rest to get a verdict.`,
      action: { label: "Finish judging", href: open },
      split,
    };
  }
  return {
    tone: "warn",
    headline: "No clear difference yet",
    detail: `${record} That's too close to call; more test questions or more training data would settle it.`,
    action: { label: "See the evaluation", href: open },
    split,
  };
}

/** How the best validation loss moved against the run before (lower is better). */
export function lossChange(run: Run, previous: Run | null): { text: string; better: boolean | null } | null {
  if (run.best_eval_loss == null || previous?.best_eval_loss == null) return null;
  const delta = run.best_eval_loss - previous.best_eval_loss;
  const size = Math.abs(delta);
  const shown = size >= 0.01 ? size.toFixed(2) : size >= 0.0001 ? size.toFixed(4) : null;
  if (!shown) return { text: "Same as the run before", better: null };
  return { text: `${shown} ${delta < 0 ? "lower" : "higher"} than the run before`, better: delta < 0 };
}

const JOB_WORDS: Record<string, string> = {
  ingest: "Ingesting your data",
  build_dataset: "Building a dataset",
  model_download: "Downloading a model",
  train: "Training",
  evaluate: "Generating evaluation answers",
  merge_export: "Exporting a model",
  chat_session: "Chat session",
  selftest: "Running the self-test",
};

export function jobWords(type: string): string {
  return JOB_WORDS[type] ?? type;
}

/** "today 04:57", "yesterday 18:20", "Oct 31, 04:57". */
export function whenWords(iso: string, now: Date = new Date()): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((day(now) - day(d)) / 86_400_000);
  if (days === 0) return `today ${time}`;
  if (days === 1) return `yesterday ${time}`;
  return `${d.toLocaleDateString([], { month: "short", day: "numeric", year: d.getFullYear() === now.getFullYear() ? undefined : "numeric" })}, ${time}`;
}
