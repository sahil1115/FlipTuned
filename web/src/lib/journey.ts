// The path from raw Q&A to a fine-tuned model, worked out from what the registry holds. Each step
// is done, the next one to do, or later; the dashboard shows them and one "next" action.
import { routeHref } from "./route";

export interface JourneyFacts {
  sources: number;
  approved: number;
  pending: number;
  datasets: number;
  configs: number;
  latestConfig: { name: string; version: number } | null;
  succeededRun: string | null; // the newest succeeded run that isn't archived: "your model"
  /** How far that newest model got with its evaluation: scored (a verdict), started, or none. */
  latestEvaluation: "scored" | "started" | "none";
  measuredBefore: boolean; // an older model has a verdict (the newest one may not, e.g. after a retrain)
  exported: boolean;
}

export type StepState = "done" | "next" | "later";

export interface JourneyStep {
  id: string;
  title: string;
  detail: string;
  state: StepState;
  href: string;
  action: string; // the button text when this is the next step
}

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function journeySteps(f: JourneyFacts): JourneyStep[] {
  const configHref = f.latestConfig
    ? routeHref("/preflight", { config: f.latestConfig.name, version: f.latestConfig.version })
    : routeHref("/config");
  const steps: Omit<JourneyStep, "state">[] = [
    {
      id: "sources",
      title: "Add your Q&A",
      detail: f.sources ? `${plural(f.sources, "data source")} ingested` : "Point FlipTuned at a folder or upload CSV, XLSX or Markdown files",
      href: routeHref("/sources"),
      action: "Add your Q&A files",
    },
    {
      id: "review",
      title: "Approve answers",
      detail: f.approved
        ? `${plural(f.approved, "approved answer")}${f.pending ? ` · ${f.pending} waiting` : ""}`
        : f.pending
          ? `${f.pending} waiting for your review`
          : "Only answers you approve are trained on",
      href: routeHref("/review"),
      action: f.pending ? `Review ${plural(f.pending, "answer")}` : "Review your answers",
    },
    {
      id: "dataset",
      title: "Build a dataset",
      detail: f.datasets ? `${plural(f.datasets, "dataset")} built` : "Split into train, validation and a held-out test set",
      href: routeHref("/dataset"),
      action: "Build the dataset",
    },
    {
      id: "config",
      title: "Choose how to train",
      detail: f.configs ? `${plural(f.configs, "training config")} saved` : "Pick a model and a fine-tuning technique",
      href: routeHref("/config"),
      action: "Set up training",
    },
    {
      id: "train",
      title: "Fine-tune",
      detail: f.succeededRun ? "A fine-tuned model is ready" : "Preflight checks, then LoRA training on this machine",
      href: configHref,
      action: "Check and start training",
    },
    {
      id: "evaluate",
      title: "Measure it",
      detail:
        f.latestEvaluation === "scored"
          ? "Blind review done; verdict recorded"
          : f.latestEvaluation === "started"
            ? "Evaluation started; finish judging the blind pairs"
            : f.measuredBefore
              ? "Your newest model isn't measured yet"
              : "Compare against the base model, blind",
      href: routeHref("/evaluation", { run: f.succeededRun ?? undefined }),
      action:
        f.latestEvaluation === "started" ? "Finish the evaluation" : f.measuredBefore ? "Evaluate the newest model" : "Evaluate the model",
    },
    {
      id: "use",
      title: "Chat and export",
      detail: f.exported ? "Exported" : "Try it, then export the adapter or a merged model",
      href: routeHref("/chat", { run: f.succeededRun ?? undefined }),
      action: "Chat with your model",
    },
  ];
  const done = [
    f.sources > 0,
    f.approved > 0,
    f.datasets > 0,
    f.configs > 0,
    f.succeededRun !== null,
    // Measured means the newest model: a verdict on an older one says nothing about a retrain.
    f.succeededRun !== null && f.latestEvaluation === "scored",
    f.exported,
  ];
  const next = done.indexOf(false);
  return steps.map((step, i) => ({ ...step, state: done[i] ? "done" : i === next ? "next" : "later" }));
}
