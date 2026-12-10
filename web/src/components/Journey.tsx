// "Your path to a fine-tuned model": the seven steps from raw Q&A to a model you can chat with,
// each worked out from the registry, and one clear next action. Shown at the top of the dashboard.
import { useQuery } from "@tanstack/react-query";

import { api, unwrap } from "../api/client";
import { type JourneyFacts, type JourneyStep, journeySteps } from "../lib/journey";
import { useDatasets, useHistory, useSources } from "../lib/queries";
import { useConfigs } from "../screens/TrainingConfig";

const ALL_RECORDS = { statuses: [], sources: [], only_duplicates: false, include_source_blocks: false };

function useJourneyFacts(): JourneyFacts | null {
  const sources = useSources();
  const datasets = useDatasets();
  const configs = useConfigs();
  const runs = useHistory({});
  const records = useQuery({
    queryKey: ["record-counts"],
    queryFn: () => unwrap(api.POST("/api/records/search", { body: { filter: ALL_RECORDS, limit: 1, offset: 0 } })),
    enabled: (sources.data?.length ?? 0) > 0, // nothing to count (and a 404) before the first source
    refetchInterval: 15_000,
  });
  if (!sources.data || !datasets.data || !configs.data || !runs.data) return null;
  const byStatus = records.data?.by_status ?? {};
  const succeeded = runs.data.filter((r) => r.status === "succeeded");
  const latest = configs.data[0];
  return {
    sources: sources.data.length,
    approved: byStatus.approved ?? 0,
    pending: byStatus.pending_review ?? 0,
    datasets: datasets.data.length,
    configs: configs.data.length,
    latestConfig: latest ? { name: latest.name, version: latest.version } : null,
    succeededRun: succeeded[0]?.id ?? null,
    evaluatedRun: succeeded.find((r) => r.verdict)?.id ?? null,
    exported: runs.data.some((r) => r.exports > 0),
  };
}

function StepMark({ step, index }: { step: JourneyStep; index: number }) {
  const base = "flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-semibold";
  if (step.state === "done") {
    return (
      <span className={`${base} bg-emerald-600 text-white`} aria-hidden="true">
        ✓
      </span>
    );
  }
  if (step.state === "next") {
    return (
      <span className={`${base} bg-sky-700 text-white ring-4 ring-sky-200 dark:ring-sky-900`} aria-hidden="true">
        {index + 1}
      </span>
    );
  }
  return (
    <span className={`${base} border-2 border-slate-300 text-slate-500 dark:border-slate-600 dark:text-slate-400`} aria-hidden="true">
      {index + 1}
    </span>
  );
}

export function Journey() {
  const facts = useJourneyFacts();
  if (!facts) {
    return (
      <section aria-label="Your path to a fine-tuned model" className="h-40 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900" />
    );
  }
  const steps = journeySteps(facts);
  const done = steps.filter((s) => s.state === "done").length;
  const next = steps.find((s) => s.state === "next");
  return (
    <section
      aria-label="Your path to a fine-tuned model"
      className="overflow-hidden rounded-xl border border-sky-200 bg-gradient-to-br from-sky-50 via-white to-indigo-50 shadow-sm dark:border-sky-900 dark:from-slate-900 dark:via-slate-900 dark:to-indigo-950"
    >
      <div className="flex flex-col gap-4 p-5 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <p className="text-xs font-semibold uppercase tracking-wide text-sky-800 dark:text-sky-300">
            Your path to a fine-tuned model
          </p>
          <h2 className="text-xl font-semibold text-slate-900 dark:text-slate-100">
            {next ? `Next: ${next.title}` : "Your model is ready"}
          </h2>
          <p className="max-w-xl text-sm text-slate-700 dark:text-slate-300">
            {next
              ? next.detail
              : "Chat with it, export it, or add new data and train again. Everything stays on this computer."}
          </p>
        </div>
        <div className="flex shrink-0 flex-col items-start gap-2 md:items-end">
          <a
            href={next?.href ?? steps.at(-1)?.href ?? "#/chat"}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-5 py-3 text-base font-semibold text-white shadow-sm hover:bg-sky-800 focus:outline-none focus:ring-4 focus:ring-sky-300 dark:bg-sky-600 dark:hover:bg-sky-500"
          >
            {next ? next.action : "Chat with your model"}
            <span aria-hidden="true">→</span>
          </a>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            {done} of {steps.length} steps done
          </p>
        </div>
      </div>
      <div
        role="progressbar"
        aria-label="Steps done"
        aria-valuemin={0}
        aria-valuemax={steps.length}
        aria-valuenow={done}
        className="flex h-1.5 gap-px bg-sky-100 dark:bg-slate-800"
      >
        {steps.map((step) => (
          <span key={step.id} className={`h-full flex-1 ${step.state === "done" ? "bg-emerald-500" : "bg-transparent"}`} />
        ))}
      </div>
      <ol className="grid gap-px bg-slate-200 sm:grid-cols-2 lg:grid-cols-7 dark:bg-slate-800" aria-label="Steps">
        {steps.map((step, index) => (
          <li
            key={step.id}
            aria-current={step.state === "next" ? "step" : undefined}
            className={`bg-white p-3 dark:bg-slate-900 ${step.state === "next" ? "bg-sky-50 dark:bg-sky-950/40" : ""}`}
          >
            <a href={step.href} className="flex items-start gap-3 rounded focus:outline-none focus:ring-2 focus:ring-sky-400">
              <StepMark step={step} index={index} />
              <span className="min-w-0">
                <span className={`block text-sm font-semibold ${step.state === "later" ? "text-slate-600 dark:text-slate-400" : "text-slate-900 dark:text-slate-100"}`}>
                  {step.title}
                  <span className="sr-only">: {step.state === "done" ? "done" : step.state === "next" ? "next step" : "not yet"}</span>
                </span>
                <span className="block text-xs text-slate-600 dark:text-slate-400">{step.detail}</span>
              </span>
            </a>
          </li>
        ))}
      </ol>
    </section>
  );
}
