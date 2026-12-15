// The dashboard's "Your model" spotlight: the newest fine-tuned model, whether fine-tuning helped (in plain words,
// with the blind comparisons as a bar), how its loss went, and the next thing to do with it. While its evaluation
// still needs judging, the blind review happens right in this card (QuickJudge). While a job runs, ActiveJob shows
// it live above.
import { useQuery } from "@tanstack/react-query";
import { Line, LineChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";

import { api, type Schemas, unwrap } from "../api/client";
import { etaText, fmt, type LossPoint } from "../lib/monitor";
import { monitorHref, useHistory } from "../lib/queries";
import { routeHref } from "../lib/route";
import { jobWords, lossChange, needsJudging, pickSpotlight, type Tone, type VerdictView, verdictView, whenWords } from "../lib/spotlight";
import { MUTED, PRIMARY, SECONDARY } from "./buttonStyles";
import { chartRows } from "./LossChart";
import { QuickJudge } from "./QuickJudge";

const TONE: Record<Tone, { mark: string; icon: string; ring: string; label: string }> = {
  good: { mark: "bg-emerald-600 text-white", icon: "✓", ring: "border-l-emerald-500", label: "Good" },
  warn: { mark: "bg-amber-500 text-slate-950", icon: "!", ring: "border-l-amber-500", label: "Warning" },
  bad: { mark: "bg-rose-600 text-white", icon: "✕", ring: "border-l-rose-500", label: "Problem" },
  none: { mark: "bg-sky-700 text-white dark:bg-sky-600", icon: "?", ring: "border-l-sky-500", label: "To do" },
};


function useRunMonitor(runId: string | null, live = false) {
  return useQuery({
    queryKey: ["monitor", runId],
    queryFn: () => unwrap(api.GET("/api/runs/{run_id}/monitor", { params: { path: { run_id: runId as string } } })),
    enabled: runId !== null,
    staleTime: live ? 0 : 60_000,
    refetchInterval: live ? 5_000 : false,
  });
}

/** Blind comparisons as one bar: fine-tuned better | tie | base better, each also named with its count. */
export function SplitBar({ wins, ties, losses }: { wins: number; ties: number; losses: number }) {
  const total = wins + ties + losses;
  const parts = [
    { key: "wins", label: "Fine-tuned better", n: wins, fill: "fill-emerald-600 dark:fill-emerald-500", swatch: "bg-emerald-600 dark:bg-emerald-500" },
    { key: "ties", label: "Tie", n: ties, fill: "fill-slate-400 dark:fill-slate-500", swatch: "bg-slate-400 dark:bg-slate-500" },
    { key: "losses", label: "Base model better", n: losses, fill: "fill-rose-600 dark:fill-rose-500", swatch: "bg-rose-600 dark:bg-rose-500" },
  ];
  const summary = parts.map((p) => `${p.label}: ${p.n}`).join(", ");
  return (
    <figure className="space-y-2">
      {/* SVG geometry, not inline styles (the CSP blocks those); a 2px surface line separates the parts. */}
      <svg role="img" aria-label={`Blind comparisons out of ${total}. ${summary}.`} viewBox={`0 0 ${Math.max(total, 1)} 1`} preserveAspectRatio="none" className="block h-3 w-full overflow-hidden rounded-full">
        {parts
          .filter((p) => p.n > 0)
          .map((p, i, shown) => {
            const x = shown.slice(0, i).reduce((sum, q) => sum + q.n, 0);
            return (
              <g key={p.key}>
                <rect x={x} y={0} width={p.n} height={1} className={p.fill}>
                  <title>{`${p.label}: ${p.n} of ${total}`}</title>
                </rect>
                {i > 0 && <line x1={x} x2={x} y1={0} y2={1} className="stroke-white dark:stroke-slate-900" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
              </g>
            );
          })}
      </svg>
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-700 dark:text-slate-300">
        {parts.map((p) => (
          <span key={p.key} className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className={`h-2.5 w-2.5 rounded-sm ${p.swatch}`} />
            {p.label} <strong className="font-semibold text-slate-900 dark:text-slate-100">{p.n}</strong>
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

const TRAIN = "#0284c7"; // sky-600, as in LossChart
const VALID = "#d97706"; // amber-600

function Sparkline({ points }: { points: LossPoint[] }) {
  const rows = chartRows(points);
  if (rows.length < 2) return null;
  return (
    <div className="space-y-1">
      <div className="h-20 w-full" aria-hidden="true">
        <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 320, height: 80 }}>
          <LineChart data={rows} margin={{ top: 4, right: 4, bottom: 4, left: 4 }}>
            <YAxis hide domain={["auto", "auto"]} />
            <Tooltip
              contentStyle={{ background: "rgb(15 23 42)", border: "none", borderRadius: 6, color: "white", fontSize: 12 }}
              labelFormatter={(_, payload) => `Step ${String(payload?.[0]?.payload?.step ?? "")}`}
              formatter={(value) => (typeof value === "number" ? fmt(value) : String(value))}
            />
            <Line name="Train loss" dataKey="loss" stroke={TRAIN} dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />
            <Line name="Validation loss" dataKey="eval_loss" stroke={VALID} dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className={`flex gap-3 text-xs ${MUTED}`}>
        <span className="inline-flex items-center gap-1">
          <span aria-hidden="true" className="h-0.5 w-3 rounded bg-sky-600" /> Train loss
        </span>
        <span className="inline-flex items-center gap-1">
          <span aria-hidden="true" className="h-0.5 w-3 rounded bg-amber-600" /> Validation loss
        </span>
      </p>
    </div>
  );
}

function LossPanel({ run, previous, wide = false }: { run: Schemas["RunSummary"]; previous: Schemas["RunSummary"] | null; wide?: boolean }) {
  const monitor = useRunMonitor(run.id);
  const change = lossChange(run, previous);
  const result = monitor.data?.result as { peak_memory_gb?: number; steps_done?: number; total_steps?: number } | null | undefined;
  const best = monitor.data?.best;
  return (
    <div className={wide ? "grid items-center gap-4 md:grid-cols-[minmax(0,13rem)_minmax(0,1fr)_minmax(0,16rem)]" : "space-y-3"}>
      <div>
        <p className={`text-xs font-medium uppercase tracking-wide ${MUTED}`}>Best validation loss</p>
        <p className="text-2xl font-semibold tabular-nums">{run.best_eval_loss != null ? fmt(run.best_eval_loss) : "—"}</p>
        <p className={`text-xs ${MUTED}`}>
          {best ? `at step ${best.step}` : "lower is better"}
          {change && (
            <>
              {" · "}
              <span className={change.better === true ? "text-emerald-800 dark:text-emerald-300" : change.better === false ? "text-rose-800 dark:text-rose-300" : ""}>
                {change.better === true ? "▼ " : change.better === false ? "▲ " : ""}
                {change.text}
              </span>
            </>
          )}
        </p>
      </div>
      <div className="min-w-0">{monitor.data && <Sparkline points={monitor.data.points} />}</div>
      <dl className="grid grid-cols-3 gap-2 text-xs">
        <div>
          <dt className={MUTED}>Updates</dt>
          <dd className="font-semibold tabular-nums">{result?.steps_done ?? monitor.data?.step ?? "—"}</dd>
        </div>
        <div>
          <dt className={MUTED}>Peak memory</dt>
          <dd className="font-semibold tabular-nums">{result?.peak_memory_gb != null ? `${result.peak_memory_gb} GB` : "—"}</dd>
        </div>
        <div>
          <dt className={MUTED}>Exports</dt>
          <dd className="font-semibold tabular-nums">{run.exports}</dd>
        </div>
      </dl>
    </div>
  );
}

export function ModelSpotlight() {
  const history = useHistory({ limit: 20 });
  if (history.isPending) {
    return <section aria-label="Your model" aria-busy="true" className="h-56 animate-pulse rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900" />;
  }
  const { run, previous } = pickSpotlight(history.data ?? []);
  if (!run) return null;
  const view = verdictView(run);
  const judging = needsJudging(run);
  const verdict = <VerdictPanel run={run} view={view} />;
  return (
    <section aria-label="Your model" className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-700 dark:bg-slate-900">
      <div className="flex flex-col gap-4 border-b border-slate-200 p-5 xl:flex-row xl:items-center xl:justify-between dark:border-slate-700">
        <div className="min-w-0 space-y-1">
          <p className="text-xs font-semibold uppercase tracking-wide text-sky-800 dark:text-sky-300">Your latest model</p>
          <h2 className="text-xl font-semibold">
            {run.model_id}
            <span className={`font-normal ${MUTED}`}> fine-tuned with {run.method.toUpperCase()}</span>
          </h2>
          <p className={`text-sm ${MUTED}`}>
            Trained {whenWords(run.created_at)}
            {run.config_name ? ` · ${run.config_name} v${run.config_version ?? 1}` : ""}
            {run.dataset_id ? ` · ${run.dataset_id}` : ""} · {run.backend} on {run.device} ·{" "}
            <a className="text-sky-800 underline dark:text-sky-300" href={routeHref("/runs", { run: run.id })}>
              {run.id}
            </a>
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2 xl:flex-nowrap">
          <a className={PRIMARY} href={routeHref("/chat", { run: run.id })}>
            Chat with this model <span aria-hidden="true">→</span>
          </a>
          {previous && (
            <a className={SECONDARY} href={routeHref("/runs", { compare: `${previous.id},${run.id}` })}>
              Compare with the run before
            </a>
          )}
          <a className={SECONDARY} href={routeHref("/runs", { run: run.id })}>
            Export or retrain
          </a>
        </div>
      </div>
      {judging ? (
        // The blind review gets the full width (two answers side by side); the loss summary sits below it.
        <>
          <div className="border-l-4 border-l-sky-500">
            <QuickJudge run={run} fallback={verdict} />
          </div>
          <div className="border-t border-slate-200 bg-slate-50/60 p-5 dark:border-slate-700 dark:bg-slate-950/30">
            <LossPanel run={run} previous={previous} wide />
          </div>
        </>
      ) : (
        <div className="grid md:grid-cols-5">
          <div className={`border-l-4 md:col-span-3 ${TONE[view.tone].ring}`}>{verdict}</div>
          <div className="border-t border-slate-200 bg-slate-50/60 p-5 md:col-span-2 md:border-l md:border-t-0 dark:border-slate-700 dark:bg-slate-950/30">
            <LossPanel run={run} previous={previous} />
          </div>
        </div>
      )}
    </section>
  );
}

/** Whether fine-tuning helped, in plain words, with the blind comparisons as a bar and the next action. */
function VerdictPanel({ run, view }: { run: Schemas["RunSummary"]; view: VerdictView }) {
  const tone = TONE[view.tone];
  // The header's primary action is chatting; the verdict panel then links to the evidence instead of repeating it.
  const action = view.action.href.startsWith("#/chat")
    ? { label: "See the evaluation", href: routeHref("/evaluation", { run: run.id, eval: run.verdict?.evaluation_id }) }
    : view.action;
  return (
    <div className="space-y-4 p-5">
      <p className={`text-xs font-medium uppercase tracking-wide ${MUTED}`}>Did fine-tuning help?</p>
      <div className="flex items-start gap-3">
        <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-lg font-bold ${tone.mark}`} aria-hidden="true">
          {tone.icon}
        </span>
        <div className="space-y-1">
          <h3 className="text-2xl font-semibold leading-tight">
            <span className="sr-only">{tone.label}: </span>
            {view.headline}
          </h3>
          <p className="max-w-xl text-sm text-slate-700 dark:text-slate-300">{view.detail}</p>
        </div>
      </div>
      {view.split && <SplitBar {...view.split} />}
      <a className={view.tone === "none" ? PRIMARY : SECONDARY} href={action.href}>
        {action.label} <span aria-hidden="true">→</span>
      </a>
    </div>
  );
}

/** A live strip while a job runs: what it is doing in plain words, its progress, and where to watch it. */
export function ActiveJob({ jobs }: { jobs: Schemas["JobInfo"][] }) {
  const active = jobs.find((job) => job.status === "running" || job.status === "queued") ?? null;
  const train = active?.type === "train" && active.run_id ? active.run_id : null;
  const monitor = useRunMonitor(train, true);
  if (!active) return null;
  const m = monitor.data;
  const steps = train && m?.step != null && m.max_steps ? { step: m.step, max: m.max_steps } : null;
  const progress = steps ? steps.step / steps.max : active.status === "running" ? active.progress : null;
  const eta = m ? etaText(m) : null;
  return (
    <section aria-label="Active job" className="overflow-hidden rounded-xl border border-sky-300 bg-sky-50 shadow-sm dark:border-sky-800 dark:bg-sky-950/40">
      <div className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex min-w-0 items-center gap-3">
          <span className="relative flex h-3 w-3 shrink-0" aria-hidden="true">
            {active.status === "running" && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-sky-400 opacity-75 motion-reduce:hidden" />}
            <span className="relative inline-flex h-3 w-3 rounded-full bg-sky-600" />
          </span>
          <div className="min-w-0">
            <p className="font-semibold">
              {active.status === "queued" ? "Waiting to start: " : ""}
              {jobWords(active.type)}
              {progress != null && <span className="ml-2 tabular-nums">{Math.round(progress * 100)}%</span>}
            </p>
            <p className={`text-xs ${MUTED}`}>
              {steps ? `Step ${steps.step} of ${steps.max}` : "Runs in the background; you can leave this page."}
              {eta ? ` · ${eta}` : ""}
              {active.holds_model_lock ? " · other model jobs wait until it finishes" : ""}
              {" · "}
              <span className="font-mono">{active.type}</span>
            </p>
          </div>
        </div>
        {train && (
          <a className={PRIMARY} href={monitorHref(train)}>
            Open the run monitor
          </a>
        )}
      </div>
      {progress != null && (
        <div role="progressbar" aria-label="Job progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)} className="h-1.5 bg-sky-100 dark:bg-slate-800">
          <svg aria-hidden="true" className="block h-full w-full" preserveAspectRatio="none">
            <rect x={0} y={0} height="100%" width={`${Math.max(2, progress * 100)}%`} className="fill-sky-600" />
          </svg>
        </div>
      )}
    </section>
  );
}
