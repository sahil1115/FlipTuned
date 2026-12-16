// Blind review on the dashboard: the newest model's next unjudged A/B pair, judged with a click or keys 1/2/3 (while
// the card has focus). After the last pair it scores the evaluation and the "Your model" card shows the verdict.
// Same endpoints as the Evaluation screen; the server never says which model wrote A or B.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, type ReactNode, useEffect, useRef } from "react";

import { api, type Schemas, unwrap } from "../api/client";
import { useReportError } from "../App";
import { routeHref } from "../lib/route";
import { MUTED, PRIMARY, SECONDARY } from "./buttonStyles";
import { CodeText } from "./CodeText";
import { JobProgress } from "./JobProgress";
import { Badge, ErrorPanel, Spinner } from "./ui";

type Info = Schemas["EvaluationInfo"];
type Judgement = "A" | "B" | "tie";

/** The id the guided path scrolls to ("Finish judging"). */
export const JUDGE_ID = "judge";

const KEYS: Record<string, Judgement> = { "1": "A", "2": "B", "3": "tie" };

/** The most recent evaluation of a run (the list is not guaranteed to be ordered). */
export function newestEvaluation(list: Info[]): Info | null {
  return [...list].sort((a, b) => b.created_at.localeCompare(a.created_at))[0] ?? null;
}

function Eyebrow({ children }: { children: ReactNode }) {
  return <p className={`text-xs font-medium uppercase tracking-wide ${MUTED}`}>{children}</p>;
}

/** Judged pairs as a bar (SVG geometry: the CSP blocks inline styles). */
function ReviewProgress({ judged, total }: { judged: number; total: number }) {
  const share = total > 0 ? judged / total : 0;
  return (
    <div
      role="progressbar"
      aria-label="Pairs judged"
      aria-valuemin={0}
      aria-valuemax={total}
      aria-valuenow={judged}
      className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700"
    >
      <svg aria-hidden="true" className="block h-full w-full" preserveAspectRatio="none">
        {judged > 0 && <rect x={0} y={0} height="100%" width={`${Math.max(2, share * 100)}%`} className="fill-sky-600 dark:fill-sky-500" />}
      </svg>
    </div>
  );
}

export function QuickJudge({ run, fallback }: { run: Schemas["RunSummary"]; fallback: ReactNode }) {
  const list = useQuery({
    queryKey: ["evaluations", run.id],
    queryFn: () => unwrap(api.GET("/api/runs/{run_id}/evaluations", { params: { path: { run_id: run.id } } })),
    refetchInterval: (q) => (q.state.data?.some((e) => e.status === "queued" || e.status === "running") ? 5_000 : false),
  });
  if (list.error) return <>{fallback}</>;
  if (!list.data) {
    return (
      <div className="p-5">
        <Spinner label="Loading the blind review…" />
      </div>
    );
  }
  const target = newestEvaluation(list.data);
  if (target && (target.status === "queued" || target.status === "running")) return <Writing info={target} />;
  if (target?.status !== "ready") return <>{fallback}</>;
  return <Judging key={target.id} info={target} />;
}

function Writing({ info }: { info: Info }) {
  return (
    <section id={JUDGE_ID} tabIndex={-1} aria-label="Judge the answers" className="space-y-3 p-5 outline-none">
      <Eyebrow>Did fine-tuning help?</Eyebrow>
      <h3 className="text-2xl font-semibold leading-tight">Writing the answers to compare</h3>
      <p className="max-w-2xl text-sm text-slate-700 dark:text-slate-300">
        Your fine-tuned model and the base model are both answering the test questions. When they're done, you judge
        them blind right here. You can leave this page meanwhile.
      </p>
      {info.job_id ? <JobProgress jobId={info.job_id} label="Generating answers" /> : <Spinner label="Waiting for the job to start…" />}
    </section>
  );
}

function Judging({ info }: { info: Info }) {
  const client = useQueryClient();
  const report = useReportError();
  const queue = useQuery({
    queryKey: ["pair", info.id, null],
    queryFn: () => unwrap(api.GET("/api/evaluations/{evaluation_id}/pairs", { params: { path: { evaluation_id: info.id }, query: {} } })),
  });
  const judge = useMutation({
    mutationFn: ({ itemId, judgement }: { itemId: string; judgement: Judgement }) =>
      unwrap(
        api.POST("/api/evaluations/{evaluation_id}/judgements", {
          params: { path: { evaluation_id: info.id } },
          body: { item_id: itemId, judgement },
        }),
      ),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["pair", info.id] });
      void client.invalidateQueries({ queryKey: ["evaluation", info.id] });
      void client.invalidateQueries({ queryKey: ["evaluations", info.run_id] });
      void client.invalidateQueries({ queryKey: ["score", info.id] });
    },
    onError: report,
  });
  const score = useMutation({
    mutationFn: () => unwrap(api.POST("/api/evaluations/{evaluation_id}/score", { params: { path: { evaluation_id: info.id } } })),
    // The verdict is in the registry now: the run list brings it to the "Your model" card, which then shows it.
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["history"] });
      void client.invalidateQueries({ queryKey: ["evaluations", info.run_id] });
      void client.invalidateQueries({ queryKey: ["score", info.id] });
    },
    onError: report,
  });

  const pair = queue.data?.pair ?? null;
  const allJudged = queue.data !== undefined && pair === null;
  const scored = useRef(false);
  const { mutate: scoreNow } = score;
  useEffect(() => {
    if (allJudged && !scored.current) {
      scored.current = true;
      scoreNow();
    }
  }, [allJudged, scoreNow]);

  // A pair stays on screen while the next one loads: no second judgement of it meanwhile.
  const busy = judge.isPending || queue.isFetching;
  const choose = (judgement: Judgement) => {
    if (pair && !busy) judge.mutate({ itemId: pair.item_id, judgement });
  };
  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const judgement = KEYS[event.key];
    if (!judgement || !pair) return;
    event.preventDefault();
    choose(judgement);
  };

  const total = queue.data?.total ?? info.total;
  const judged = queue.data?.judged ?? info.judged;
  const fullReview = routeHref("/evaluation", { run: info.run_id, eval: info.id });
  return (
    // Keys 1/2/3 are handled here, so they only judge while focus is inside this card.
    <section id={JUDGE_ID} tabIndex={-1} aria-label="Judge the answers" onKeyDown={onKeyDown} className="space-y-4 p-5 outline-none">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <Eyebrow>Did fine-tuning help? Judge blind to find out</Eyebrow>
        <p role="status" className="text-sm font-medium tabular-nums">
          {judged} of {total} judged
        </p>
      </div>
      <ReviewProgress judged={judged} total={total} />
      {queue.error ? (
        <ErrorPanel error={queue.error} />
      ) : !queue.data ? (
        <Spinner label="Loading the next pair…" />
      ) : !pair ? (
        <div className="space-y-2">
          <h3 className="text-2xl font-semibold leading-tight">Every pair is judged</h3>
          <p className="text-sm text-slate-700 dark:text-slate-300">
            {score.isPending ? "Working out the verdict…" : score.isError ? "The verdict couldn't be worked out." : "The verdict is ready."}
          </p>
          <a className={SECONDARY} href={fullReview}>
            See the evaluation <span aria-hidden="true">→</span>
          </a>
        </div>
      ) : (
        <>
          <div className="space-y-1">
            <h3 className="text-2xl font-semibold leading-tight">
              <span className="sr-only">To do: </span>Which answer is better?
            </h3>
            <p className="max-w-3xl text-sm text-slate-700 dark:text-slate-300">
              One is your fine-tuned model's, the other the base model's, in random order. Pick the better one; after the
              last pair the verdict appears here.
            </p>
          </div>
          <section aria-label="Question" className="max-h-48 space-y-1 overflow-auto rounded-lg bg-slate-50 p-3 dark:bg-slate-950/40">
            <p className="flex flex-wrap items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-300">
              Question {pair.position} of {total}
              {pair.category && <Badge>{pair.category}</Badge>}
              {pair.judgement && <Badge tone="good">judged before: {pair.judgement === "tie" ? "tie" : `${pair.judgement} better`}</Badge>}
            </p>
            <CodeText text={pair.question} />
          </section>
          {pair.reference == null ? (
            <p className="text-sm text-slate-700 dark:text-slate-300">
              Your own question: there's no approved answer, so judge on what you know.
            </p>
          ) : (
            <details className="text-sm">
              <summary className="cursor-pointer text-slate-700 dark:text-slate-300">Approved answer (reference)</summary>
              <div className="mt-2 max-h-48 overflow-auto rounded-lg border border-slate-200 p-3 dark:border-slate-700">
                <CodeText text={pair.reference} />
              </div>
            </details>
          )}
          <div className="grid gap-3 lg:grid-cols-2">
            {(["A", "B"] as const).map((side) => (
              <section key={side} aria-label={`Answer ${side}`} className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-slate-200 dark:border-slate-700">
                <h4 className="flex items-center gap-2 border-b border-slate-200 bg-slate-50 px-3 py-2 text-sm font-semibold dark:border-slate-700 dark:bg-slate-800/60">
                  <span aria-hidden="true" className="flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs text-white dark:bg-slate-100 dark:text-slate-900">
                    {side}
                  </span>
                  Answer {side}
                </h4>
                {/* Scrollable, so it takes focus: long answers scroll with the keyboard too. */}
                <div tabIndex={0} className="max-h-80 overflow-auto p-3 focus:outline-none focus:ring-2 focus:ring-inset focus:ring-sky-400">
                  <CodeText text={side === "A" ? pair.answer_a : pair.answer_b} />
                </div>
              </section>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={PRIMARY} onClick={() => choose("A")} disabled={busy} aria-keyshortcuts="1">
              A is better <Kbd>1</Kbd>
            </button>
            <button type="button" className={PRIMARY} onClick={() => choose("B")} disabled={busy} aria-keyshortcuts="2">
              B is better <Kbd>2</Kbd>
            </button>
            <button type="button" className={SECONDARY} onClick={() => choose("tie")} disabled={busy} aria-keyshortcuts="3">
              Tie <Kbd>3</Kbd>
            </button>
            <p className={`text-xs ${MUTED}`}>Keys 1, 2 and 3 work while this card has focus. Your choices are saved as you go.</p>
            <a className="ml-auto text-sm text-sky-800 underline dark:text-sky-300" href={fullReview}>
              Open the full review
            </a>
          </div>
        </>
      )}
    </section>
  );
}

function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd aria-hidden="true" className="rounded border border-current px-1.5 font-mono text-xs leading-5 opacity-80">
      {children}
    </kbd>
  );
}
