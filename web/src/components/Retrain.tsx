// Retrain a run on the latest approved data with exactly the same settings. Shows what changed since
// the run was trained, then one confirmed action: rebuild the run's dataset with its own settings,
// save the run's training config pointing at it as the next version, check preflight and start
// training. Used on the Runs screen (any run) and on the dashboard (the latest model, when its
// data changed).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { api, type Schemas, unwrap } from "../api/client";
import { monitorHref, useHistory } from "../lib/queries";
import { routeHref } from "../lib/route";
import { Button, Card, ErrorPanel, Spinner } from "./ui";

type Changes = Schemas["DataChanges"];

const LINK = "text-sky-800 underline dark:text-sky-300";
const AFTER_RETRAIN = ["history", "runs", "datasets", "configs", "jobs", "data-changes", "status"];

export function useDataChanges(runId: string | null) {
  return useQuery({
    queryKey: ["data-changes", runId],
    queryFn: () => unwrap(api.GET("/api/runs/{run_id}/data-changes", { params: { path: { run_id: runId ?? "" } } })),
    enabled: !!runId,
    refetchInterval: 15_000,
  });
}

function examples(counts: Record<string, number>): string {
  return Object.entries(counts)
    .map(([split, n]) => `${n} ${split}`)
    .join(" · ");
}

function Facts({ changes }: { changes: Changes }) {
  return (
    <dl className="grid gap-x-4 gap-y-1 sm:grid-cols-[auto_1fr]">
      <dt className="text-slate-600 dark:text-slate-400">Trained on</dt>
      <dd>
        dataset {changes.dataset_name} ({examples(changes.examples_then)} examples)
      </dd>
      <dt className="text-slate-600 dark:text-slate-400">Approved answers</dt>
      <dd>
        {changes.approved_then} then → {changes.approved_now} now
      </dd>
      <dt className="text-slate-600 dark:text-slate-400">Sources</dt>
      <dd>{changes.sources_now.join(", ") || "—"}</dd>
    </dl>
  );
}

/** The button, its confirmation and the outcome. `busy` names why it can't run now, if so. */
function RetrainAction({ changes, busy }: { changes: Changes; busy?: string | null }) {
  const client = useQueryClient();
  const [confirming, setConfirming] = useState(false);
  const retrain = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST("/api/runs/{run_id}/retrain", {
          params: { path: { run_id: changes.run_id } },
          body: { allow_download: false, expected: changes.current },
        }),
      ),
    onSuccess: (started) => {
      for (const key of AFTER_RETRAIN) void client.invalidateQueries({ queryKey: [key] });
      window.location.hash = monitorHref(started.train.run_id);
    },
    onError: () => {
      setConfirming(false);
      void client.invalidateQueries({ queryKey: ["data-changes", changes.run_id] });
    },
  });
  const reason =
    busy ??
    (changes.blocked
      ? "This run's data settings can't be rebuilt; build a dataset on the Dataset screen instead."
      : changes.up_to_date
        ? "Nothing changed since this run, so retraining would repeat it."
        : null);

  return (
    <div className="space-y-2">
      {changes.pending_review > 0 && !changes.blocked && (
        <p>
          <a className={LINK} href={routeHref("/review")}>
            Review the {changes.pending_review} waiting answer{changes.pending_review === 1 ? "" : "s"} first
          </a>{" "}
          to include them.
        </p>
      )}
      {retrain.isPending ? (
        <Spinner label="Rebuilding the dataset and checking preflight…" />
      ) : confirming ? (
        <div role="group" aria-label="Confirm retrain" className="space-y-2 rounded-md border border-sky-300 p-3 dark:border-sky-800">
          <p>
            This rebuilds dataset <strong>{changes.dataset_name}</strong> with the same settings from your{" "}
            {changes.approved_now} approved answers, saves training config <strong>{changes.config_name}</strong> pointing
            at it as its next version, runs the preflight checks and starts training. Run {changes.run_id} stays as it is,
            so you can compare the two afterwards.
          </p>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => retrain.mutate()}>Yes, retrain</Button>
            <Button variant="secondary" onClick={() => setConfirming(false)}>
              Cancel
            </Button>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={() => setConfirming(true)} disabled={!!reason}>
            Retrain on your latest data…
          </Button>
          {reason && <span className="text-slate-600 dark:text-slate-400">{reason}</span>}
        </div>
      )}
      {retrain.error && <ErrorPanel error={retrain.error} onDismiss={() => retrain.reset()} />}
    </div>
  );
}

/** The Runs screen's section for one run. */
export function RetrainSection({ runId, status }: { runId: string; status: string | undefined }) {
  const changes = useDataChanges(runId);
  const busy = status === "queued" || status === "running" ? "Wait for this run to finish first." : null;
  return (
    <section aria-label="Retrain on your latest data" className="space-y-2">
      <h3 className="font-semibold">Retrain on your latest data</h3>
      <p className="text-slate-600 dark:text-slate-400">
        Train this run again on your latest approved answers, with exactly the same dataset and training settings.
      </p>
      {changes.error ? (
        <ErrorPanel error={changes.error} />
      ) : !changes.data ? (
        <Spinner label="Checking what changed…" />
      ) : (
        <>
          <p>{changes.data.summary}</p>
          <Facts changes={changes.data} />
          <RetrainAction changes={changes.data} busy={busy} />
        </>
      )}
    </section>
  );
}

/** The dashboard's notice: shown only when the latest model's approved data changed since. */
export function DataChangedNotice() {
  const runs = useHistory({});
  const latest = runs.data?.[0];
  const runId = latest?.status === "succeeded" ? latest.id : null;
  const changes = useDataChanges(runId);
  if (!runId || !changes.data?.data_changed || changes.data.blocked) return null;
  return (
    <Card title="Your data changed since your latest model">
      <div className="space-y-3 text-sm">
        <p>
          <a className={LINK} href={routeHref("/runs", { run: runId })}>
            {runId}
          </a>{" "}
          was trained before these changes. {changes.data.summary}
        </p>
        <RetrainAction changes={changes.data} />
      </div>
    </Card>
  );
}
