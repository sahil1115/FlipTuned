// Dashboard: the path to a fine-tuned model (what to do next), the job running now, the newest model and whether
// fine-tuning helped, recent runs, data and configs, then this machine (backend, models, jobs, disk) in one compact strip.
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";

import { api, unwrap } from "../api/client";
import { Journey } from "../components/Journey";
import { ActiveJob, ModelSpotlight } from "../components/ModelSpotlight";
import { DataChangedNotice } from "../components/Retrain";
import { Badge, Card, CountList, ErrorPanel, Spinner, Stat, statusTone } from "../components/ui";
import { monitorHref, useDatasets, useHistory, useJobs, useSources } from "../lib/queries";
import { fmt } from "../lib/monitor";
import { routeHref } from "../lib/route";
import { useModels } from "./Models";
import { useConfigs } from "./TrainingConfig";

const LINK = "text-sky-800 underline dark:text-sky-300";

export function Dashboard() {
  const doctor = useQuery({ queryKey: ["doctor"], queryFn: () => unwrap(api.GET("/api/doctor")), staleTime: 60_000 });
  const status = useQuery({
    queryKey: ["status"],
    queryFn: () => unwrap(api.GET("/api/status")),
    refetchInterval: 5_000,
  });
  const sources = useSources();
  const datasets = useDatasets();
  const jobs = useJobs(8);
  const models = useModels();
  const configs = useConfigs();
  const runs = useHistory({ limit: 5 });
  const diskTotal = status.data ? Object.values(status.data.disk_use_mb).reduce((sum, mb) => sum + mb, 0) : null;

  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <div className="lg:col-span-3">
        <Journey />
      </div>
      <div className="lg:col-span-3 empty:hidden">
        <DataChangedNotice />
      </div>
      <div className="lg:col-span-3 empty:hidden">{jobs.error ? <ErrorPanel error={jobs.error} /> : <ActiveJob jobs={jobs.data?.jobs ?? []} />}</div>
      <div className="lg:col-span-3 empty:hidden">
        <ModelSpotlight />
      </div>

      <div className="lg:col-span-2">
        <Card
          title="Training runs"
          actions={
            <a className={`text-sm ${LINK}`} href="#/runs">
              All runs
            </a>
          }
        >
          {runs.error ? (
            <ErrorPanel error={runs.error} />
          ) : !runs.data ? (
            <Spinner />
          ) : runs.data.length === 0 ? (
            <p className="text-sm">
              No training run yet. Start one from{" "}
              <a className={LINK} href="#/preflight">
                Preflight
              </a>
              .
            </p>
          ) : (
            <ul className="divide-y divide-slate-200 text-sm dark:divide-slate-700">
              {runs.data.map((r) => (
                <li key={r.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 first:pt-0 last:pb-0">
                  <Badge tone={statusTone(r.status)}>{r.status}</Badge>
                  <a className={`font-medium ${LINK}`} href={monitorHref(r.id)}>
                    {r.id}
                  </a>
                  {r.verdict && <Badge tone={VERDICT_TONE[r.verdict.verdict] ?? "neutral"}>verdict: {r.verdict.verdict}</Badge>}
                  <span className="basis-full text-xs text-slate-600 sm:basis-auto dark:text-slate-400">
                    {r.model_id} · {r.backend} on {r.device}
                    {r.best_eval_loss != null ? ` · best validation loss ${fmt(r.best_eval_loss)}` : ""}
                    {r.exports ? ` · ${r.exports} export${r.exports === 1 ? "" : "s"}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <div className="space-y-4">
        <Card title="Data">
          {sources.error ? (
            <ErrorPanel error={sources.error} />
          ) : datasets.error ? (
            <ErrorPanel error={datasets.error} />
          ) : (
            <div className="space-y-3 text-sm">
              <dl className="grid grid-cols-2 gap-3">
                <Stat label="Data sources" value={sources.data?.length ?? "…"} />
                <Stat label="Datasets" value={datasets.data?.length ?? "…"} />
              </dl>
              {datasets.data?.length ? (
                <ul className="space-y-1">
                  {datasets.data.slice(0, 3).map((d) => (
                    <li key={d.id} className="flex flex-wrap items-center gap-2">
                      <a className={LINK} href="#/dataset">
                        {d.name}
                      </a>
                      <span className="text-xs text-slate-600 dark:text-slate-400">{d.id}</span>
                      <Badge tone={statusTone(d.status)}>{d.status}</Badge>
                    </li>
                  ))}
                </ul>
              ) : (
                <p>
                  No dataset yet. Start with{" "}
                  <a className={LINK} href="#/sources">
                    Data sources
                  </a>
                  .
                </p>
              )}
            </div>
          )}
        </Card>

        <Card title="Training configs">
          {configs.error ? (
            <ErrorPanel error={configs.error} />
          ) : !configs.data ? (
            <Spinner />
          ) : configs.data.length === 0 ? (
            <p className="text-sm">
              No training config yet.{" "}
              <a className={LINK} href="#/config">
                Make one
              </a>
              .
            </p>
          ) : (
            <ul className="space-y-1 text-sm">
              {configs.data.slice(0, 4).map((c) => (
                <li key={c.name} className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">
                    {c.name} v{c.version}
                  </span>
                  <span className="text-xs text-slate-600 dark:text-slate-400">
                    {c.model} · {c.preset}
                  </span>
                  <a className={LINK} href={routeHref("/preflight", { config: c.name })}>
                    Preflight
                  </a>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <section
        aria-label="This machine"
        className="rounded-xl border border-slate-200 bg-slate-50 p-4 lg:col-span-3 dark:border-slate-700 dark:bg-slate-900/60"
      >
        <h2 className="mb-3 text-sm font-semibold text-slate-700 dark:text-slate-300">This machine</h2>
        {doctor.error ? (
          <ErrorPanel error={doctor.error} />
        ) : !doctor.data ? (
          <Spinner label="Checking this machine…" />
        ) : (
          <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-3 xl:grid-cols-6">
            <Fact label="System" value={doctor.data.machine.os_version} />
            <Fact label="Memory" value={`${doctor.data.machine.ram_gb} GB`} />
            <Fact
              label="Accelerator"
              value={
                (doctor.data.machine.nvidia_gpus ?? []).length
                  ? (doctor.data.machine.nvidia_gpus ?? []).map((g) => g.name).join(", ")
                  : doctor.data.machine.apple_chip ?? "none (CPU)"
              }
            />
            <Fact
              label="Backend"
              value={
                doctor.data.backend.selected
                  ? `Auto → ${doctor.data.backend.selected.backend} on ${doctor.data.backend.selected.device}`
                  : "none available"
              }
              note={doctor.data.backend.selected ? `Why: ${doctor.data.backend.selected.reason}` : undefined}
            />
            <Fact
              label="Models"
              value={
                models.data ? (
                  <a className={LINK} href="#/models">
                    {models.data.models.filter((m) => m.compatibility?.label === "fits").length} fit here
                  </a>
                ) : models.error ? (
                  "unavailable"
                ) : (
                  "…"
                )
              }
              note={
                models.data
                  ? `In the catalog: ${models.data.models.length} · downloaded: ${models.data.models.filter((m) => m.cached).length}`
                  : undefined
              }
            />
            <Fact label="Disk used" value={diskTotal == null ? "…" : `${Math.round(diskTotal).toLocaleString()} MB`} note="by FlipTuned's home folder" />
          </dl>
        )}
        {(doctor.data?.backend.suggestions ?? []).map((s) => (
          <p key={s} className="mt-2 text-sm text-amber-800 dark:text-amber-300">
            {s}
          </p>
        ))}
        <div className="mt-3 grid gap-3 border-t border-slate-200 pt-3 text-sm md:grid-cols-2 dark:border-slate-700">
          <details>
            <summary className="cursor-pointer font-medium">Recent jobs{jobs.data ? ` (${jobs.data.jobs.length})` : ""}</summary>
            {jobs.data && jobs.data.jobs.length === 0 ? (
              <p className="mt-2">No jobs yet.</p>
            ) : (
              <div className="mt-2 space-y-2">
                <p>Model in use: {jobs.data?.model_lock_holder ?? "none"}</p>
                <ul className="space-y-1">
                  {(jobs.data?.jobs ?? []).map((job) => (
                    <li key={job.id} className="flex flex-wrap items-center gap-2">
                      <Badge tone={statusTone(job.status)}>{job.status}</Badge>
                      <span className="font-medium">{job.type}</span>
                      {job.progress !== null && job.status === "running" && <span>{Math.round((job.progress ?? 0) * 100)}%</span>}
                      <span className="text-xs text-slate-600 dark:text-slate-400">{job.created_at}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </details>
          <details>
            <summary className="cursor-pointer font-medium">Disk use by folder (MB)</summary>
            {status.error ? (
              <ErrorPanel error={status.error} />
            ) : status.data ? (
              <div className="mt-2 space-y-2">
                <CountList counts={Object.fromEntries(Object.entries(status.data.disk_use_mb).map(([k, v]) => [k, Math.round(v)]))} />
                <p className="text-slate-600 dark:text-slate-400">App home: {status.data.app_home}</p>
              </div>
            ) : null}
          </details>
        </div>
      </section>
    </div>
  );
}

const VERDICT_TONE: Record<string, "good" | "bad" | "warn"> = { accepted: "good", rejected: "bad", inconclusive: "warn" };

function Fact({ label, value, note }: { label: string; value: ReactNode; note?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-slate-600 dark:text-slate-400">{label}</dt>
      <dd className="font-semibold break-words">{value}</dd>
      {note && <dd className="text-xs text-slate-600 dark:text-slate-400">{note}</dd>}
    </div>
  );
}
