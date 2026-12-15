// What the registry holds, boiled down to the facts the path to a fine-tuned model needs. Used by
// the dashboard's guided path and the sidebar; React Query shares the requests between them.
import { useQuery } from "@tanstack/react-query";

import { api, unwrap } from "../api/client";
import { useConfigs } from "../screens/TrainingConfig";
import type { JourneyFacts } from "./journey";
import { useDatasets, useHistory, useSources } from "./queries";
import { isSettled } from "./spotlight";

const ALL_RECORDS = { statuses: [], sources: [], only_duplicates: false, include_source_blocks: false };

export function useJourneyFacts(): JourneyFacts | null {
  const sources = useSources();
  const datasets = useDatasets();
  const configs = useConfigs();
  const runs = useHistory({});
  const records = useQuery({
    queryKey: ["record-counts"],
    queryFn: () => unwrap(api.POST("/api/records/search", { body: { filter: ALL_RECORDS, limit: 1, offset: 0 } })),
    // Nothing to count (and a 404) until a source is ingested; a scanned folder has no records yet.
    enabled: (sources.data ?? []).some((source) => source.status === "ingested"),
    refetchInterval: 15_000,
  });
  if (!sources.data || !datasets.data || !configs.data || !runs.data) return null;
  const byStatus = records.data?.by_status ?? {};
  // Archived runs aren't listed by default; the newest of the rest is "your model", as on the dashboard.
  const succeeded = runs.data.filter((r) => r.status === "succeeded" && !r.archived);
  const newest = succeeded[0] ?? null;
  const latest = configs.data[0];
  return {
    sources: sources.data.length,
    approved: byStatus.approved ?? 0,
    pending: byStatus.pending_review ?? 0,
    datasets: datasets.data.length,
    configs: configs.data.length,
    latestConfig: latest ? { name: latest.name, version: latest.version } : null,
    succeededRun: newest?.id ?? null,
    // Scored means a verdict to rely on: "inconclusive" with test answers still unjudged is only started.
    latestEvaluation: !newest ? "none" : isSettled(newest.verdict) ? "scored" : newest.verdict || newest.evaluations > 0 ? "started" : "none",
    measuredBefore: succeeded.slice(1).some((r) => r.verdict),
    exported: runs.data.some((r) => r.exports > 0),
  };
}
