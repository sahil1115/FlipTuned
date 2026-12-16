// Review: filter records, read one with its code rendered, approve or reject singly, a page at a
// time or every matching record. Keyboard triage (J/K, A/R/P) moves to the next record after each
// decision, and every decision can be undone. Privacy findings come from the server already
// redacted (type and length only).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";

import { api, type Schemas, unwrap } from "../api/client";
import { useReportError } from "../App";
import { CodeText } from "../components/CodeText";
import { Badge, Button, Card, CountList, ErrorPanel, Field, inputClass, Spinner, statusTone } from "../components/ui";
import { useSources } from "../lib/queries";

const STATUSES = ["pending_review", "approved", "rejected", "quarantined"] as const;
const PAGE = 50;
type Decision = "approved" | "rejected" | "pending_review";
type Changed = Schemas["ChangedRecord"];

interface Done {
  label: string; // "Approved 3 records"
  changed: Changed[];
}

const VERB: Record<Decision, string> = { approved: "Approved", rejected: "Rejected", pending_review: "Moved back to pending" };
const plural = (n: number) => `${n} record${n === 1 ? "" : "s"}`;
const UNDO_DEPTH = 20;

/** Keys typed into a form field are text, not shortcuts. */
function typing(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  if (el instanceof HTMLInputElement) return !["checkbox", "radio", "button", "submit"].includes(el.type);
  return ["TEXTAREA", "SELECT"].includes(el.tagName) || el.isContentEditable;
}

async function postDecision(records: { source_id: string; record_id: string }[], status: Decision, origin: "ui" | "bulk") {
  return unwrap(api.POST("/api/records/decisions", { body: { records, status, origin } }));
}

function key(item: Schemas["ReviewItem"]): string {
  return `${item.source_id}/${item.record_id}`;
}

function firstLine(text: string | null | undefined): string {
  const line = (text ?? "").split("\n").find((l) => l.trim()) ?? "";
  return line.length > 120 ? `${line.slice(0, 117)}…` : line;
}

export function Review() {
  const [statuses, setStatuses] = useState<string[]>(["pending_review"]);
  const [source, setSource] = useState("");
  const [flag, setFlag] = useState("");
  const [category, setCategory] = useState("");
  const [onlyDuplicates, setOnlyDuplicates] = useState(false);
  const [cluster, setCluster] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [open, setOpen] = useState<string | null>(null);
  const [history, setHistory] = useState<Done[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [confirmAll, setConfirmAll] = useState<Decision | null>(null);
  const lastIndex = useRef(0); // where the open record was, to move on when it leaves the list
  const sources = useSources();
  const client = useQueryClient();
  const report = useReportError();

  const filter = {
    sources: source ? [source] : [],
    statuses: statuses as Schemas["ReviewFilter"]["statuses"],
    flag: flag.trim() || null,
    category: category.trim() || null,
    only_duplicates: onlyDuplicates,
    duplicate_cluster: cluster,
    include_source_blocks: false,
  };
  const records = useQuery({
    queryKey: ["records", filter, offset],
    queryFn: () => unwrap(api.POST("/api/records/search", { body: { filter, limit: PAGE, offset } })),
  });
  const finished = (status: Decision, result: Schemas["DecideResult"]) => {
    const changed = result.changed ?? [];
    const skipped = Object.values(result.skipped).reduce((a, b) => a + b, 0);
    const label = `${VERB[status]} ${plural(changed.length)}`;
    setMessage(
      `${label}.${result.unchanged ? ` ${plural(result.unchanged)} already had that status.` : ""}${
        skipped ? ` ${plural(skipped)} skipped (text blocks or quarantined).` : ""
      }`,
    );
    if (changed.length) setHistory((list) => [{ label, changed }, ...list].slice(0, UNDO_DEPTH));
    setSelected(new Set());
    void client.invalidateQueries({ queryKey: ["records"] });
    void client.invalidateQueries({ queryKey: ["record-counts"] });
    void client.invalidateQueries({ queryKey: ["data-changes"] });
  };
  const decide = useMutation({
    mutationFn: (args: { items: Schemas["ReviewItem"][]; status: Decision }) =>
      postDecision(
        args.items.map((i) => ({ source_id: i.source_id, record_id: i.record_id })),
        args.status,
        args.items.length > 1 ? "bulk" : "ui",
      ),
    onSuccess: (result, args) => finished(args.status, result),
    onError: report,
  });
  const decideAll = useMutation({
    mutationFn: (args: { status: Decision; expected: number }) =>
      unwrap(api.POST("/api/records/decisions/matching", { body: { filter, status: args.status, expected: args.expected, origin: "bulk" } })),
    onSuccess: (result, args) => {
      setConfirmAll(null);
      finished(args.status, result);
    },
    onError: (error) => {
      setConfirmAll(null);
      report(error);
      void client.invalidateQueries({ queryKey: ["records"] });
    },
  });
  const undo = useMutation({
    mutationFn: async (done: Done) => {
      // Put each record back to the status it had, one request per earlier status.
      for (const previous of [...new Set(done.changed.map((c) => c.previous))]) {
        const refs = done.changed.filter((c) => c.previous === previous).map(({ source_id, record_id }) => ({ source_id, record_id }));
        await postDecision(refs, previous, refs.length > 1 ? "bulk" : "ui");
      }
      return done;
    },
    onSuccess: (done) => {
      setHistory((list) => list.slice(1));
      setMessage(`Undone: ${done.label.charAt(0).toLowerCase()}${done.label.slice(1)}.`);
      const first = done.changed[0];
      if (first) setOpen(`${first.source_id}/${first.record_id}`);
      void client.invalidateQueries({ queryKey: ["records"] });
      void client.invalidateQueries({ queryKey: ["record-counts"] });
      void client.invalidateQueries({ queryKey: ["data-changes"] });
    },
    onError: report,
  });
  const busy = decide.isPending || decideAll.isPending || undo.isPending;

  const items = useMemo(() => records.data?.items ?? [], [records.data]);
  const chosen = items.filter((i) => selected.has(key(i)));
  const detail = items.find((i) => key(i) === open) ?? null;
  const openIndex = detail ? items.indexOf(detail) : -1;
  const changeFilter = (fn: () => void) => {
    fn();
    setOffset(0);
    setSelected(new Set());
    setConfirmAll(null);
  };

  useEffect(() => {
    if (openIndex >= 0) lastIndex.current = openIndex;
  }, [openIndex]);
  // The open record left the list (decided, or filtered out): open the one now in its place.
  useEffect(() => {
    if (!records.data || open === null || items.some((i) => key(i) === open)) return;
    const next = items[Math.min(lastIndex.current, items.length - 1)];
    setOpen(next ? key(next) : null);
  }, [records.data, items, open]);

  /** Decide the open record and move on to the next one. */
  const decideOpen = (status: Decision) => {
    if (!detail || busy || detail.record_type !== "qa_pair" || detail.status === "quarantined") return;
    const after = items[openIndex + 1];
    decide.mutate({ items: [detail], status });
    if (after) setOpen(key(after));
  };
  const move = (step: number) => {
    if (!items.length) return;
    const index = openIndex < 0 ? (step > 0 ? 0 : items.length - 1) : Math.min(items.length - 1, Math.max(0, openIndex + step));
    const item = items[index];
    if (item) setOpen(key(item));
  };
  const toggle = (item: Schemas["ReviewItem"]) =>
    setSelected((set) => {
      const next = new Set(set);
      if (next.has(key(item))) next.delete(key(item));
      else next.add(key(item));
      return next;
    });

  // Re-registered on every render, so the keys always act on the current list and record.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || typing(e.target)) return;
      const actions: Record<string, () => void> = {
        j: () => move(1),
        k: () => move(-1),
        a: () => decideOpen("approved"),
        r: () => decideOpen("rejected"),
        p: () => decideOpen("pending_review"),
        x: () => detail && toggle(detail),
        u: () => history[0] && !busy && undo.mutate(history[0]),
      };
      const action = actions[e.key.toLowerCase()];
      if (action) {
        e.preventDefault();
        action();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="space-y-4">
      <Card title="Filters">
        <div className="grid gap-3 md:grid-cols-4">
          <fieldset className="space-y-1">
            <legend className="text-sm font-medium">Status</legend>
            {STATUSES.map((s) => (
              <label key={s} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={statuses.includes(s)}
                  onChange={(e) =>
                    changeFilter(() =>
                      setStatuses((list) => (e.target.checked ? [...list, s] : list.filter((x) => x !== s))),
                    )
                  }
                />
                {s.replace("_", " ")}
              </label>
            ))}
          </fieldset>
          <Field label="Data source" htmlFor="filter-source">
            <select
              id="filter-source"
              className={inputClass}
              value={source}
              onChange={(e) => changeFilter(() => setSource(e.target.value))}
            >
              <option value="">All sources</option>
              {sources.data?.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Flag" htmlFor="filter-flag" hint="e.g. duplicate_question, broken_code_fence, secret">
            <input
              id="filter-flag"
              className={inputClass}
              value={flag}
              onChange={(e) => changeFilter(() => setFlag(e.target.value))}
            />
          </Field>
          <div className="space-y-3">
            <Field label="Category" htmlFor="filter-category">
              <input
                id="filter-category"
                className={inputClass}
                value={category}
                onChange={(e) => changeFilter(() => setCategory(e.target.value))}
              />
            </Field>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={onlyDuplicates}
                onChange={(e) => changeFilter(() => setOnlyDuplicates(e.target.checked))}
              />
              Only duplicates (same or reworded question)
            </label>
            {cluster && (
              <span className="flex items-center gap-2 text-sm">
                Showing one duplicate cluster
                <Button variant="secondary" onClick={() => changeFilter(() => setCluster(null))}>
                  Show all again
                </Button>
              </span>
            )}
          </div>
        </div>
      </Card>

      <div className="flex flex-wrap items-center gap-3 text-sm">
        <p role="status" className="min-h-[1.5rem]">
          {message}
        </p>
        {history[0] && (
          <Button variant="secondary" disabled={busy} onClick={() => undo.mutate(history[0] as Done)}>
            {undo.isPending ? "Undoing…" : `Undo: ${history[0].label.charAt(0).toLowerCase()}${history[0].label.slice(1)}`}
          </Button>
        )}
        <p className="ml-auto text-xs text-slate-600 dark:text-slate-400" aria-label="Keyboard shortcuts">
          Keys: <kbd>J</kbd>/<kbd>K</kbd> next/previous · <kbd>A</kbd> approve · <kbd>R</kbd> reject · <kbd>P</kbd> back to
          pending · <kbd>X</kbd> select · <kbd>U</kbd> undo
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card
          title={records.data ? `Records (${records.data.total})` : "Records"}
          actions={
            <div className="flex gap-1">
              <Button disabled={!chosen.length || busy} onClick={() => decide.mutate({ items: chosen, status: "approved" })}>
                Approve {chosen.length || ""}
              </Button>
              <Button
                variant="danger"
                disabled={!chosen.length || busy}
                onClick={() => decide.mutate({ items: chosen, status: "rejected" })}
              >
                Reject {chosen.length || ""}
              </Button>
            </div>
          }
        >
          {records.error ? (
            <ErrorPanel error={records.error} />
          ) : !records.data ? (
            <Spinner />
          ) : (
            <div className="space-y-2 text-sm">
              <CountList counts={records.data.by_status} />
              {records.data.total > 0 &&
                (confirmAll ? (
                  <div
                    role="alertdialog"
                    aria-label="Confirm deciding every matching record"
                    className="space-y-2 rounded-md border border-amber-300 bg-amber-50 p-3 text-amber-950 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-100"
                  >
                    <p>
                      {confirmAll === "approved" ? "Approve" : confirmAll === "rejected" ? "Reject" : "Move back to pending"} all{" "}
                      <strong>{records.data.total}</strong> records matching these filters, on every page? Text blocks and
                      quarantined records are skipped. You can undo it.
                    </p>
                    <div className="flex gap-2">
                      <Button
                        variant={confirmAll === "rejected" ? "danger" : "primary"}
                        disabled={busy}
                        onClick={() => decideAll.mutate({ status: confirmAll, expected: records.data.total })}
                      >
                        {decideAll.isPending
                          ? "Working…"
                          : `Yes, ${confirmAll === "approved" ? "approve" : confirmAll === "rejected" ? "reject" : "reset"} all ${records.data.total}`}
                      </Button>
                      <Button variant="secondary" disabled={decideAll.isPending} onClick={() => setConfirmAll(null)}>
                        Cancel
                      </Button>
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-slate-600 dark:text-slate-400">All {records.data.total} matching:</span>
                    <Button variant="secondary" disabled={busy} onClick={() => setConfirmAll("approved")}>
                      Approve all matching…
                    </Button>
                    <Button variant="secondary" disabled={busy} onClick={() => setConfirmAll("rejected")}>
                      Reject all matching…
                    </Button>
                  </div>
                ))}
              {items.length === 0 ? (
                <p>No records match these filters.</p>
              ) : (
                <>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={chosen.length === items.length}
                      onChange={(e) => setSelected(e.target.checked ? new Set(items.map(key)) : new Set())}
                    />
                    Select all on this page
                  </label>
                  <ul className="divide-y divide-slate-200 dark:divide-slate-700" aria-label="Records">
                    {items.map((item) => (
                      <li key={key(item)} className="flex items-start gap-2 py-1.5">
                        <input
                          type="checkbox"
                          aria-label={`Select ${item.record_id}`}
                          checked={selected.has(key(item))}
                          onChange={() => toggle(item)}
                        />
                        <button
                          type="button"
                          aria-current={open === key(item) ? "true" : undefined}
                          className={`flex-1 rounded px-1 text-left ${open === key(item) ? "bg-sky-50 font-semibold dark:bg-slate-800" : ""}`}
                          onClick={() => setOpen(key(item))}
                        >
                          <span className="mr-1">
                            <Badge tone={statusTone(item.status)}>{item.status}</Badge>
                          </span>
                          {item.category && <span className="mr-1 text-xs text-slate-600 dark:text-slate-400">{item.category}</span>}
                          {firstLine(item.question ?? item.text)}
                          {item.quality_flags.length + item.privacy_findings.length > 0 && (
                            <span className="ml-1">
                              <Badge tone="warn">{item.quality_flags.length + item.privacy_findings.length} flags</Badge>
                            </span>
                          )}
                        </button>
                      </li>
                    ))}
                  </ul>
                  <div className="flex items-center gap-2">
                    <Button variant="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                      Previous
                    </Button>
                    <span>
                      {offset + 1}–{offset + items.length} of {records.data.total}
                    </span>
                    <Button
                      variant="secondary"
                      disabled={offset + PAGE >= records.data.total}
                      onClick={() => setOffset(offset + PAGE)}
                    >
                      Next
                    </Button>
                  </div>
                </>
              )}
            </div>
          )}
        </Card>

        <Card title="Record">
          {detail ? (
            <RecordDetail
              item={detail}
              busy={busy}
              onDecide={decideOpen}
              onShowCluster={cluster === detail.duplicate_cluster ? undefined : (c) => changeFilter(() => setCluster(c))}
            />
          ) : (
            <p className="text-sm">Select a record to read it.</p>
          )}
        </Card>
      </div>
    </div>
  );
}

function RecordDetail({
  item,
  busy,
  onDecide,
  onShowCluster,
}: {
  item: Schemas["ReviewItem"];
  busy: boolean;
  onDecide: (status: Decision) => void;
  onShowCluster?: (cluster: string) => void;
}) {
  const decidable = item.record_type === "qa_pair" && item.status !== "quarantined";
  return (
    <article className="space-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={statusTone(item.status)}>{item.status}</Badge>
        {item.decision_stale && <Badge tone="warn">earlier decision is stale</Badge>}
        <span className="text-xs text-slate-600 dark:text-slate-400">
          {item.source_file} · {item.location}
        </span>
      </div>
      {item.record_type === "qa_pair" ? (
        <>
          <section>
            <h3 className="mb-1 font-semibold">Question</h3>
            <CodeText text={item.question ?? ""} />
          </section>
          <section>
            <h3 className="mb-1 font-semibold">Answer</h3>
            <CodeText text={item.answer ?? ""} />
          </section>
        </>
      ) : (
        <section>
          <h3 className="mb-1 font-semibold">Text block (never trains on its own)</h3>
          <CodeText text={item.text ?? ""} />
        </section>
      )}
      {item.tags.length > 0 && <p>Tags: {item.tags.join(", ")}</p>}
      {item.quality_flags.length > 0 && (
        <p>
          Quality flags:{" "}
          {item.quality_flags.map((f) => (
            <Badge key={f} tone="warn">
              {f}
            </Badge>
          ))}
        </p>
      )}
      {item.privacy_findings.length > 0 && (
        <div>
          <p className="font-medium">Privacy findings (values hidden)</p>
          <ul className="ml-4 list-disc">
            {item.privacy_findings.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </div>
      )}
      {item.duplicate_cluster && (
        <div className="flex flex-wrap items-center gap-2">
          <p>
            {item.duplicate_kind === "near"
              ? "Similar questions: other records are worded almost the same (a reworded copy, or one template with a word changed). Datasets keep them in the same split (unless your own group or thread columns say otherwise), so a copy can't inflate test results; reject any that add nothing."
              : "Duplicate: other records ask the same question."}{" "}
            <span className="font-mono text-xs">({item.duplicate_cluster})</span>
          </p>
          {onShowCluster && (
            <Button variant="secondary" onClick={() => onShowCluster(item.duplicate_cluster as string)}>
              Show only this cluster
            </Button>
          )}
        </div>
      )}
      {decidable ? (
        <div className="flex flex-wrap items-center gap-2">
          <Button disabled={busy} onClick={() => onDecide("approved")}>
            Approve
          </Button>
          <Button variant="danger" disabled={busy} onClick={() => onDecide("rejected")}>
            Reject
          </Button>
          <Button variant="secondary" disabled={busy} onClick={() => onDecide("pending_review")}>
            Back to pending
          </Button>
          <span className="text-xs text-slate-600 dark:text-slate-400">Then the next record opens.</span>
        </div>
      ) : (
        <p className="text-slate-600 dark:text-slate-400">
          {item.status === "quarantined" ? "Quarantined records can't be approved." : "Text blocks can't be approved."}
        </p>
      )}
    </article>
  );
}
