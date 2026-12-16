import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TOKEN_KEY } from "../api/client";
import { mockServer } from "../test/mockServer";
import { Review } from "./Review";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

beforeEach(() => window.sessionStorage.setItem(TOKEN_KEY, "t0ken"));
afterEach(() => vi.unstubAllGlobals());

interface Rec {
  record_id: string;
  status: string;
}

function item(r: Rec) {
  return {
    source_id: "src_1",
    record_id: r.record_id,
    record_type: "qa_pair",
    content_hash: "h",
    status: r.status,
    ingested_status: "pending_review",
    decision_status: null,
    decision_origin: null,
    decided_at: null,
    decision_stale: false,
    category: null,
    tags: [],
    quality_flags: [],
    privacy_findings: [],
    duplicate_cluster: null,
    source_file: "qa.csv",
    location: `row ${r.record_id}`,
    question: `Question ${r.record_id}`,
    answer: `Answer ${r.record_id}`,
    text: null,
  };
}

/** A server that really applies decisions to an in-memory list of records. */
function reviewServer(count: number) {
  const records: Rec[] = Array.from({ length: count }, (_, i) => ({ record_id: `qa_${String(i + 1).padStart(3, "0")}`, status: "pending_review" }));
  const matching = (statuses: string[]) => records.filter((r) => !statuses.length || statuses.includes(r.status));
  const apply = (ids: string[], status: string) => {
    const changed = [];
    for (const r of records.filter((x) => ids.includes(x.record_id))) {
      if (r.status === status) continue;
      changed.push({ source_id: "src_1", record_id: r.record_id, previous: r.status });
      r.status = status;
    }
    return { applied: changed.length, unchanged: ids.length - changed.length, skipped: {}, skipped_records: [], changed };
  };
  const calls = mockServer({
    "GET /api/sources": [{ id: "src_1", name: "faq", status: "ingested" }],
    "POST /api/records/search": (_url: URL, sent: string) => {
      const body = JSON.parse(sent) as { filter: { statuses: string[] }; limit: number; offset: number };
      const found = matching(body.filter.statuses);
      const byStatus: Record<string, number> = {};
      for (const r of found) byStatus[r.status] = (byStatus[r.status] ?? 0) + 1;
      return { body: { total: found.length, offset: body.offset, items: found.slice(body.offset, body.offset + body.limit).map(item), by_status: byStatus } };
    },
    "POST /api/records/decisions": (_url: URL, sent: string) => {
      const body = JSON.parse(sent) as { records: { record_id: string }[]; status: string };
      return { body: apply(body.records.map((r) => r.record_id), body.status) };
    },
    "POST /api/records/decisions/matching": (_url: URL, sent: string) => {
      const body = JSON.parse(sent) as { filter: { statuses: string[] }; status: string; expected: number };
      const found = matching(body.filter.statuses);
      if (found.length !== body.expected) return { status: 400, body: { error: { message: "count changed" } } };
      return { body: apply(found.map((r) => r.record_id), body.status) };
    },
  });
  return { records, calls };
}

const openRecord = () => screen.getByRole("heading", { name: "Record" }).closest("section") as HTMLElement;

describe("Review triage", () => {
  it("decides with the keyboard, moves to the next record and undoes", async () => {
    const { records } = reviewServer(3);
    wrap(<Review />);
    await screen.findByRole("region", { name: "Records (3)" });

    await userEvent.keyboard("j");
    expect(await within(openRecord()).findByText("Question qa_001")).toBeInTheDocument();

    await userEvent.keyboard("a");
    expect(await screen.findByRole("status")).toHaveTextContent("Approved 1 record.");
    expect(records[0]?.status).toBe("approved");
    // the next record opens by itself, and the approved one leaves the pending list
    expect(await within(openRecord()).findByText("Question qa_002")).toBeInTheDocument();
    expect(await screen.findByRole("region", { name: "Records (2)" })).toBeInTheDocument();

    await userEvent.keyboard("r");
    await waitFor(() => expect(records[1]?.status).toBe("rejected"));
    expect(await within(openRecord()).findByText("Question qa_003")).toBeInTheDocument();

    // U undoes the latest decision and reopens that record
    await userEvent.keyboard("u");
    expect(await screen.findByText("Undone: rejected 1 record.")).toBeInTheDocument();
    expect(records[1]?.status).toBe("pending_review");
    expect(await within(openRecord()).findByText("Question qa_002")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Undo: approved 1 record" })).toBeInTheDocument();
  });

  it("approves every matching record across pages after a confirmation, and can undo it", async () => {
    const { records, calls } = reviewServer(60);
    wrap(<Review />);
    expect(await screen.findByText("1–50 of 60")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Approve all matching…" }));
    const dialog = screen.getByRole("alertdialog", { name: "Confirm deciding every matching record" });
    expect(dialog).toHaveTextContent("Approve all 60 records matching these filters, on every page?");
    await userEvent.click(within(dialog).getByRole("button", { name: "Yes, approve all 60" }));

    expect(await screen.findByText("No records match these filters.")).toBeInTheDocument();
    expect(records.every((r) => r.status === "approved")).toBe(true);
    const sent = calls.find((c) => c.url === "/api/records/decisions/matching");
    expect(JSON.parse(sent?.body ?? "{}")).toMatchObject({ status: "approved", expected: 60, filter: { statuses: ["pending_review"] } });
    expect(screen.getByRole("status")).toHaveTextContent("Approved 60 records.");

    await userEvent.click(screen.getByRole("button", { name: "Undo: approved 60 records" }));
    expect(await screen.findByText("1–50 of 60")).toBeInTheDocument();
    expect(records.every((r) => r.status === "pending_review")).toBe(true);
  });

  it("cancels the confirmation without changing anything", async () => {
    const { records, calls } = reviewServer(2);
    wrap(<Review />);
    await screen.findByRole("region", { name: "Records (2)" });
    await userEvent.click(screen.getByRole("button", { name: "Reject all matching…" }));
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(calls.some((c) => c.url === "/api/records/decisions/matching")).toBe(false);
    expect(records.every((r) => r.status === "pending_review")).toBe(true);
  });

  it("ignores the keys while typing in a filter, and still works after ticking a checkbox", async () => {
    const { records } = reviewServer(2);
    wrap(<Review />);
    await screen.findByRole("region", { name: "Records (2)" });
    await userEvent.click(screen.getByRole("list", { name: "Records" }).querySelector("button") as HTMLElement);
    await userEvent.type(screen.getByLabelText("Category"), "ar");
    expect(records.every((r) => r.status === "pending_review")).toBe(true);
    await userEvent.clear(screen.getByLabelText("Category"));

    await userEvent.click(screen.getByLabelText("Select qa_002"));
    await userEvent.click(screen.getByRole("list", { name: "Records" }).querySelector("button") as HTMLElement);
    await userEvent.click(screen.getByLabelText("Select qa_001"));
    await userEvent.keyboard("a");
    await waitFor(() => expect(records[0]?.status).toBe("approved"));
  });
});

describe("Review duplicate clusters", () => {
  it("explains a reworded-copy cluster and narrows the list to it, then back", async () => {
    const clusterOf: Record<string, [string, string] | undefined> = { qa_001: ["dup_abc", "near"], qa_003: ["dup_abc", "near"] };
    const all = ["qa_001", "qa_002", "qa_003"];
    const calls = mockServer({
      "GET /api/sources": [{ id: "src_1", name: "faq", status: "ingested" }],
      "POST /api/records/search": (_url: URL, sent: string) => {
        const body = JSON.parse(sent) as { filter: { duplicate_cluster: string | null } };
        const found = all.filter((id) => !body.filter.duplicate_cluster || clusterOf[id]?.[0] === body.filter.duplicate_cluster);
        const items = found.map((id) => ({
          ...item({ record_id: id, status: "pending_review" }),
          duplicate_cluster: clusterOf[id]?.[0] ?? null,
          duplicate_kind: clusterOf[id]?.[1] ?? null,
        }));
        return { body: { total: found.length, offset: 0, items, by_status: { pending_review: found.length } } };
      },
    });
    wrap(<Review />);
    await screen.findByRole("region", { name: "Records (3)" });
    await userEvent.keyboard("j");
    const detail = openRecord();
    expect(await within(detail).findByText(/Similar questions: other records are worded almost the same/)).toBeInTheDocument();

    await userEvent.click(within(detail).getByRole("button", { name: "Show only this cluster" }));
    expect(await screen.findByRole("region", { name: "Records (2)" })).toBeInTheDocument();
    const last = calls.filter((c) => c.url === "/api/records/search").at(-1);
    expect(JSON.parse(last?.body ?? "{}")).toMatchObject({ filter: { duplicate_cluster: "dup_abc" } });
    expect(screen.getByText("Showing one duplicate cluster")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Show all again" }));
    expect(await screen.findByRole("region", { name: "Records (3)" })).toBeInTheDocument();
    expect(screen.queryByText("Showing one duplicate cluster")).not.toBeInTheDocument();
  });
});
