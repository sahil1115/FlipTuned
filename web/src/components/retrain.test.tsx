import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TOKEN_KEY } from "../api/client";
import { mockServer } from "../test/mockServer";
import { DataChangedNotice, RetrainSection } from "./Retrain";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

beforeEach(() => {
  window.sessionStorage.setItem(TOKEN_KEY, "t0ken");
  window.location.hash = "#/";
});
afterEach(() => vi.unstubAllGlobals());

function changes(over: Record<string, unknown> = {}) {
  return {
    run_id: "run_old",
    config_name: "faq-cfg",
    dataset_id: "ds_old",
    dataset_name: "faq",
    examples_then: { train: 96, valid: 12, test: 24 },
    approved_then: 120,
    approved_now: 134,
    pending_review: 3,
    sources_now: ["faq"],
    new_sources: [],
    removed_sources: [],
    data_changed: true,
    builder_updated: false,
    up_to_date: false,
    blocked: null,
    current: "f".repeat(64),
    summary: "134 approved answers now, 120 when this run was trained (+14).",
    ...over,
  };
}

const run = (id: string, status: string) => ({ id, status, model_id: "m", archived: false, exports: 0, verdict: null });

describe("Retrain on your latest data", () => {
  it("shows what changed, asks to confirm, sends the fingerprint and opens the new run", async () => {
    const calls = mockServer({
      "GET /api/runs/run_old/data-changes": changes(),
      "POST /api/runs/run_old/retrain": { train: { run_id: "run_new" } },
    });
    wrap(<RetrainSection runId="run_old" status="succeeded" />);
    const section = await screen.findByRole("region", { name: "Retrain on your latest data" });
    expect(await within(section).findByText(/\(\+14\)/)).toBeInTheDocument();
    expect(within(section).getByText("120 then → 134 now")).toBeInTheDocument();
    expect(within(section).getByRole("link", { name: "Review the 3 waiting answers first" })).toHaveAttribute("href", "#/review");

    await userEvent.click(within(section).getByRole("button", { name: "Retrain on your latest data…" }));
    const confirm = within(section).getByRole("group", { name: "Confirm retrain" });
    expect(confirm).toHaveTextContent("saves training config faq-cfg pointing at it as its next version");
    await userEvent.click(within(confirm).getByRole("button", { name: "Yes, retrain" }));

    await vi.waitFor(() => expect(window.location.hash).toBe("#/monitor?run=run_new"));
    const sent = calls.find((c) => c.method === "POST" && c.url === "/api/runs/run_old/retrain");
    expect(JSON.parse(sent?.body ?? "{}")).toEqual({ allow_download: false, expected: "f".repeat(64) });
  });

  it("is disabled with the reason when nothing changed or the run is still training", async () => {
    mockServer({
      "GET /api/runs/run_old/data-changes": changes({ up_to_date: true, data_changed: false, pending_review: 0, summary: "Nothing changed: …" }),
    });
    const { unmount } = wrap(<RetrainSection runId="run_old" status="succeeded" />);
    expect(await screen.findByRole("button", { name: "Retrain on your latest data…" })).toBeDisabled();
    expect(screen.getByText("Nothing changed since this run, so retraining would repeat it.")).toBeInTheDocument();
    unmount();

    mockServer({ "GET /api/runs/run_old/data-changes": changes() });
    wrap(<RetrainSection runId="run_old" status="running" />);
    expect(await screen.findByRole("button", { name: "Retrain on your latest data…" })).toBeDisabled();
    expect(screen.getByText("Wait for this run to finish first.")).toBeInTheDocument();
  });

  it("shows a refusal from the server in place", async () => {
    mockServer({
      "GET /api/runs/run_old/data-changes": changes(),
      "POST /api/runs/run_old/retrain": () => ({
        status: 409,
        body: { error: { message: "Another job is using the model: job_1 (train, running); nothing was started.", hint: "Wait for it to finish." } },
      }),
    });
    wrap(<RetrainSection runId="run_old" status="succeeded" />);
    await userEvent.click(await screen.findByRole("button", { name: "Retrain on your latest data…" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, retrain" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("nothing was started");
    expect(window.location.hash).toBe("#/");
  });

  it("the dashboard notice appears only when the latest model's data changed", async () => {
    mockServer({
      "GET /api/history": [run("run_old", "succeeded")],
      "GET /api/runs/run_old/data-changes": changes(),
    });
    const { unmount } = wrap(<DataChangedNotice />);
    const notice = await screen.findByRole("region", { name: "Your data changed since your latest model" });
    expect(within(notice).getByRole("link", { name: "run_old" })).toHaveAttribute("href", "#/runs?run=run_old");
    unmount();

    // a builder update alone, or a run still training, shows nothing
    mockServer({
      "GET /api/history": [run("run_old", "succeeded")],
      "GET /api/runs/run_old/data-changes": changes({ data_changed: false, builder_updated: true }),
    });
    const quiet = wrap(<DataChangedNotice />);
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByRole("region")).toBeNull();
    quiet.unmount();
    const calls = mockServer({ "GET /api/history": [run("run_new", "running"), run("run_old", "succeeded")] });
    wrap(<DataChangedNotice />);
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByRole("region")).toBeNull();
    expect(calls.some((c) => c.url.includes("data-changes"))).toBe(false);
  });
});
