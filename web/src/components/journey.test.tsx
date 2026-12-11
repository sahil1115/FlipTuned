import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TOKEN_KEY } from "../api/client";
import { mockServer } from "../test/mockServer";
import { Journey } from "./Journey";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

beforeEach(() => window.sessionStorage.setItem(TOKEN_KEY, "t0ken"));
afterEach(() => vi.unstubAllGlobals());

describe("Journey", () => {
  it("guides a new user to add Q&A first, without asking for record counts", async () => {
    const calls = mockServer({
      "GET /api/sources": [],
      "GET /api/datasets": [],
      "GET /api/configs": [],
      "GET /api/history": [],
    });
    wrap(<Journey />);
    expect(await screen.findByRole("heading", { name: "Next: Add your Q&A" })).toBeInTheDocument();
    const hero = screen.getByRole("region", { name: "Your path to a fine-tuned model" });
    expect(within(hero).getByRole("link", { name: /Add your Q&A files/ })).toHaveAttribute("href", "#/sources");
    expect(within(hero).getByText("0 of 7 steps done")).toBeInTheDocument();
    expect(within(hero).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "0");
    expect(calls.some((c) => c.url === "/api/records/search")).toBe(false);
  });

  it("marks finished steps and points at the next one", async () => {
    mockServer({
      "GET /api/sources": [{ id: "s", name: "faq", kind: "folder", root_path: "/d", status: "ingested", updated_at: "t" }],
      "GET /api/datasets": [{ id: "ds_1", name: "d", status: "ready" }],
      "GET /api/configs": [],
      "GET /api/history": [],
      "POST /api/records/search": { total: 0, offset: 0, items: [], by_status: { approved: 120, pending_review: 4 } },
    });
    wrap(<Journey />);
    expect(await screen.findByRole("heading", { name: "Next: Choose how to train" })).toBeInTheDocument();
    expect(await screen.findByText("3 of 7 steps done")).toBeInTheDocument();
    const steps = screen.getByRole("list", { name: "Steps" });
    const current = within(steps).getAllByRole("listitem").find((li) => li.getAttribute("aria-current") === "step");
    expect(current).toHaveTextContent("Choose how to train");
    expect(within(steps).getByText("120 approved answers · 4 waiting")).toBeInTheDocument();
  });

  it("doesn't count records for a folder that is scanned but not ingested yet", async () => {
    const calls = mockServer({
      "GET /api/sources": [{ id: "s", name: "faq", status: "scanned" }],
      "GET /api/datasets": [],
      "GET /api/configs": [],
      "GET /api/history": [],
    });
    wrap(<Journey />);
    expect(await screen.findByRole("heading", { name: "Next: Approve answers" })).toBeInTheDocument();
    expect(calls.some((c) => c.url === "/api/records/search")).toBe(false);
  });

  it("celebrates a finished path and offers chat", async () => {
    const run = { id: "run_1", status: "succeeded", verdict: { verdict: "accepted" }, exports: 1 };
    mockServer({
      "GET /api/sources": [{ id: "s", name: "faq", status: "ingested" }],
      "GET /api/datasets": [{ id: "ds_1" }],
      "GET /api/configs": [{ name: "c", version: 1 }],
      "GET /api/history": [run],
      "POST /api/records/search": { total: 0, offset: 0, items: [], by_status: { approved: 10 } },
    });
    wrap(<Journey />);
    expect(await screen.findByRole("heading", { name: "Your model is ready" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Chat with your model/ })).toHaveAttribute("href", "#/chat?run=run_1");
  });
});
