import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TOKEN_KEY } from "../api/client";
import { ROUTES } from "../App";
import { mockServer } from "../test/mockServer";
import { Sidebar } from "./Sidebar";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

beforeEach(() => window.sessionStorage.setItem(TOKEN_KEY, "t0ken"));
afterEach(() => vi.unstubAllGlobals());

describe("Sidebar", () => {
  it("shows live progress: done steps, answers waiting, training running, and the latest model", async () => {
    mockServer({
      "GET /api/sources": [{ id: "s", name: "faq", status: "ingested" }],
      "GET /api/datasets": [{ id: "ds_1" }],
      "GET /api/configs": [{ name: "c", version: 1 }],
      "GET /api/history": [{ id: "run_7", status: "succeeded", verdict: null, exports: 0 }],
      "GET /api/jobs": { jobs: [{ id: "j", type: "train", status: "running" }] },
      "POST /api/records/search": { total: 0, offset: 0, items: [], by_status: { approved: 30, pending_review: 3 } },
    });
    const onToggleOpen = vi.fn();
    wrap(<Sidebar routes={ROUTES} path="/review" dark={false} onToggleTheme={() => {}} open={false} onToggleOpen={onToggleOpen} />);
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(await within(nav).findByRole("link", { name: "Review, done, 3 waiting" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Data sources, done" })).toHaveAttribute("href", "#/sources");
    expect(await within(nav).findByRole("link", { name: "Run monitor, Running" })).toBeInTheDocument();
    expect(within(nav).getByRole("link", { name: "Evaluation, next step" })).toHaveAttribute("href", "#/evaluation?run=run_7");
    expect(within(nav).getByRole("link", { name: "Chat, not yet" })).toHaveAttribute("href", "#/chat?run=run_7");
    expect(within(nav).getByText("3/3")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Menu" }));
    expect(onToggleOpen).toHaveBeenCalledWith(true);
  });

  it("works before anything is loaded or ingested", async () => {
    mockServer({
      "GET /api/sources": [],
      "GET /api/datasets": [],
      "GET /api/configs": [],
      "GET /api/history": [],
      "GET /api/jobs": { jobs: [] },
    });
    wrap(<Sidebar routes={ROUTES} path="/" dark onToggleTheme={() => {}} open onToggleOpen={() => {}} />);
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(await within(nav).findByRole("link", { name: "Data sources, next step" })).toHaveAttribute("href", "#/sources");
    expect(within(nav).getByRole("link", { name: "Chat, not yet" })).toHaveAttribute("href", "#/chat");
    expect(screen.getByRole("button", { name: "Light theme" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Close menu" })).toHaveAttribute("aria-expanded", "true");
  });
});
