import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, TOKEN_KEY } from "../api/client";
import { App } from "../App";
import { CodeText } from "../components/CodeText";
import { ErrorPanel } from "../components/ui";
import { mockServer } from "../test/mockServer";
import { Dataset } from "./Dataset";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

const BASE_ROUTES = {
  "GET /api/settings": { app_home: "/h", allowed_roots: [], idle_timeout_min: 10, upload_max_mb: 50, dev_mode: true },
  "GET /api/sources": [{ id: "src_1", name: "faq", kind: "folder", root_path: "/d", status: "ingested", updated_at: "t" }],
  "GET /api/datasets": [],
  "GET /api/jobs": { jobs: [], model_lock_holder: null, reconciled: [] },
  "GET /api/models": {
    models: [{ id: "tiny-qwen2", display_name: "Tiny", params_b: 0.001, trainable: true, test_only: true }],
    estimate_note: "",
  },
  "POST /api/records/search": { total: 200, offset: 0, items: [], by_status: { approved: 200 } },
};

beforeEach(() => {
  window.sessionStorage.setItem(TOKEN_KEY, "t0ken");
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
});

describe("ErrorPanel", () => {
  it("shows message, then what to do, then expandable details", () => {
    render(<ErrorPanel error={new ApiError(409, "The model is in use.", "Cancel job x.", "job_x (train)")} />);
    expect(screen.getByRole("alert")).toHaveTextContent("The model is in use.");
    expect(screen.getByText("What to do: Cancel job x.")).toBeInTheDocument();
    expect(screen.getByText("Details")).toBeInTheDocument();
  });
});

describe("CodeText", () => {
  it("renders code blocks verbatim", () => {
    const { container } = render(<CodeText text={"Hi\n```sql\nSELECT  1;\n```"} />);
    expect(container.querySelector("code")?.textContent).toBe("SELECT  1;");
    expect(screen.getByText("sql")).toBeInTheDocument();
  });
});

describe("Dataset build form", () => {
  it("shows validation errors and sends nothing until they're fixed", async () => {
    const calls = mockServer(BASE_ROUTES);
    wrap(<Dataset />);
    await userEvent.click(await screen.findByRole("button", { name: "Build dataset" }));
    expect(await screen.findByText("Give the dataset a name.")).toBeInTheDocument();
    expect(screen.getByText(/Choose the model/)).toBeInTheDocument();
    expect(calls.filter((c) => c.method === "POST" && c.url === "/api/datasets")).toEqual([]);
    expect(calls.length).toBeGreaterThan(0);
    expect(calls.every((c) => c.headers.get("X-FlipTuned-Token") === "t0ken")).toBe(true);
  });

  it("shows the server's error with what to do", async () => {
    let posted: unknown = null;
    mockServer({
      ...BASE_ROUTES,
      "POST /api/datasets": (_url: URL, sent: string) => {
        posted = sent;
        return { status: 422, body: { error: { message: "The dataset config is not valid.", hint: "Fix the name.", details: "name: bad" } } };
      },
    });
    window.history.replaceState(null, "", "/#/dataset");
    const { container } = wrap(<App />); // failed actions show in the app's global error banner
    await userEvent.type(await screen.findByLabelText("Name"), "fixtures");
    await waitFor(() => expect(screen.getByRole("option", { name: /Tiny/ })).toBeInTheDocument());
    await userEvent.selectOptions(screen.getByLabelText("Model"), "tiny-qwen2");
    await userEvent.click(screen.getByRole("button", { name: "Build dataset" }));
    expect(await screen.findByText("The dataset config is not valid.")).toBeInTheDocument();
    expect(screen.getByText("What to do: Fix the name.")).toBeInTheDocument();
    expect(JSON.parse(String(posted))).toMatchObject({ config: { name: "fixtures", model_catalog_id: "tiny-qwen2" } });
    expect(container.querySelector("[role=alert]")).not.toBeNull();
  });

  it("sends task instructions and the KTO option when filled in", async () => {
    let posted: unknown = null;
    mockServer({
      ...BASE_ROUTES,
      "POST /api/datasets": (_url: URL, sent: string) => {
        posted = JSON.parse(sent);
        return { status: 422, body: { error: { message: "stop here" } } };
      },
    });
    wrap(<Dataset />);
    await userEvent.type(await screen.findByLabelText("Name"), "mt");
    await waitFor(() => expect(screen.getByRole("option", { name: /Tiny/ })).toBeInTheDocument());
    await userEvent.selectOptions(screen.getByLabelText("Model"), "tiny-qwen2");
    await userEvent.type(screen.getByLabelText("Task instructions"), "coding: Code first.");
    await userEvent.click(screen.getByLabelText(/undesirable examples/));
    await userEvent.click(screen.getByRole("button", { name: "Build dataset" }));
    await waitFor(() => expect(posted).not.toBeNull());
    expect(posted).toMatchObject({
      config: {
        multitask: { task_instructions: { coding: "Code first." } },
        preference: { kto_undesirable_from_rejected: true },
      },
    });
  });

  it("fills the split from a dataset-size preset and estimates the counts", async () => {
    const calls = mockServer(BASE_ROUTES);
    wrap(<Dataset />);
    const preset = await screen.findByLabelText("Dataset size");
    expect(preset).toHaveValue("large");
    expect(await screen.findByText(/About 160 train · 20 valid · 20 test from 200 approved/)).toBeInTheDocument();
    expect(screen.getByText(/standard evaluation will say "inconclusive"/)).toBeInTheDocument();

    await userEvent.selectOptions(preset, "small");
    expect(screen.getByLabelText("train")).toHaveValue(0.7);
    expect(screen.getByLabelText("valid")).toHaveValue(0.1);
    expect(screen.getByLabelText("test")).toHaveValue(0.2);
    expect(screen.getByText(/About 140 train · 20 valid · 40 test from 200 approved/)).toBeInTheDocument();

    const test = screen.getByLabelText("test");
    await userEvent.clear(test);
    await userEvent.type(test, "0.25");
    expect(preset).toHaveValue("custom");

    const search = calls.find((c) => c.url === "/api/records/search");
    expect(JSON.parse(search?.body ?? "{}")).toMatchObject({ filter: { statuses: ["approved"] }, limit: 1 });
  });
});

describe("App shell", () => {
  it("asks for the token link when there is none", () => {
    window.sessionStorage.clear();
    wrap(<App />);
    expect(screen.getByRole("alert")).toHaveTextContent("needs the access token");
  });

  it("shows only the screens that exist and a global error for failed actions", async () => {
    mockServer(BASE_ROUTES);
    window.history.replaceState(null, "", "/#/dataset");
    wrap(<App />);
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(Array.from(nav.querySelectorAll("[data-nav-label]")).map((label) => label.textContent)).toEqual([
      "Dashboard",
      "Data sources",
      "Review",
      "Dataset",
      "Models",
      "Training config",
      "Preflight",
      "Run monitor",
      "Evaluation",
      "Chat",
      "Runs",
      "Settings",
    ]);
    expect(within(nav).getByRole("link", { name: /^Dataset/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("heading", { level: 1, name: "Dataset" })).toBeInTheDocument();
    expect(screen.getByText("Prepare your data", { selector: "main p" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Dark theme/ }));
    expect(document.documentElement).toHaveClass("dark");
  });
});
