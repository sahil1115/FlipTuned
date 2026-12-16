import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Schemas } from "../api/client";
import { TOKEN_KEY } from "../api/client";
import { isSettled, lossChange, needsJudging, pickSpotlight, verdictView, whenWords } from "../lib/spotlight";
import { mockServer } from "../test/mockServer";
import { ActiveJob, ModelSpotlight } from "./ModelSpotlight";
import { newestEvaluation } from "./QuickJudge";

function wrap(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>);
}

beforeEach(() => {
  window.sessionStorage.setItem(TOKEN_KEY, "t0ken");
  window.location.hash = "#/";
});
afterEach(() => vi.unstubAllGlobals());

type Run = Schemas["RunSummary"];

function run(over: Partial<Run> = {}): Run {
  return {
    id: "run_new",
    status: "succeeded",
    model_id: "qwen-coder-1.5b",
    backend: "mlx",
    device: "metal",
    precision: "bf16",
    dataset_id: "ds_new",
    config_name: "faq",
    config_version: 2,
    created_at: "2026-12-11T09:00:00+00:00",
    archived: false,
    best_eval_loss: 1.25,
    verdict: null,
    evaluations: 0,
    exports: 0,
    method: "sft",
    ...over,
  };
}

function verdict(over: Partial<NonNullable<Run["verdict"]>> = {}): NonNullable<Run["verdict"]> {
  return {
    evaluation_id: "ev_1",
    verdict: "accepted",
    test_items: 20,
    judged: 20,
    wins: 14,
    losses: 2,
    ties: 4,
    sign_test_p: 0.002,
    scored_at: "2026-12-11T10:00:00+00:00",
    ...over,
  };
}

const MONITOR = {
  points: [
    { step: 1, loss: 2.0, eval_loss: null, learning_rate: null, job_id: "j" },
    { step: 2, loss: 1.5, eval_loss: 1.25, learning_rate: null, job_id: "j" },
  ],
  best: { step: 2, eval_loss: 1.25, final: true },
  step: 2,
  max_steps: 2,
  result: { peak_memory_gb: 3.2, steps_done: 2 },
};

describe("spotlight logic", () => {
  it("picks the newest finished, unarchived run and the one before it", () => {
    const runs = [run({ id: "running", status: "running" }), run({ id: "gone", archived: true }), run({ id: "a" }), run({ id: "failed", status: "failed" }), run({ id: "b" })];
    const picked = pickSpotlight(runs);
    expect(picked.run?.id).toBe("a");
    expect(picked.previous?.id).toBe("b");
    expect(pickSpotlight([run({ status: "failed" })]).run).toBeNull();
  });

  it("says in plain words whether fine-tuning helped, and what to do next", () => {
    expect(verdictView(run())).toMatchObject({ headline: "Not measured yet", action: { label: "Measure it", href: "#/evaluation?run=run_new" }, split: null });
    expect(verdictView(run({ evaluations: 1 })).action.label).toBe("Continue the evaluation");
    const good = verdictView(run({ verdict: verdict() }));
    expect(good).toMatchObject({ tone: "good", headline: "Fine-tuning helped", split: { wins: 14, ties: 4, losses: 2 } });
    expect(good.detail).toBe("It won 14, lost 2 and tied 4 of 20 blind comparisons with the base model.");
    const bad = verdictView(run({ verdict: verdict({ verdict: "rejected", wins: 3, losses: 12, ties: 5 }) }));
    expect(bad).toMatchObject({ tone: "bad", headline: "Fine-tuning didn't help enough", action: { label: "See what it lost", href: "#/evaluation?run=run_new&eval=ev_1" } });
    const partial = verdictView(run({ verdict: verdict({ verdict: "inconclusive", judged: 5, wins: 3, losses: 1, ties: 1 }) }));
    expect(partial).toMatchObject({ headline: "Not enough judged yet", action: { label: "Finish judging" } });
    expect(partial.detail).toContain("5 of 20 test answers judged");
    expect(verdictView(run({ verdict: verdict({ verdict: "inconclusive", judged: 0, wins: 0, losses: 0, ties: 0 }) })).split).toBeNull();
    expect(verdictView(run({ verdict: verdict({ verdict: "inconclusive", wins: 9, losses: 6, ties: 5 }) })).headline).toBe("No clear difference yet");
  });

  it("compares the best validation loss with the run before", () => {
    expect(lossChange(run({ best_eval_loss: 1.2 }), run({ best_eval_loss: 1.5 }))).toEqual({ text: "0.30 lower than the run before", better: true });
    expect(lossChange(run({ best_eval_loss: 1.5002 }), run({ best_eval_loss: 1.5 }))).toEqual({ text: "0.0002 higher than the run before", better: false });
    expect(lossChange(run(), run({ best_eval_loss: 1.25 }))?.text).toBe("Same as the run before");
    expect(lossChange(run(), null)).toBeNull();
    expect(lossChange(run({ best_eval_loss: null }), run())).toBeNull();
  });

  it("writes times as today / yesterday / a date", () => {
    const now = new Date(2026, 11, 11, 15, 0);
    expect(whenWords(new Date(2026, 11, 11, 9, 5).toISOString(), now)).toMatch(/^today /);
    expect(whenWords(new Date(2026, 11, 10, 9, 5).toISOString(), now)).toMatch(/^yesterday /);
    expect(whenWords(new Date(2026, 9, 31, 9, 5).toISOString(), now)).toMatch(/31.*, /);
    expect(whenWords("not a date", now)).toBe("not a date");
  });
});

describe("ModelSpotlight", () => {
  it("shows the newest model's verdict, its blind comparisons and the next actions", async () => {
    mockServer({
      "GET /api/history": [run({ verdict: verdict(), evaluations: 1 }), run({ id: "run_old", best_eval_loss: 1.5 })],
      "GET /api/runs/run_new/monitor": MONITOR,
    });
    wrap(<ModelSpotlight />);
    await screen.findByRole("heading", { level: 3 });
    const card = screen.getByRole("region", { name: "Your model" });
    expect(within(card).getByRole("heading", { level: 3 })).toHaveTextContent("Good: Fine-tuning helped");
    expect(within(card).getByRole("img", { name: /Blind comparisons out of 20\. Fine-tuned better: 14, Tie: 4, Base model better: 2/ })).toBeInTheDocument();
    expect(within(card).getByRole("link", { name: /Chat with this model/ })).toHaveAttribute("href", "#/chat?run=run_new");
    expect(within(card).getByRole("link", { name: "Compare with the run before" })).toHaveAttribute("href", "#/runs?compare=run_old%2Crun_new");
    expect(within(card).getByRole("link", { name: "Export or retrain" })).toHaveAttribute("href", "#/runs?run=run_new");
    // Chatting is the header's action, so the verdict links to the evidence instead.
    expect(within(card).getByRole("link", { name: /See the evaluation/ })).toHaveAttribute("href", "#/evaluation?run=run_new&eval=ev_1");
    expect(within(card).getByText(/0\.25 lower than the run before/)).toBeInTheDocument();
    expect(await within(card).findByText("3.2 GB")).toBeInTheDocument();
  });

  it("asks to measure a model that was never evaluated, and shows nothing without a finished run", async () => {
    mockServer({ "GET /api/history": [run()], "GET /api/runs/run_new/monitor": MONITOR });
    const { unmount } = wrap(<ModelSpotlight />);
    await screen.findByText("Not measured yet");
    const card = screen.getByRole("region", { name: "Your model" });
    expect(within(card).getByText("Not measured yet")).toBeInTheDocument();
    expect(within(card).getByRole("link", { name: /Measure it/ })).toHaveAttribute("href", "#/evaluation?run=run_new");
    expect(within(card).queryByRole("link", { name: "Compare with the run before" })).toBeNull();
    unmount();

    mockServer({ "GET /api/history": [run({ status: "running" })] });
    const { container } = wrap(<ModelSpotlight />);
    await vi.waitFor(() => expect(container.querySelector("[aria-busy]")).toBeNull());
    expect(container).toBeEmptyDOMElement();
  });
});

describe("ActiveJob", () => {
  const job = {
    id: "job_1",
    type: "train",
    status: "running",
    progress: 0.1,
    detached: true,
    holds_model_lock: true,
    pid: 1,
    created_at: "",
    started_at: null,
    finished_at: null,
    error_summary: null,
    run_id: "run_live",
    events_path: null,
    log_path: null,
  };

  it("shows a running training job live with its step, and nothing when idle", async () => {
    mockServer({ "GET /api/runs/run_live/monitor": { ...MONITOR, step: 30, max_steps: 120, eta_s: null, eta_at: null } });
    const { unmount } = wrap(<ActiveJob jobs={[job]} />);
    const strip = await screen.findByRole("region", { name: "Active job" });
    expect(await within(strip).findByText(/Step 30 of 120/)).toBeInTheDocument();
    expect(within(strip).getByRole("progressbar", { name: "Job progress" })).toHaveAttribute("aria-valuenow", "25");
    expect(within(strip).getByRole("link", { name: "Open the run monitor" })).toHaveAttribute("href", "#/monitor?run=run_live");
    unmount();

    const idle = wrap(<ActiveJob jobs={[{ ...job, status: "succeeded" }]} />);
    expect(idle.container).toBeEmptyDOMElement();
  });

  it("names other jobs in plain words", () => {
    wrap(<ActiveJob jobs={[{ ...job, type: "build_dataset", run_id: null, status: "queued", progress: null }]} />);
    const strip = screen.getByRole("region", { name: "Active job" });
    expect(within(strip).getByText(/Waiting to start: Building a dataset/)).toBeInTheDocument();
    expect(within(strip).queryByRole("link")).toBeNull();
  });
});

describe("judging on the dashboard", () => {
  const unsettled = () => verdict({ verdict: "inconclusive", test_items: 2, judged: 0, wins: 0, losses: 0, ties: 0 });
  const info = (over: Partial<Schemas["EvaluationInfo"]> = {}): Schemas["EvaluationInfo"] => ({
    id: "ev_1",
    run_id: "run_new",
    status: "ready",
    verdict: "inconclusive",
    eval_dir: "",
    job_id: null,
    created_at: "2026-12-11T10:00:00+00:00",
    updated_at: "2026-12-11T10:00:00+00:00",
    total: 2,
    judged: 0,
    base_wins: 0,
    ...over,
  });
  const pair = (n: number) => ({
    evaluation_id: "ev_1",
    item_id: `item_${n}`,
    position: n,
    category: "python",
    question: `Question ${n}?`,
    reference: n === 2 ? null : "The approved answer", // pair 2: one of your own extra questions
    answer_a: `First answer ${n}`,
    answer_b: `Second answer ${n}`,
    judgement: null,
  });

  it("knows which verdicts are settled and when judging is still to do", () => {
    expect(isSettled(null)).toBe(false);
    expect(isSettled(verdict())).toBe(true);
    expect(isSettled(verdict({ verdict: "rejected", judged: 3 }))).toBe(true);
    expect(isSettled(unsettled())).toBe(false);
    expect(isSettled(verdict({ verdict: "inconclusive" }))).toBe(true);
    expect(needsJudging(run())).toBe(false);
    expect(needsJudging(run({ evaluations: 1 }))).toBe(true);
    expect(needsJudging(run({ verdict: unsettled(), evaluations: 1 }))).toBe(true);
    expect(needsJudging(run({ verdict: verdict(), evaluations: 1 }))).toBe(false);
    expect(newestEvaluation([info({ id: "old", created_at: "2026-12-01" }), info({ id: "new", created_at: "2026-12-02" })])?.id).toBe("new");
  });

  it("judges blind pairs in the card, with clicks and keys, then scores for the verdict", async () => {
    const judged: { item_id: string; judgement: string }[] = [];
    const calls = mockServer({
      "GET /api/history": [run({ verdict: unsettled(), evaluations: 1 })],
      "GET /api/runs/run_new/monitor": MONITOR,
      "GET /api/runs/run_new/evaluations": [info()],
      "GET /api/evaluations/ev_1/pairs": () => ({
        body: { evaluation_id: "ev_1", total: 2, judged: judged.length, pair: judged.length < 2 ? pair(judged.length + 1) : null },
      }),
      "POST /api/evaluations/ev_1/judgements": (_url: URL, body: string) => {
        judged.push(JSON.parse(body));
        return { body: { evaluation_id: "ev_1", item_id: "x", judgement: "A", judged: judged.length, total: 2 } };
      },
      "POST /api/evaluations/ev_1/score": { verdict: "inconclusive" },
    });
    wrap(<ModelSpotlight />);
    const card = await screen.findByRole("region", { name: "Judge the answers" });
    expect(await within(card).findByText("Question 1?")).toBeInTheDocument();
    expect(within(card).getByText("Approved answer (reference)")).toBeInTheDocument();
    expect(within(card).getByRole("region", { name: "Answer A" })).toHaveTextContent("First answer 1");
    expect(within(card).getByRole("status")).toHaveTextContent("0 of 2 judged");
    expect(within(card).getByRole("link", { name: "Open the full review" })).toHaveAttribute("href", "#/evaluation?run=run_new&eval=ev_1");

    await userEvent.click(within(card).getByRole("button", { name: /A is better/ }));
    expect(await within(card).findByText("Question 2?")).toBeInTheDocument();
    expect(judged).toEqual([{ item_id: "item_1", judgement: "A" }]);
    expect(within(card).getByText(/Your own question: there's no approved answer/)).toBeInTheDocument();
    expect(within(card).queryByText("Approved answer (reference)")).toBeNull();

    // Keys only judge while focus is inside the card.
    (document.activeElement as HTMLElement | null)?.blur();
    await userEvent.keyboard("2");
    expect(judged).toHaveLength(1);
    within(card).getByRole("region", { name: "Answer B" }).querySelector<HTMLElement>("[tabindex]")?.focus();
    await userEvent.keyboard("2");
    expect(await within(card).findByText("Every pair is judged")).toBeInTheDocument();
    expect(judged[1]).toEqual({ item_id: "item_2", judgement: "B" });
    await vi.waitFor(() => expect(calls.filter((c) => c.method === "POST" && c.url === "/api/evaluations/ev_1/score")).toHaveLength(1), { timeout: 5_000 });
  });

  it("shows the answers being written while the evaluation job runs", async () => {
    mockServer({
      "GET /api/history": [run({ evaluations: 1 })],
      "GET /api/runs/run_new/monitor": MONITOR,
      "GET /api/runs/run_new/evaluations": [info({ status: "running", job_id: null })],
    });
    wrap(<ModelSpotlight />);
    const card = await screen.findByRole("region", { name: "Judge the answers" });
    expect(within(card).getByRole("heading", { level: 3 })).toHaveTextContent("Writing the answers to compare");
  });

  it("falls back to the plain verdict panel when no evaluation can be judged", async () => {
    mockServer({
      "GET /api/history": [run({ evaluations: 1 })],
      "GET /api/runs/run_new/monitor": MONITOR,
      "GET /api/runs/run_new/evaluations": [info({ status: "failed" })],
    });
    wrap(<ModelSpotlight />);
    expect(await screen.findByRole("heading", { level: 3 })).toHaveTextContent("Being measured");
    expect(screen.queryByRole("region", { name: "Judge the answers" })).toBeNull();
  });
});
