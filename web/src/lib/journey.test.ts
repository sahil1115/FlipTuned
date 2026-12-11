import { describe, expect, it } from "vitest";

import { type JourneyFacts, journeySteps } from "./journey";

const EMPTY: JourneyFacts = {
  sources: 0,
  approved: 0,
  pending: 0,
  datasets: 0,
  configs: 0,
  latestConfig: null,
  succeededRun: null,
  latestEvaluation: "none",
  measuredBefore: false,
  exported: false,
};

const states = (facts: JourneyFacts) => journeySteps(facts).map((s) => s.state);

describe("journey", () => {
  it("starts with adding Q&A as the one next step", () => {
    expect(states(EMPTY)).toEqual(["next", "later", "later", "later", "later", "later", "later"]);
    expect(journeySteps(EMPTY)[0]).toMatchObject({ href: "#/sources", action: "Add your Q&A files" });
  });

  it("points at review with the pending count once data is in", () => {
    const steps = journeySteps({ ...EMPTY, sources: 2, pending: 9 });
    expect(steps.map((s) => s.state).slice(0, 2)).toEqual(["done", "next"]);
    expect(steps[1]).toMatchObject({ action: "Review 9 answers", detail: "9 waiting for your review", href: "#/review" });
  });

  it("sends training to preflight for the latest saved config", () => {
    const facts = { ...EMPTY, sources: 1, approved: 120, datasets: 1, configs: 1, latestConfig: { name: "base", version: 3 } };
    const train = journeySteps(facts)[4]!;
    expect(train.state).toBe("next");
    expect(train.href).toBe("#/preflight?config=base&version=3");
  });

  it("links evaluation and chat to the newest model, and finishes when exported", () => {
    const facts: JourneyFacts = { ...EMPTY, sources: 1, approved: 1, datasets: 1, configs: 1, succeededRun: "run_2", latestEvaluation: "scored" };
    const steps = journeySteps(facts);
    expect(steps[5]).toMatchObject({ state: "done", href: "#/evaluation?run=run_2", detail: "Blind review done; verdict recorded" });
    expect(steps[6]).toMatchObject({ state: "next", href: "#/chat?run=run_2" });
    expect(states({ ...facts, exported: true }).every((s) => s === "done")).toBe(true);
  });

  it("asks to measure the newest model even when an older one has a verdict", () => {
    // After a retrain: the earlier model was measured and exported, the new one not yet.
    const facts: JourneyFacts = { ...EMPTY, sources: 1, approved: 1, datasets: 1, configs: 1, succeededRun: "run_new", measuredBefore: true, exported: true };
    const steps = journeySteps(facts);
    expect(steps[5]).toMatchObject({
      state: "next",
      detail: "Your newest model isn't measured yet",
      action: "Evaluate the newest model",
      href: "#/evaluation?run=run_new",
    });
    expect(steps[6]!.state).toBe("done");
    expect(journeySteps({ ...facts, latestEvaluation: "started" })[5]).toMatchObject({ state: "next", action: "Finish the evaluation" });
    expect(journeySteps({ ...facts, measuredBefore: false })[5]).toMatchObject({ action: "Evaluate the model", detail: "Compare against the base model, blind" });
  });

  it("marks only the first unfinished step as next, even with later steps done", () => {
    const facts = { ...EMPTY, sources: 1, approved: 5, datasets: 0, configs: 2 };
    expect(states(facts)).toEqual(["done", "done", "next", "done", "later", "later", "later"]);
  });
});
