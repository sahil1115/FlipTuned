import { describe, expect, it } from "vitest";

import { type JourneyFacts, journeySteps } from "./journey";
import { navSections, sectionTitle } from "./nav";

const ROUTES = [
  { path: "/", label: "Dashboard" },
  { path: "/sources", label: "Data sources" },
  { path: "/review", label: "Review" },
  { path: "/dataset", label: "Dataset" },
  { path: "/models", label: "Models" },
  { path: "/config", label: "Training config" },
  { path: "/preflight", label: "Preflight" },
  { path: "/monitor", label: "Run monitor" },
  { path: "/evaluation", label: "Evaluation" },
  { path: "/chat", label: "Chat" },
  { path: "/runs", label: "Runs" },
  { path: "/settings", label: "Settings" },
];

const FACTS: JourneyFacts = {
  sources: 1,
  approved: 120,
  pending: 4,
  datasets: 1,
  configs: 1,
  latestConfig: { name: "quick", version: 2 },
  succeededRun: "run_1",
  latestEvaluation: "none",
  measuredBefore: false,
  exported: false,
};

function item(sections: ReturnType<typeof navSections>, path: string) {
  return sections.flatMap((s) => s.items).find((i) => i.path === path);
}

describe("navSections", () => {
  it("groups every screen into the three stages, in order", () => {
    const sections = navSections(ROUTES, { steps: null, pending: 0, training: false });
    expect(sections.map((s) => s.title)).toEqual([null, "Prepare your data", "Train", "Use your model", null]);
    expect(sections.flatMap((s) => s.items.map((i) => i.label))).toEqual(ROUTES.map((r) => r.label));
    expect(sections.every((s) => s.items.every((i) => i.state === "none" && i.href === `#${i.path}`))).toBe(true);
  });

  it("shows step states, answers waiting and the next step", () => {
    const sections = navSections(ROUTES, { steps: journeySteps(FACTS), pending: 4, training: false });
    expect(item(sections, "/sources")).toMatchObject({ state: "done", badge: null });
    expect(item(sections, "/review")).toMatchObject({ state: "done", badge: "4 waiting" });
    expect(item(sections, "/evaluation")).toMatchObject({ state: "next", badge: "Next" });
    expect(item(sections, "/chat")).toMatchObject({ state: "later", badge: null });
    expect(item(sections, "/models")?.state).toBe("none");
    const prepare = sections.find((s) => s.title === "Prepare your data");
    expect(prepare).toMatchObject({ done: 3, steps: 3 });
    expect(sections.find((s) => s.title === "Use your model")).toMatchObject({ done: 0, steps: 2 });
  });

  it("opens Evaluation and Chat on the latest model, other screens plainly", () => {
    const sections = navSections(ROUTES, { steps: journeySteps(FACTS), pending: 0, training: false });
    expect(item(sections, "/evaluation")?.href).toBe("#/evaluation?run=run_1");
    expect(item(sections, "/chat")?.href).toBe("#/chat?run=run_1");
    expect(item(sections, "/preflight")?.href).toBe("#/preflight");
    expect(item(sections, "/review")?.href).toBe("#/review");
  });

  it("marks the run monitor live while training runs", () => {
    const sections = navSections(ROUTES, { steps: null, pending: 0, training: true });
    expect(item(sections, "/monitor")).toMatchObject({ badge: "Running", live: true });
  });

  it("names the stage of each screen", () => {
    expect(sectionTitle("/review")).toBe("Prepare your data");
    expect(sectionTitle("/monitor")).toBe("Train");
    expect(sectionTitle("/chat")).toBe("Use your model");
    expect(sectionTitle("/")).toBeNull();
    expect(sectionTitle("/settings")).toBeNull();
  });
});
