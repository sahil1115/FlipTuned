// The sidebar's sections: the screens grouped by the three stages of the path from Q&A to a
// fine-tuned model, each with its step state from the journey and a live badge where useful.
import type { JourneyStep, StepState } from "./journey";

export type NavState = StepState | "none"; // "none": a screen that isn't a step (Models, Runs, ...)

export interface NavItem {
  path: string;
  label: string;
  href: string;
  state: NavState;
  badge: string | null; // e.g. "4 waiting" or "Running"
  live: boolean; // something is running there now
}

export interface NavSection {
  title: string | null;
  items: NavItem[];
  done: number; // steps done in this section
  steps: number; // steps in this section
}

export interface NavFacts {
  steps: JourneyStep[] | null; // null while loading
  pending: number; // answers waiting for review
  training: boolean; // a training job is queued or running
}

const SECTIONS: { title: string | null; paths: string[] }[] = [
  { title: null, paths: ["/"] },
  { title: "Prepare your data", paths: ["/sources", "/review", "/dataset"] },
  { title: "Train", paths: ["/models", "/config", "/preflight", "/monitor"] },
  { title: "Use your model", paths: ["/evaluation", "/chat", "/runs"] },
  { title: null, paths: ["/settings"] },
];

const STEP_FOR_PATH: Record<string, string> = {
  "/sources": "sources",
  "/review": "review",
  "/dataset": "dataset",
  "/config": "config",
  "/preflight": "train",
  "/evaluation": "evaluate",
  "/chat": "use",
};

// These screens open on the latest model when there is one, instead of an empty run picker.
const CARRY_RUN = new Set(["/evaluation", "/chat"]);

/** The section title for a screen, shown above its heading ("Train"), or null. */
export function sectionTitle(path: string): string | null {
  return SECTIONS.find((s) => s.paths.includes(path))?.title ?? null;
}

export function navSections(routes: readonly { path: string; label: string }[], facts: NavFacts): NavSection[] {
  const byPath = new Map(routes.map((r) => [r.path, r.label]));
  const stepById = new Map((facts.steps ?? []).map((s) => [s.id, s]));
  return SECTIONS.map(({ title, paths }) => {
    const items = paths
      .filter((path) => byPath.has(path))
      .map((path): NavItem => {
        const step = STEP_FOR_PATH[path] ? stepById.get(STEP_FOR_PATH[path]) : undefined;
        const href = step && CARRY_RUN.has(path) ? step.href : `#${path}`;
        let badge: string | null = null;
        let live = false;
        if (path === "/review" && facts.pending > 0) badge = `${facts.pending} waiting`;
        if (path === "/monitor" && facts.training) {
          badge = "Running";
          live = true;
        }
        if (badge === null && step?.state === "next") badge = "Next";
        return { path, label: byPath.get(path) ?? path, href, state: step?.state ?? "none", badge, live };
      });
    const stepped = items.filter((i) => i.state !== "none");
    return { title, items, done: stepped.filter((i) => i.state === "done").length, steps: stepped.length };
  }).filter((section) => section.items.length > 0);
}
