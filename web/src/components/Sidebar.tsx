// The app's navigation: the screens grouped into the three stages of the path (prepare your data,
// train, use your model), each with its live state, so every screen shows where you are and
// what comes next. On narrow screens it folds into a menu under a top bar.
import { journeySteps } from "../lib/journey";
import { type NavItem, type NavSection, navSections } from "../lib/nav";
import { useJobs } from "../lib/queries";
import { useJourneyFacts } from "../lib/useJourneyFacts";
import { Button } from "./ui";

const LIVE_JOB = new Set(["queued", "running"]);

function useNav(routes: readonly { path: string; label: string }[]): NavSection[] {
  const facts = useJourneyFacts();
  const jobs = useJobs(20);
  const training = (jobs.data?.jobs ?? []).some((job) => job.type === "train" && LIVE_JOB.has(job.status));
  return navSections(routes, {
    steps: facts ? journeySteps(facts) : null,
    pending: facts?.pending ?? 0,
    training,
  });
}

function Mark({ item }: { item: NavItem }) {
  const base = "flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold";
  if (item.state === "done") {
    return (
      <span className={`${base} bg-emerald-600 text-white`} aria-hidden="true">
        ✓
      </span>
    );
  }
  if (item.state === "next") {
    return (
      <span className={`${base} border-2 border-sky-600 dark:border-sky-400`} aria-hidden="true">
        <span className="h-2 w-2 rounded-full bg-sky-600 dark:bg-sky-400" />
      </span>
    );
  }
  if (item.state === "later") {
    return <span className={`${base} border-2 border-slate-300 dark:border-slate-600`} aria-hidden="true" />;
  }
  return <span className="h-5 w-5 shrink-0" aria-hidden="true" />;
}

function Badge({ item }: { item: NavItem }) {
  if (!item.badge) return null;
  const tone = item.live
    ? "bg-emerald-100 text-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
    : item.badge === "Next"
      ? "bg-sky-100 text-sky-900 dark:bg-sky-950 dark:text-sky-200"
      : "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200";
  return (
    <span
      aria-hidden="true" // the link's screen-reader text already says it
      className={`ml-auto inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${tone}`}
    >
      {item.live && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-600" aria-hidden="true" />}
      {item.badge}
    </span>
  );
}

const STATE_TEXT: Record<string, string> = { done: "done", next: "next step", later: "not yet" };

function Link({ item, current, onNavigate }: { item: NavItem; current: boolean; onNavigate: () => void }) {
  const extra = [STATE_TEXT[item.state], item.badge !== "Next" ? item.badge : null].filter(Boolean).join(", ");
  return (
    <a
      href={item.href}
      onClick={onNavigate}
      aria-current={current ? "page" : undefined}
      className={`flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-400 ${
        current
          ? "bg-sky-100 font-semibold text-sky-950 dark:bg-slate-800 dark:text-sky-100"
          : "text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
      }`}
    >
      <Mark item={item} />
      <span data-nav-label="">{item.label}</span>
      {extra && <span className="sr-only">, {extra}</span>}
      <Badge item={item} />
    </a>
  );
}

function Brand() {
  return (
    <span className="flex items-center gap-2 text-lg font-semibold text-slate-900 dark:text-slate-100">
      <img src="/favicon.svg" alt="" className="h-7 w-7" />
      FlipTuned
    </span>
  );
}

export function Sidebar({
  routes,
  path,
  dark,
  onToggleTheme,
  open,
  onToggleOpen,
}: {
  routes: readonly { path: string; label: string }[];
  path: string;
  dark: boolean;
  onToggleTheme: () => void;
  open: boolean;
  onToggleOpen: (open: boolean) => void;
}) {
  const sections = useNav(routes);
  const close = () => onToggleOpen(false);
  return (
    <>
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-200 bg-white px-4 py-2.5 lg:hidden dark:border-slate-800 dark:bg-slate-900">
        <Brand />
        <Button variant="secondary" aria-expanded={open} aria-controls="sidebar" onClick={() => onToggleOpen(!open)}>
          {open ? "Close menu" : "Menu"}
        </Button>
      </header>
      <aside
        id="sidebar"
        className={`${open ? "flex" : "hidden"} shrink-0 flex-col border-b border-slate-200 bg-white lg:sticky lg:top-0 lg:flex lg:h-screen lg:w-64 lg:border-b-0 lg:border-r dark:border-slate-800 dark:bg-slate-900`}
      >
        <div className="hidden px-5 pb-2 pt-5 lg:block">
          <Brand />
        </div>
        <nav aria-label="Main" className="flex-1 space-y-4 overflow-y-auto px-3 py-3">
          {sections.map((section, index) => (
            <div key={section.title ?? `section-${index}`} className={section.title ? "" : "space-y-0.5"}>
              {section.title && (
                <div className="mb-1 flex items-baseline justify-between px-2.5">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    {section.title}
                  </span>
                  {section.steps > 0 && (
                    <span className="text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
                      {section.done}/{section.steps}
                      <span className="sr-only"> steps done</span>
                    </span>
                  )}
                </div>
              )}
              <div className="space-y-0.5">
                {section.items.map((item) => (
                  <Link key={item.path} item={item} current={item.path === path} onNavigate={close} />
                ))}
              </div>
            </div>
          ))}
        </nav>
        <div className="space-y-3 border-t border-slate-200 px-5 py-4 dark:border-slate-800">
          <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            <span className="font-semibold text-emerald-700 dark:text-emerald-400">Runs on this computer only</span>
            <br />
            No retrieval at chat time
          </p>
          <Button variant="secondary" onClick={onToggleTheme} aria-pressed={dark}>
            {dark ? "Light theme" : "Dark theme"}
          </Button>
        </div>
      </aside>
    </>
  );
}
