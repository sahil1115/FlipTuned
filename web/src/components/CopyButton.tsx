// Copies a piece of text (a command) to the clipboard and says so. If the browser refuses, the
// text is still on screen to select by hand, and the button says that instead.
import { useState } from "react";
import { Button } from "./ui";

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("copied");
    } catch {
      setState("failed");
    }
  };
  return (
    <span className="inline-flex items-center gap-2">
      <Button variant="secondary" onClick={() => void copy()}>
        {label}
      </Button>
      <span role="status" className="text-xs text-slate-600 dark:text-slate-400">
        {state === "copied" ? "Copied" : state === "failed" ? "Couldn't copy; select the text instead" : ""}
      </span>
    </span>
  );
}
