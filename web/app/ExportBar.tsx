"use client";

import { useState } from "react";

import { downloadExport, exportFileName, type ExportFile } from "./result-exports";

export const quietButton =
  "min-h-11 rounded-md border border-line bg-surface px-3 py-2 text-sm font-semibold text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-50";

export function CopyButton({ label, content }: { label: string; content: () => string }) {
  const [state, setState] = useState<"idle" | "copied" | "blocked">("idle");

  async function copy() {
    try {
      await navigator.clipboard.writeText(content());
      setState("copied");
    } catch {
      setState("blocked");
    }
  }

  return (
    <>
      <button className={quietButton} type="button" onBlur={() => setState("idle")} onClick={() => void copy()}>
        {state === "copied" ? "Copied" : label}
      </button>
      <span className={state === "blocked" ? "text-sm text-red-800" : "sr-only"} role="status">
        {state === "copied" ? "Copied to the clipboard." : null}
        {state === "blocked" ? "The browser blocked copying. Download the file instead." : null}
      </span>
    </>
  );
}

/** Copy and download for one result. `part` names the result in the file name. */
export function ExportBar({ sourceLabel, part, copyLabel, copy, files }: {
  sourceLabel: string;
  part: string;
  copyLabel: string;
  copy: () => string;
  files: ExportFile[];
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <CopyButton label={copyLabel} content={copy} />
      {files.map((file) => (
        <button
          key={file.extension}
          className={quietButton}
          type="button"
          onClick={() => downloadExport(file, exportFileName(sourceLabel, part, file.extension))}
        >
          Download {file.extension.toUpperCase()}
        </button>
      ))}
    </div>
  );
}
