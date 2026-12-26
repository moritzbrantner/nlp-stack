// The three steps of one analysis. The first runs without a language model, so its result
// shows while the other two still download theirs.

export type StageName = "summary" | "names" | "topics";

export type Stage =
  | { status: "off" }
  | { status: "waiting" }
  | { status: "running" }
  | { status: "ready" }
  | { status: "cancelled" }
  | { status: "failed"; message: string };

export type Stages = Record<StageName, Stage>;

/** Sent by the analysis worker while an operation runs. `totalBytes` is 0 when unknown. */
export type AnalysisProgress =
  | { kind: "download"; loadedBytes: number; totalBytes: number }
  | { kind: "sentences"; done: number; total: number };

export const stageLabels: Record<StageName, string> = {
  summary: "Summary, key terms and sentences",
  names: "Names",
  topics: "Topics",
};

/** Download size of each step's program or language model, in MB. */
export const stageDownloads: Record<StageName, number> = { summary: 20, names: 135, topics: 55 };

function megabytes(bytes: number): string {
  return `${Math.round(bytes / 1_000_000)}`;
}

export function progressText(stage: StageName, progress: AnalysisProgress | null): string {
  if (progress?.kind === "download") {
    const subject = stage === "summary" ? "loading the analysis program" : "loading the language model";
    return progress.totalBytes > 0
      ? `${subject}, ${megabytes(progress.loadedBytes)} of ${megabytes(progress.totalBytes)} MB`
      : `${subject}, ${megabytes(progress.loadedBytes)} MB so far`;
  }
  if (progress?.kind === "sentences") {
    return `${progress.done} of ${progress.total} passages done`;
  }
  return "working";
}

/** An error a visitor can act on. Messages that already are one pass through. */
export function explainError(caught: unknown): string {
  const message = caught instanceof Error ? caught.message : "";
  if (/failed to fetch|networkerror|could not be loaded|dynamically imported module|importing a module|load failed/i.test(message)) {
    return "A language model or program file could not be downloaded. Check your connection, and that no blocker stops huggingface.co or cdn.jsdelivr.net, then try again.";
  }
  return message || "The analysis stopped without a reason. Try again.";
}
