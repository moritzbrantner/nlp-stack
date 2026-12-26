import { progressText, stageLabels, type AnalysisProgress, type Stage, type StageName, type Stages } from "./analysis-stages";
import { quietButton } from "./ExportBar";

export type RunningProgress = { stage: StageName; progress: AnalysisProgress } | null;

const stageOrder: StageName[] = ["summary", "names", "topics"];

const settledText: Record<Exclude<Stage["status"], "running">, string> = {
  off: "switched off",
  waiting: "waiting",
  ready: "ready",
  cancelled: "cancelled",
  failed: "failed",
};

/** The state of each step while an analysis runs, or of the file being read before it. */
export function RunProgress({ stages, reading, running, onCancel }: {
  stages: Stages;
  reading: string | null;
  running: RunningProgress;
  onCancel: () => void;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 rounded-lg border border-accent bg-accent-soft px-4 py-3">
      {reading ? <p className="min-w-0 [overflow-wrap:anywhere] text-sm text-ink">{reading}</p> : (
        <ul className="grid min-w-0 flex-1 gap-1 text-sm text-ink">
          {stageOrder.map((name) => {
            const { status } = stages[name];
            const progress = running?.stage === name ? running.progress : null;
            return (
              <li key={name} className={status === "running" ? "font-semibold" : ""}>
                {stageLabels[name]}: <span className="tabular-nums">{status === "running" ? progressText(name, progress) : settledText[status]}</span>
                {status === "running" ? <ProgressBar progress={progress} label={stageLabels[name]} /> : null}
              </li>
            );
          })}
        </ul>
      )}
      <button className={quietButton} type="button" onClick={onCancel}>Cancel analysis</button>
    </div>
  );
}

function ProgressBar({ progress, label }: { progress: AnalysisProgress | null; label: string }) {
  const total = progress?.kind === "download" ? progress.totalBytes : progress?.total ?? 0;
  if (!progress || total === 0) {
    return null;
  }
  const done = progress.kind === "download" ? progress.loadedBytes : progress.done;
  const percent = Math.round((done / total) * 100);
  return (
    <span
      className="mt-1 block h-2 w-full max-w-md rounded bg-line"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent}
    >
      <span className="block h-full rounded bg-accent" style={{ width: `${percent}%` }} />
    </span>
  );
}
