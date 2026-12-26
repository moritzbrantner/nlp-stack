import type { Stage } from "./analysis-stages";
import { quietButton } from "./ExportBar";

/** What a panel shows while its step has no result. */
export function StageNotice({ stage, subject, onRetry }: { stage: Stage; subject: string; onRetry: () => void }) {
  if (stage.status === "ready") {
    return null;
  }
  if (stage.status === "waiting" || stage.status === "running") {
    return <p className="text-base text-muted">Still looking for {subject}. The progress is shown above.</p>;
  }
  const reason = {
    off: `Looking for ${subject} is switched off. Switch it on under “What to look for” and analyze again.`,
    cancelled: `The analysis was cancelled before it found ${subject}.`,
    failed: stage.status === "failed" ? stage.message : "",
  }[stage.status];
  return (
    <div className="grid justify-items-start gap-3">
      <p className="max-w-2xl text-base leading-7 text-ink" role={stage.status === "failed" ? "alert" : undefined}>{reason}</p>
      {stage.status === "off" ? null : <button className={quietButton} type="button" onClick={onRetry}>Try again</button>}
    </div>
  );
}
