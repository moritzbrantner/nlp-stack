import { ExportBar } from "./ExportBar";
import { asArray, asRecord, asRecordArray, formatPercent, stringValue, type JsonRecord } from "./report-values";
import { csv } from "./result-exports";

type TopicSentence = { number: number; text: string; topic: number | null; change: number };

/** Sentences in reading order; `topic` is set for groups of at least two sentences. */
function topicSentences(semantic: JsonRecord | null): TopicSentence[] {
  const units = new Map(asRecordArray(semantic?.units).map((unit) => [unit.id, unit]));
  const groups = asRecordArray(semantic?.clusters).filter((cluster) => asArray(cluster.memberUnitIds).length > 1);
  const topics = new Map(groups.map((cluster, index) => [cluster.id, index + 1]));
  return asRecordArray(semantic?.timeline).map((point, index) => ({
    number: index + 1,
    text: stringValue(units.get(point.unitId)?.text, ""),
    topic: topics.get(point.clusterId) ?? null,
    change: typeof point.semanticShift === "number" ? point.semanticShift : 0,
  }));
}

export function TopicsPanel({ semanticReport, sourceLabel, language }: {
  semanticReport: JsonRecord;
  sourceLabel: string;
  language: string | null;
}) {
  const semantic = asRecord(semanticReport.semantic);
  const sentences = topicSentences(semantic);
  const topicCount = Math.max(0, ...sentences.map((sentence) => sentence.topic ?? 0));
  const topics = Array.from({ length: topicCount }, (_, index) => sentences.filter((sentence) => sentence.topic === index + 1));
  const alone = sentences.filter((sentence) => sentence.topic === null);

  return (
    <div className="grid gap-6">
      <div>
        <h3 className="text-xl font-semibold text-ink">Topics</h3>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          Sentences that say similar things, even with different words and in different places.
          {language && language !== "en" ? " The language model behind this was trained mostly on English, so expect weaker groups here." : null}
        </p>
      </div>
      {topics.length > 0 ? (
        <>
          <ExportBar
            sourceLabel={sourceLabel}
            part="topics"
            copyLabel="Copy topics"
            copy={() => topics.map((topic, index) => `Topic ${index + 1}\n${topic.map((sentence) => `- ${sentence.text}`).join("\n")}`).join("\n\n")}
            files={[{
              extension: "csv",
              content: () => csv([
                ["sentence", "topic", "change from the sentence before", "text"],
                ...sentences.map((sentence) => [sentence.number, sentence.topic ?? "", sentence.change.toFixed(3), sentence.text]),
              ]),
            }]}
          />
          <ol className="grid gap-4 lg:grid-cols-2">
            {topics.map((topic, index) => (
              <li key={topic[0]?.number} className="rounded-lg border border-line bg-surface p-4">
                <h4 className="text-base font-semibold text-ink">Topic {index + 1}, {topic.length} sentences</h4>
                <ul className="mt-2 grid gap-3">
                  {topic.map((sentence) => (
                    <li key={sentence.number} className="grid grid-cols-[2rem_minmax(0,1fr)] text-base leading-7 text-ink">
                      <span className="text-sm leading-7 text-muted" title={`Sentence ${sentence.number}`}>{sentence.number}</span>
                      <span className="[overflow-wrap:anywhere]">{sentence.text}</span>
                    </li>
                  ))}
                </ul>
              </li>
            ))}
          </ol>
        </>
      ) : (
        <p className="max-w-3xl text-base leading-7 text-ink">
          No two sentences are close enough in meaning to form a topic. That is normal for a short text, or one that keeps moving on.
        </p>
      )}
      {topics.length > 0 && alone.length > 0 ? (
        <p className="text-sm text-muted">{alone.length} of {sentences.length} sentences belong to no topic.</p>
      ) : null}
      <details className="rounded-md border border-line bg-surface px-4">
        <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">Where the subject changes, sentence by sentence</summary>
        <div className="pb-4">
          <p className="max-w-3xl text-sm leading-6 text-muted">
            The bar shows how far each sentence moves from the meaning of the one before. A long bar suggests a new subject.
          </p>
          <ol className="mt-3">
            {sentences.map((sentence) => (
              <li key={sentence.number} className="grid gap-1 border-b border-line py-3 text-sm leading-6 sm:grid-cols-[minmax(0,1fr)_10rem] sm:gap-4">
                <span className="[overflow-wrap:anywhere] text-ink">{sentence.number}. {sentence.text}</span>
                <span className="text-muted">
                  <span className="block h-1.5 bg-line" aria-hidden="true">
                    <span className="block h-full bg-accent" style={{ width: `${Math.min(100, sentence.change * 100)}%` }} />
                  </span>
                  {formatPercent(Math.round(sentence.change * 100) / 100)} change{sentence.topic ? `, topic ${sentence.topic}` : ""}
                </span>
              </li>
            ))}
          </ol>
        </div>
      </details>
    </div>
  );
}
