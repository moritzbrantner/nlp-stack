import { nameKindLabels } from "./AnalysedText";
import { ExportBar } from "./ExportBar";
import {
  asArray,
  asRecord,
  asRecordArray,
  formatInteger,
  formatNumber,
  numberValue,
  plainLanguageName,
  stringValue,
  type JsonRecord,
} from "./report-values";
import type { FoundName } from "./source-text";

/** Below this many sentences a selection of five would repeat most of the text. */
const shortestSummarised = 7;

export function SummaryPanel({ documentReport, names, namesStatus, sourceLabel, onOpenNames, onOpenKeyTerms }: {
  documentReport: JsonRecord;
  names: FoundName[];
  namesStatus: string | null;
  sourceLabel: string;
  onOpenNames: () => void;
  onOpenKeyTerms: () => void;
}) {
  const core = asRecord(documentReport.core);
  const lexical = asRecord(documentReport.lexical);
  const words = asRecord(asRecord(core?.stats)?.basic)?.words;
  const sentenceCount = asArray(core?.sentences).length;
  const summary = asRecordArray(lexical?.diverseExtractiveSummary)
    .sort((left, right) => numberValue(left.index) - numberValue(right.index))
    .map((sentence) => stringValue(sentence.text, "").trim());
  const keyTerms = asRecordArray(lexical?.keywords).slice(0, 8);
  const languages = new Set(asRecordArray(asRecord(documentReport.linguistic)?.sentences).map((sentence) => sentence.language).filter((language) => typeof language === "string"));
  const language = typeof documentReport.language === "string" ? plainLanguageName(documentReport.language) : "language not recognised";

  return (
    <div className="grid gap-8">
      <section className="max-w-3xl">
        <p className="text-sm text-muted">
          {formatInteger(words)} words, {sentenceCount} {sentenceCount === 1 ? "sentence" : "sentences"}, {languages.size > 1 ? `mostly ${language}, ${languages.size} languages` : language}
        </p>
        <h3 className="mt-3 text-xl font-semibold text-ink">Summary</h3>
        {sentenceCount >= shortestSummarised ? (
          <>
            <p className="mt-1 text-sm leading-6 text-muted">The {summary.length} sentences that cover most of the text, word for word and in their original order.</p>
            <ul className="mt-3 grid gap-3">
              {summary.map((sentence, index) => <li key={index} className="[overflow-wrap:anywhere] border-l-4 border-accent pl-4 text-lg leading-8 text-ink">{sentence}</li>)}
            </ul>
            <div className="mt-4">
              <ExportBar
                sourceLabel={sourceLabel}
                part="summary"
                copyLabel="Copy summary"
                copy={() => summary.join("\n\n")}
                files={[{ extension: "txt", content: () => `${summary.join("\n\n")}\n` }]}
              />
            </div>
          </>
        ) : (
          <p className="mt-2 text-base leading-7 text-ink">
            This text has {sentenceCount === 1 ? "one sentence" : `only ${sentenceCount} sentences`}, so there is nothing to shorten. A summary appears from {shortestSummarised} sentences on.
          </p>
        )}
      </section>

      <div className="grid gap-8 sm:grid-cols-2">
        <section>
          <h3 className="text-lg font-semibold text-ink">Key terms</h3>
          {keyTerms.length > 0 ? (
            <>
              <p className="mt-2 [overflow-wrap:anywhere] text-base leading-7 text-ink">{keyTerms.map((term) => stringValue(term.text)).join(", ")}</p>
              <PanelLink onClick={onOpenKeyTerms}>See key terms in the text</PanelLink>
            </>
          ) : <p className="mt-2 text-base text-muted">None. The text is too short, or holds only common words.</p>}
        </section>
        <section>
          <h3 className="text-lg font-semibold text-ink">Names</h3>
          {names.length > 0 ? (
            <>
              <ul className="mt-2 text-base leading-7 text-ink">
                {names.slice(0, 8).map((name) => (
                  <li key={name.key} className="[overflow-wrap:anywhere]">{name.text} <span className="text-sm text-muted">{nameKindLabels[name.kind].one}</span></li>
                ))}
              </ul>
              <PanelLink onClick={onOpenNames}>{names.length > 8 ? `See all ${names.length} names in the text` : "See names in the text"}</PanelLink>
            </>
          ) : <p className="mt-2 text-base text-muted">{namesStatus ?? "No names were found in this text."}</p>}
        </section>
      </div>

      <TextFigures documentReport={documentReport} />
    </div>
  );
}

function PanelLink({ onClick, children }: { onClick: () => void; children: string }) {
  return (
    <button className="min-h-11 text-left text-sm font-semibold text-accent underline underline-offset-4" type="button" onClick={onClick}>
      {children}
    </button>
  );
}

function TextFigures({ documentReport }: { documentReport: JsonRecord }) {
  const core = asRecord(documentReport.core);
  const lexical = asRecord(documentReport.lexical);
  const readability = asRecord(lexical?.readability);
  const figures: [string, string][] = [
    ["Paragraphs", formatInteger(asArray(core?.paragraphs).length)],
    ["Words per sentence, on average", formatNumber(readability?.average_sentence_words)],
    ["Letters per word, on average", formatNumber(readability?.average_word_chars)],
    ["Different words", formatInteger(asRecord(lexical?.summary)?.unique_terms)],
    ["Script", stringValue(asRecord(core?.scriptProfile)?.dominant_script, "not recognised")],
  ];
  return (
    <details className="max-w-3xl rounded-md border border-line bg-surface px-4">
      <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">More figures about the text</summary>
      <dl className="grid gap-x-8 pb-4 text-sm sm:grid-cols-2">
        {figures.map(([label, value]) => (
          <div key={label} className="flex justify-between gap-4 border-b border-line py-2">
            <dt className="text-muted">{label}</dt>
            <dd className="font-medium text-ink">{value}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}
