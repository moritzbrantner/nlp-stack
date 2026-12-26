"use client";

import { useState } from "react";

import { AnalysedText } from "./AnalysedText";
import { ExportBar, quietButton } from "./ExportBar";
import { asRecord, asRecordArray, formatInteger, formatPercent, numberValue, plainLanguageName, stringValue, type JsonRecord } from "./report-values";
import { csv } from "./result-exports";
import { termRanges } from "./source-text";

const visibleTerms = 16;
const visiblePhrases = 10;
const longestPhrase = 5;

/** Languages whose common words ("the", "der", "la") the analysis leaves out. */
const filteredLanguages = new Set(["en", "de", "fr", "es"]);

export function KeyTermsPanel({ documentReport, text, sourceLabel }: {
  documentReport: JsonRecord;
  text: string;
  sourceLabel: string;
}) {
  const [selected, setSelected] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const lexical = asRecord(documentReport.lexical);
  const terms = asRecordArray(lexical?.keywords);
  const phrases = asRecordArray(lexical?.phraseKeywords)
    .filter((phrase) => {
      const words = stringValue(phrase.text, "").split(" ").length;
      return words > 1 && words <= longestPhrase;
    })
    .slice(0, visiblePhrases);
  const language = typeof documentReport.language === "string" ? documentReport.language : null;
  const toggle = (term: string) => setSelected(term === selected ? null : term);

  if (terms.length === 0) {
    return <p className="text-base text-muted">This text has no key terms. It is too short, or holds only common words.</p>;
  }

  return (
    <div className="grid gap-5">
      <div>
        <h3 className="text-xl font-semibold text-ink">Key terms</h3>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          {numberValue(terms[0]?.count) > 1
            ? "The words this text uses most, without common words such as “the” or “and”."
            : "Every word occurs only once here, so the order says little."}
          {language && !filteredLanguages.has(language) ? ` Common words of ${plainLanguageName(language)} are not known to this page and may appear.` : null}
        </p>
      </div>
      <ExportBar
        sourceLabel={sourceLabel}
        part="key-terms"
        copyLabel="Copy key terms"
        copy={() => terms.slice(0, showAll ? terms.length : visibleTerms).map((term) => stringValue(term.text)).join("\n")}
        files={[{
          extension: "csv",
          content: () => csv([["term", "occurrences"], ...terms.map((term) => [stringValue(term.text), numberValue(term.count)])]),
        }]}
      />
      <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <AnalysedText
          text={text}
          marks={selected ? termRanges(selected, documentReport, text).map((range) => ({ ...range, group: selected })) : []}
          selected={selected ? { group: selected, label: `“${selected}”` } : null}
        />
        <div className="grid content-start gap-5">
          <section aria-label="Single words">
            <h4 className="text-base font-semibold text-ink">Single words</h4>
            <ul className="mt-2 flex flex-wrap gap-2">
              {terms.slice(0, showAll ? terms.length : visibleTerms).map((term) => (
                <TermButton
                  key={stringValue(term.text)}
                  term={stringValue(term.text)}
                  count={numberValue(term.count)}
                  selected={selected === term.text}
                  onSelect={toggle}
                />
              ))}
            </ul>
            {terms.length > visibleTerms ? (
              <button className={`mt-3 ${quietButton}`} type="button" onClick={() => setShowAll(!showAll)}>
                {showAll ? "Show fewer" : `Show ${terms.length - visibleTerms} more`}
              </button>
            ) : null}
          </section>
          {phrases.length > 0 ? (
            <section aria-label="Phrases">
              <h4 className="text-base font-semibold text-ink">Phrases</h4>
              <p className="mt-1 text-sm text-muted">Up to five words that stand together with no common word between them.</p>
              <ul className="mt-2 flex flex-wrap gap-2">
                {phrases.map((phrase) => (
                  <TermButton
                    key={stringValue(phrase.text)}
                    term={stringValue(phrase.text)}
                    count={null}
                    selected={selected === phrase.text}
                    onSelect={toggle}
                  />
                ))}
              </ul>
            </section>
          ) : null}
        </div>
      </div>
      <details className="rounded-md border border-line bg-surface px-4">
        <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">Count of every word</summary>
        <div className="pb-4"><WordCountTable lexical={lexical} /></div>
      </details>
    </div>
  );
}

function TermButton({ term, count, selected, onSelect }: {
  term: string;
  count: number | null;
  selected: boolean;
  onSelect: (term: string) => void;
}) {
  return (
    <li className="max-w-full">
      <button
        className={`min-h-11 max-w-full [overflow-wrap:anywhere] rounded-md border px-3 py-2 text-left text-sm font-medium text-ink ${selected ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-ink"}`}
        type="button"
        aria-pressed={selected}
        onClick={() => onSelect(term)}
      >
        {term}{count === null ? null : <span className="ml-2 font-normal text-muted">{count}×</span>}
      </button>
    </li>
  );
}

/** Word counts including common words, for one text or a set of texts. */
export function WordCountTable({ lexical }: { lexical: JsonRecord | null }) {
  const terms = asRecordArray(lexical?.topTerms);
  const largest = terms.reduce((max, term) => Math.max(max, numberValue(term.count)), 0);
  if (terms.length === 0) {
    return <p className="text-sm text-muted">There are no words to count.</p>;
  }
  return (
    <div className="max-h-96 overflow-auto" role="region" aria-label="Word counts" tabIndex={0}>
      <table className="w-full border-collapse text-left text-sm">
        <thead className="sticky top-0 bg-surface">
          <tr className="border-b border-line text-muted">
            <th className="py-2 pr-3 font-medium" scope="col">Word</th>
            <th className="w-20 py-2 pr-3 text-right font-medium" scope="col">Count</th>
            <th className="w-24 py-2 text-right font-medium" scope="col">Of all words</th>
          </tr>
        </thead>
        <tbody>
          {terms.map((term) => (
            <tr key={stringValue(term.term)} className="border-b border-line">
              <td className="break-all py-2 pr-3 font-medium text-ink">
                {stringValue(term.term)}
                <span className="mt-1 block h-1 bg-accent" aria-hidden="true" style={{ width: `${largest > 0 ? (numberValue(term.count) / largest) * 100 : 0}%` }} />
              </td>
              <td className="py-2 pr-3 text-right text-ink">{formatInteger(term.count)}</td>
              <td className="py-2 text-right text-muted">{formatPercent(term.frequency)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
