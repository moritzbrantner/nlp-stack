"use client";

import { useState } from "react";

import { AnalysedText, nameKindLabels, nameKindStyles, type TextMark } from "./AnalysedText";
import { ExportBar } from "./ExportBar";
import { asRecord, asRecordArray, formatPercent, plainLanguageName, stringValue, type JsonRecord } from "./report-values";
import { csv } from "./result-exports";
import { certainty, nameKindOrder, type FoundName } from "./source-text";

/** Which sentences the model skipped, and why, or `null` when it searched all. */
export function skippedSentences(documentReport: JsonRecord): string | null {
  const sentences = asRecordArray(asRecord(documentReport.namedEntityModel)?.sentences);
  const skipped = sentences.filter((sentence) => sentence.status !== "completed");
  if (skipped.length === 0) {
    return null;
  }
  const languages = new Set(skipped.map((sentence) => typeof sentence.language === "string" ? plainLanguageName(sentence.language) : null));
  const named = Array.from(languages).filter((language) => language !== null);
  const reasons = [
    named.length > 0 ? `written in ${named.join(", ")}` : null,
    languages.has(null) ? "too short to tell the language" : null,
  ].filter(Boolean).join(" or ");
  const part = skipped.length === sentences.length ? "This text was" : `${skipped.length} of ${sentences.length} sentences were`;
  return `Names are found in English, German and Spanish sentences only. ${part} not searched: ${reasons}.`;
}

export function NamesPanel({ documentReport, names, text, sourceLabel }: {
  documentReport: JsonRecord;
  names: FoundName[];
  text: string;
  sourceLabel: string;
}) {
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const selectedName = names.find((name) => name.key === selectedKey) ?? null;
  const skipped = skippedSentences(documentReport);
  const model = asRecord(documentReport.namedEntityModel);
  const marks: TextMark[] = names.flatMap((name) => name.ranges.map((range) => ({ ...range, group: name.key, kind: name.kind })));
  const kinds = nameKindOrder.filter((kind) => names.some((name) => name.kind === kind));

  return (
    <div className="grid gap-5">
      <h3 className="text-xl font-semibold text-ink">People, places and organisations</h3>
      {skipped ? <p className="max-w-3xl rounded-md border border-line bg-surface px-4 py-3 text-sm leading-6 text-ink">{skipped}</p> : null}
      {names.length === 0 ? (
        skipped ? null : <p className="text-base text-muted">No names were found in this text.</p>
      ) : (
        <>
          <ExportBar
            sourceLabel={sourceLabel}
            part="names"
            copyLabel="Copy names"
            copy={() => kinds.map((kind) => `${nameKindLabels[kind].many}\n${names.filter((name) => name.kind === kind).map((name) => `- ${name.text} (${name.ranges.length}×)`).join("\n")}`).join("\n\n")}
            files={[{
              extension: "csv",
              content: () => csv([
                ["name", "type", "occurrences", "certainty", "score"],
                ...names.map((name) => [name.text, nameKindLabels[name.kind].one, name.ranges.length, certainty(name.score), name.score.toFixed(3)]),
              ]),
            }]}
          />
          <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
            <AnalysedText text={text} marks={marks} selected={selectedName ? { group: selectedName.key, label: selectedName.text } : null} />
            <div className="grid content-start gap-5">
              {kinds.map((kind) => (
                <section key={kind} aria-label={nameKindLabels[kind].many}>
                  <h4 className="flex items-center gap-2 text-base font-semibold text-ink">
                    <span aria-hidden="true" className={`inline-block h-4 w-4 rounded border border-ink/20 ${nameKindStyles[kind]}`} />
                    {nameKindLabels[kind].many}
                  </h4>
                  <ul className="mt-1">
                    {names.filter((name) => name.kind === kind).map((name) => (
                      <li key={name.key} className="border-b border-line">
                        <button
                          className={`flex min-h-11 w-full items-center justify-between gap-3 px-2 py-2 text-left text-sm ${name.key === selectedKey ? "bg-accent-soft" : "hover:bg-surface"}`}
                          type="button"
                          aria-pressed={name.key === selectedKey}
                          onClick={() => setSelectedKey(name.key === selectedKey ? null : name.key)}
                        >
                          <span className="min-w-0 [overflow-wrap:anywhere] text-base font-medium text-ink">{name.text}</span>
                          <span className="shrink-0 text-muted">
                            {certainty(name.score) === "very sure" ? "" : `${certainty(name.score)}, `}{name.ranges.length}×
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>
          </div>
          <details className="rounded-md border border-line bg-surface px-4">
            <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">How sure is this?</summary>
            <div className="pb-4 text-sm leading-6 text-muted">
              <p className="max-w-3xl">
                A language model gives every name a score. From 90 % it counts as very sure, from 70 % as fairly sure, and below that as unsure.
                The score says how clear the case was to the model. A very sure name can still have the wrong type.
              </p>
              <ul className="mt-2 grid gap-1 sm:grid-cols-2">
                {names.map((name) => <li key={name.key} className="[overflow-wrap:anywhere]"><span className="text-ink">{name.text}</span>, {nameKindLabels[name.kind].one}: {formatPercent(name.score)}</li>)}
              </ul>
              <p className="mt-2 [overflow-wrap:anywhere]">Model: {stringValue(model?.name, "unknown")}, version {stringValue(model?.revision, "unknown").slice(0, 8)}</p>
            </div>
          </details>
        </>
      )}
    </div>
  );
}
