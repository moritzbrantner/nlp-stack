"use client";

import { memo, useState, type KeyboardEvent } from "react";

import type { StageName, Stages } from "./analysis-stages";
import { ExportBar } from "./ExportBar";
import { KeyTermsPanel, WordCountTable } from "./KeyTermsPanel";
import { NamesPanel, skippedSentences } from "./NamesPanel";
import {
  asArray,
  asRecord,
  asRecordArray,
  formatInteger,
  numberValue,
  stringValue,
  type JsonRecord,
} from "./report-values";
import { SentencesPanel } from "./SentencesPanel";
import { foundNames } from "./source-text";
import { StageNotice } from "./StageNotice";
import { SummaryPanel } from "./SummaryPanel";
import { TopicsPanel } from "./TopicsPanel";

export type ResultTab = "summary" | "names" | "key-terms" | "topics" | "sentences" | "shared-themes" | "details";

export type AnalysisResult = {
  text: string;
  sourceLabel: string;
  corpusSourceLabels: string[];
  documentReport: JsonRecord;
  semanticReport: JsonRecord | null;
  corpusReport: JsonRecord | null;
};

/** The sections of one analysis. Memoized: download progress must not rerender them. */
export const TextAnalysisResults = memo(function TextAnalysisResults({ result, stages, activeTab, onSelectTab, onRetry }: {
  result: AnalysisResult;
  stages: Stages;
  activeTab: ResultTab;
  onSelectTab: (tab: ResultTab) => void;
  onRetry: () => void;
}) {
  const { documentReport, semanticReport, corpusReport, sourceLabel, text } = result;
  const names = foundNames(asRecordArray(documentReport.namedEntities), text);
  const language = typeof documentReport.language === "string" ? documentReport.language : null;
  const tabs: { id: ResultTab; label: string; stage: StageName }[] = [
    { id: "summary", label: "Summary", stage: "summary" },
    { id: "names", label: "Names", stage: "names" },
    { id: "key-terms", label: "Key terms", stage: "summary" },
    { id: "topics", label: "Topics", stage: "topics" },
    { id: "sentences", label: "Sentences", stage: "summary" },
    ...(result.corpusSourceLabels.length > 1 ? [{ id: "shared-themes", label: "Shared themes", stage: "topics" } as const] : []),
    { id: "details", label: "Raw data", stage: "summary" },
  ];
  const active = tabs.find((tab) => tab.id === activeTab) ?? tabs[0]!;

  function moveTab(event: KeyboardEvent<HTMLDivElement>) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) {
      return;
    }
    event.preventDefault();
    const next = tabs[(tabs.indexOf(active) + step + tabs.length) % tabs.length]!;
    onSelectTab(next.id);
    document.getElementById(`result-tab-${next.id}`)?.focus();
  }

  return (
    <>
      <div className="mt-5 flex flex-wrap gap-x-1 border-b border-line" role="tablist" aria-label="Result sections" onKeyDown={moveTab}>
        {tabs.map((tab) => {
          const status = stages[tab.stage].status;
          const selected = tab === active;
          return (
            <button
              key={tab.id}
              id={`result-tab-${tab.id}`}
              className={`min-h-11 whitespace-nowrap border-b-2 px-3 py-2 text-sm font-semibold ${selected ? "border-accent text-accent" : "border-transparent text-muted hover:text-ink"}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls="result-panel"
              tabIndex={selected ? 0 : -1}
              onClick={() => onSelectTab(tab.id)}
            >
              {tab.label}
              {status === "waiting" || status === "running" ? <span className="font-normal"> (in progress)</span> : null}
              {status === "failed" ? <span className="font-normal text-red-800"> (failed)</span> : null}
            </button>
          );
        })}
      </div>

      <div id="result-panel" className="pt-6" role="tabpanel" aria-labelledby={`result-tab-${active.id}`}>
        {active.id === "summary" ? (
          <SummaryPanel
            documentReport={documentReport}
            names={names}
            namesStatus={{
              off: "Not searched. Finding names is switched off.",
              waiting: "Still looking…",
              running: "Still looking…",
              cancelled: "Not searched. The analysis was cancelled.",
              failed: "The search failed. Open Names for the reason.",
              ready: skippedSentences(documentReport),
            }[stages.names.status]}
            sourceLabel={sourceLabel}
            onOpenNames={() => onSelectTab("names")}
            onOpenKeyTerms={() => onSelectTab("key-terms")}
          />
        ) : null}
        {active.id === "key-terms" ? <KeyTermsPanel documentReport={documentReport} text={text} sourceLabel={sourceLabel} /> : null}
        {active.id === "sentences" ? <SentencesPanel documentReport={documentReport} names={names} text={text} sourceLabel={sourceLabel} /> : null}
        {active.id === "names" ? (
          stages.names.status === "ready"
            ? <NamesPanel documentReport={documentReport} names={names} text={text} sourceLabel={sourceLabel} />
            : <StageNotice stage={stages.names} subject="names" onRetry={onRetry} />
        ) : null}
        {active.id === "topics" ? (
          semanticReport
            ? <TopicsPanel semanticReport={semanticReport} sourceLabel={sourceLabel} language={language} />
            : <StageNotice stage={stages.topics} subject="topics" onRetry={onRetry} />
        ) : null}
        {active.id === "shared-themes" ? (
          corpusReport
            ? <SharedThemesPanel report={corpusReport} />
            : <StageNotice stage={stages.topics} subject="shared themes" onRetry={onRetry} />
        ) : null}
        {active.id === "details" ? <RawDataPanel result={result} /> : null}
      </div>
    </>
  );
});

function SharedThemesPanel({ report }: { report: JsonRecord }) {
  const themes = asRecordArray(report.concepts);
  const model = asRecord(asRecord(report.semantic)?.embeddingModel);
  return (
    <div className="grid gap-6">
      <div>
        <h3 className="text-xl font-semibold text-ink">Themes your texts share</h3>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          Sentences from your {formatInteger(report.itemCount)} texts that say similar things. A theme needs at least two sentences.
        </p>
      </div>
      {themes.length > 0 ? (
        <ul className="grid gap-4 lg:grid-cols-2">
          {themes.map((theme) => {
            const representative = asRecord(theme.representative);
            const keyTerms = asArray(theme.keyTerms).map((term) => stringValue(term, "")).filter(Boolean);
            const sourceCount = numberValue(theme.sourceItemCount);
            return (
              <li key={stringValue(theme.clusterId)} className="min-w-0 rounded-lg border border-line bg-surface p-4">
                <h4 className="[overflow-wrap:anywhere] text-base font-semibold text-ink">{keyTerms.length > 0 ? keyTerms.join(", ") : stringValue(theme.label)}</h4>
                <p className="mt-1 text-sm text-muted">
                  {formatInteger(theme.memberUnitCount)} sentences in {sourceCount} {sourceCount === 1 ? "text" : "texts"}
                </p>
                <blockquote className="mt-3 [overflow-wrap:anywhere] border-l-4 border-accent pl-3 text-base leading-7 text-ink">{stringValue(representative?.text)}</blockquote>
                <p className="mt-2 [overflow-wrap:anywhere] text-sm text-muted">From {stringValue(representative?.source, stringValue(representative?.sourceId))}</p>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="max-w-3xl text-base leading-7 text-ink">No theme appears in more than one sentence of these texts.</p>
      )}
      <details className="rounded-md border border-line bg-surface px-4">
        <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">Count of every word in all texts</summary>
        <div className="pb-4"><WordCountTable lexical={asRecord(report.lexical)} /></div>
      </details>
      <p className="[overflow-wrap:anywhere] text-sm text-muted">Model: {stringValue(model?.model_name, "unknown")}</p>
    </div>
  );
}

function RawDataPanel({ result }: { result: AnalysisResult }) {
  const everything = {
    source: result.sourceLabel,
    text: result.text,
    document: result.documentReport,
    topics: result.semanticReport,
    sharedThemes: result.corpusReport,
  };
  return (
    <div className="grid gap-4">
      <div>
        <h3 className="text-xl font-semibold text-ink">Raw data</h3>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          Everything the analysis returned, for use in other programs. The file contains your text.
        </p>
      </div>
      <ExportBar
        sourceLabel={result.sourceLabel}
        part="analysis"
        copyLabel="Copy JSON"
        copy={() => JSON.stringify(everything, null, 2)}
        files={[{ extension: "json", content: () => `${JSON.stringify(everything, null, 2)}\n` }]}
      />
      <JsonDetails label="Document" value={result.documentReport} />
      {result.semanticReport ? <JsonDetails label="Topics" value={result.semanticReport} /> : null}
      {result.corpusReport ? <JsonDetails label="Shared themes" value={result.corpusReport} /> : null}
    </div>
  );
}

function JsonDetails({ label, value }: { label: string; value: JsonRecord }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="min-w-0 rounded-md border border-line bg-surface px-4" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">{label}</summary>
      {open ? (
        <pre className="mb-4 max-h-[36rem] overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere] rounded-md bg-zinc-950 p-4 text-xs leading-5 text-zinc-100" tabIndex={0}>
          {JSON.stringify(value, null, 2)}
        </pre>
      ) : null}
    </details>
  );
}
