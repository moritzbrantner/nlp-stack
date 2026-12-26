"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from "react";

import { loadAnalysisRuntime, type AnalysisRuntime } from "./analysis-runtime";
import { explainError, stageDownloads, type Stage, type StageName, type Stages } from "./analysis-stages";
import { ingestBrowserFile, type BrowserTextIngestResult, type OcrLanguage } from "./browser-text-ingest";
import { CopyButton, quietButton } from "./ExportBar";
import { documentId, surfaceResult, type JsonRecord } from "./report-values";
import { RunProgress, type RunningProgress } from "./RunProgress";
import { analyzeWithStanzaSidecar, defaultStanzaSidecarUrl } from "./stanza-sidecar";
import { TextAnalysisResults, type AnalysisResult, type ResultTab } from "./TextAnalysisResults";
import {
  defaultTextAnalysisExample,
  textAnalysisExamples,
  type TextAnalysisExample,
} from "./text-analysis-examples";
import { UploadControls } from "./UploadControls";

/** The analysis refuses more (`public/nlp-analysis-budget.js`). */
const maxTextKilobytes = 256;
const wordCountLimit = 300;
/** Languages besides English with a list of common words to leave out of the key terms. */
const hintedLanguages = new Set(["de", "es", "fr"]);

const idleStages: Stages = { summary: { status: "waiting" }, names: { status: "waiting" }, topics: { status: "waiting" } };

type AnalysisInput = { text: string; sourceLabel: string; sources: BrowserTextIngestResult[] };

/** Rejects as soon as `signal` aborts, for work that cannot be interrupted itself. */
function untilAborted<Value>(work: Promise<Value>, signal: AbortSignal): Promise<Value> {
  return new Promise((resolve, reject) => {
    const abort = () => reject(new DOMException("Analysis cancelled.", "AbortError"));
    signal.addEventListener("abort", abort, { once: true });
    work.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}

export function TextAnalysisStudio() {
  const textField = useRef<HTMLTextAreaElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const activeRun = useRef<AbortController | null>(null);
  const runtime = useRef<AnalysisRuntime | null>(null);
  const [text, setText] = useState(defaultTextAnalysisExample.text);
  const [exampleId, setExampleId] = useState<string | null>(defaultTextAnalysisExample.id);
  const [sources, setSources] = useState<BrowserTextIngestResult[]>([]);
  const [sourceIndex, setSourceIndex] = useState(0);
  const [ocrLanguage, setOcrLanguage] = useState<OcrLanguage>("eng+deu");
  const [findNames, setFindNames] = useState(true);
  const [findTopics, setFindTopics] = useState(true);
  const [stanzaEnabled, setStanzaEnabled] = useState(false);
  const [stanzaUrl, setStanzaUrl] = useState(defaultStanzaSidecarUrl);
  const [busy, setBusy] = useState(false);
  const [reading, setReading] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [stages, setStages] = useState<Stages>(idleStages);
  const [running, setRunning] = useState<RunningProgress>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [resultCount, setResultCount] = useState(0);
  const [activeTab, setActiveTab] = useState<ResultTab>("summary");

  const example = textAnalysisExamples.find((item) => item.id === exampleId) ?? null;
  const source = sources[sourceIndex] ?? null;
  const textBytes = new TextEncoder().encode(text).byteLength;
  const tooLong = textBytes > maxTextKilobytes * 1024;

  // A shared link restores an example and the settings; a visitor's own text never enters it.
  useEffect(() => {
    const query = new URLSearchParams(window.location.search);
    const linked = textAnalysisExamples.find((item) => item.id === query.get("example"));
    if (linked) {
      setExampleId(linked.id);
      setText(linked.text);
    }
    setFindNames(query.get("names") !== "off");
    setFindTopics(query.get("topics") !== "off");
  }, []);

  // Brings a new result into view and to screen readers, once per analysis.
  useEffect(() => {
    if (resultCount > 0) {
      resultHeading.current?.scrollIntoView({ block: "start" });
      resultHeading.current?.focus({ preventScroll: true });
    }
  }, [resultCount]);

  useEffect(() => () => {
    const controller = activeRun.current;
    activeRun.current = null;
    controller?.abort();
    runtime.current?.dispose();
    runtime.current = null;
  }, []);

  function linkToExample(): string {
    const url = new URL(window.location.pathname, window.location.origin);
    if (example) {
      url.searchParams.set("example", example.id);
    }
    if (!findNames) {
      url.searchParams.set("names", "off");
    }
    if (!findTopics) {
      url.searchParams.set("topics", "off");
    }
    return url.href;
  }

  function selectExample(next: TextAnalysisExample) {
    setExampleId(next.id);
    setText(next.text);
    setSources([]);
    setError(null);
    setResult(null);
    setAnnouncement(`Example “${next.label}” is in the text field.`);
  }

  function editText(next: string) {
    setText(next);
    setExampleId(null);
    setSources([]);
    setError(null);
  }

  const setStage = (name: StageName, stage: Stage) => setStages((current) => ({ ...current, [name]: stage }));

  async function analyze(input: AnalysisInput) {
    if (activeRun.current) {
      return;
    }
    const trimmed = input.text.trim();
    if (!trimmed) {
      setError("There is no text yet. Paste or type one, open a file, or pick an example.");
      textField.current?.focus();
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;
    activeRun.current = controller;
    setBusy(true);
    setError(null);
    setResult(null);
    setStages({
      summary: { status: "running" },
      names: { status: findNames ? "waiting" : "off" },
      topics: { status: findTopics ? "waiting" : "off" },
    });
    setAnnouncement("Analyzing the text.");

    async function run(stage: StageName, operation: string, operationInput: JsonRecord): Promise<JsonRecord> {
      runtime.current ??= await loadAnalysisRuntime(signal);
      return surfaceResult(await runtime.current.runOperation(
        { operation, input: operationInput },
        { signal, onProgress: (progress) => setRunning({ stage, progress }) },
      ));
    }

    /** Runs one model-backed step. Its failure leaves the other results in place. */
    async function runStage(name: "names" | "topics", work: () => Promise<Partial<AnalysisResult>>): Promise<boolean> {
      setStage(name, { status: "running" });
      try {
        const found = await work();
        signal.throwIfAborted();
        setResult((current) => current ? { ...current, ...found } : current);
        setStage(name, { status: "ready" });
        return true;
      } catch (caught) {
        if (signal.aborted) {
          throw caught;
        }
        setStage(name, { status: "failed", message: explainError(caught) });
        return false;
      } finally {
        setRunning(null);
      }
    }

    const documentInput = {
      id: documentId(input.sourceLabel),
      text: trimmed,
      profile: "deterministic",
      keywordLimit: wordCountLimit,
      summarySentences: 5,
      ngramSizes: [2, 3],
      shingleSizes: [3, 5],
      embedding: { mode: "off" },
    };

    try {
      // Opt-in: lemmas, POS, morphology and dependency syntax from the local Stanza
      // sidecar. Rust/Wasm builds the request and verifies the answer; no fallback.
      let linguistics: JsonRecord = { mode: "modelFree" };
      if (stanzaEnabled) {
        const stanzaRequest = await run("summary", "analysis.stanza-request", { text: trimmed });
        const stanzaResponse = await analyzeWithStanzaSidecar(stanzaUrl, stanzaRequest, { signal });
        linguistics = { mode: "stanza", stanzaResponse };
      }
      let documentReport = await run("summary", "analysis.document", { ...documentInput, linguistics });
      const language = documentReport.language;
      if (typeof language === "string" && hintedLanguages.has(language)) {
        // The hint selects the language's common words. It would also pin every sentence
        // to that language, so only the word results are taken from this second pass.
        const hinted = await run("summary", "analysis.document", { ...documentInput, languageHint: language, linguistics: { mode: "off" } });
        documentReport = { ...documentReport, lexical: hinted.lexical };
      }
      signal.throwIfAborted();
      setRunning(null);
      setResult({
        text: trimmed,
        sourceLabel: input.sourceLabel,
        corpusSourceLabels: input.sources.map((item) => item.sourceLabel),
        documentReport,
        semanticReport: null,
        corpusReport: null,
      });
      setActiveTab("summary");
      setStage("summary", { status: "ready" });
      setAnnouncement("The summary, key terms and sentences are ready.");
      setResultCount((count) => count + 1);

      const outcomes = [
        !findNames || await runStage("names", async () => {
          const report = await run("names", "analysis.document", {
            ...documentInput,
            linguistics: { mode: "modelFree" },
            namedEntities: { mode: "huggingFace" },
          });
          return {
            documentReport: { ...documentReport, namedEntities: report.namedEntities, namedEntityModel: report.namedEntityModel },
          };
        }),
        !findTopics || await runStage("topics", async () => {
          const similarity = { neighborsPerUnit: 4, neighborThreshold: 0.25, clusterThreshold: 0.6 };
          const semanticReport = await run("topics", "analysis.semantic-map", {
            id: documentInput.id,
            text: trimmed,
            ...similarity,
            includeLinguisticGraph: false,
            includeNeighborhoodEvidence: false,
          });
          if (input.sources.length < 2) {
            return { semanticReport };
          }
          const corpusReport = await run("topics", "analysis.semantic-corpus", {
            items: input.sources.map((item, index) => ({
              id: `${documentId(item.sourceLabel)}-${index + 1}`,
              source: item.sourceLabel,
              text: item.text.trim(),
            })),
            topTerms: wordCountLimit,
            minConceptUnits: 2,
            ...similarity,
          });
          return { semanticReport, corpusReport };
        }),
      ];
      setAnnouncement(outcomes.every(Boolean) ? "Analysis ready." : "Analysis finished, but one part failed.");
    } catch (caught) {
      if (activeRun.current !== controller) {
        return;
      }
      const cancelled = signal.aborted;
      setStages((current) => ({
        summary: current.summary.status === "ready" ? current.summary : { status: "cancelled" },
        names: isUnfinished(current.names) ? { status: "cancelled" } : current.names,
        topics: isUnfinished(current.topics) ? { status: "cancelled" } : current.topics,
      }));
      setError(cancelled ? null : explainError(caught));
      setAnnouncement(cancelled ? "Analysis cancelled." : "");
    } finally {
      if (activeRun.current === controller) {
        activeRun.current = null;
        setRunning(null);
        setBusy(false);
      }
    }
  }

  async function openFiles(files: File[]) {
    if (activeRun.current || files.length === 0) {
      return;
    }
    const controller = new AbortController();
    activeRun.current = controller;
    setBusy(true);
    setError(null);
    setResult(null);
    setReading("Opening the file…");
    let results: BrowserTextIngestResult[] | null = null;
    try {
      const read: BrowserTextIngestResult[] = [];
      for (const [index, file] of files.entries()) {
        const position = files.length > 1 ? `File ${index + 1} of ${files.length}. ` : "";
        read.push(await untilAborted(
          ingestBrowserFile(file, { ocrLanguage, ocrScannedPdfPages: true, signal: controller.signal }, (message) => {
            if (activeRun.current === controller) {
              setReading(`${position}${message}`);
            }
          }),
          controller.signal,
        ));
      }
      results = read;
    } catch (caught) {
      setError(controller.signal.aborted ? null : explainError(caught));
      setAnnouncement(controller.signal.aborted ? "Analysis cancelled." : "");
    } finally {
      if (activeRun.current === controller) {
        activeRun.current = null;
        setReading(null);
        setBusy(false);
      }
    }
    if (results) {
      setSources(results);
      setExampleId(null);
      await openSource(results, 0);
    }
  }

  async function openSource(from: BrowserTextIngestResult[], index: number) {
    const next = from[index]!;
    setSourceIndex(index);
    setText(next.text);
    await analyze({ text: next.text, sourceLabel: next.sourceLabel, sources: from });
  }

  const analyzeCurrent = () => void analyze({
    text,
    sourceLabel: source?.sourceLabel ?? example?.label ?? "Your text",
    sources,
  });
  // The memoized results keep one callback while it always runs the latest input.
  const latestAnalyze = useRef(analyzeCurrent);
  useEffect(() => {
    latestAnalyze.current = analyzeCurrent;
  });
  const retry = useCallback(() => latestAnalyze.current(), []);

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    analyzeCurrent();
  }

  function onTextKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      analyzeCurrent();
    }
  }

  function onDrop(event: DragEvent<HTMLFormElement>) {
    const files = Array.from(event.dataTransfer.files);
    if (files.length > 0) {
      event.preventDefault();
      void openFiles(files);
    }
  }

  const progress = busy ? (
    <RunProgress stages={stages} reading={reading} running={running} onCancel={() => activeRun.current?.abort()} />
  ) : null;

  return (
    <div className="grid gap-10">
      <form className="grid min-w-0 gap-4" onSubmit={onSubmit} onDragOver={(event) => event.preventDefault()} onDrop={onDrop}>
        <ExamplePicker selectedId={exampleId} disabled={busy} onSelect={selectExample} link={linkToExample} />

        <div className="grid gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="text-base font-semibold text-ink" htmlFor="analysis-text">Text to analyze</label>
            <button
              className={quietButton}
              type="button"
              disabled={busy || !text}
              onClick={() => {
                editText("");
                setResult(null);
                textField.current?.focus();
              }}
            >
              Clear text
            </button>
          </div>
          <textarea
            ref={textField}
            id="analysis-text"
            className="h-40 w-full sm:h-52 resize-y rounded-lg border border-zinc-500 bg-surface px-4 py-3 text-base leading-7 text-ink"
            value={text}
            disabled={busy}
            placeholder="Paste or type a text, or drop a file here."
            aria-describedby="analysis-text-size"
            aria-keyshortcuts="Control+Enter Meta+Enter"
            onKeyDown={onTextKeyDown}
            onChange={(event) => editText(event.target.value)}
          />
          <p id="analysis-text-size" className={`text-sm ${tooLong ? "font-semibold text-red-800" : "text-muted"}`}>
            {(textBytes / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} of {maxTextKilobytes} KB used, and at most 512 sentences.
            {tooLong ? " Shorten the text to analyze it." : null}
          </p>
          <ReadingNote source={source} />
          {sources.length > 1 ? (
            <div role="group" aria-label="Opened files" className="flex flex-wrap items-center gap-2">
              <span className="text-sm text-muted">Showing one of {sources.length} files:</span>
              {sources.map((item, index) => (
                <button
                  key={`${item.sourceLabel}-${index}`}
                  className={`min-h-11 max-w-full break-all rounded-md border px-3 py-2 text-left text-sm font-medium text-ink ${index === sourceIndex ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-ink"}`}
                  type="button"
                  disabled={busy}
                  aria-pressed={index === sourceIndex}
                  onClick={() => void openSource(sources, index)}
                >
                  {item.sourceLabel}
                </button>
              ))}
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <button
            className="min-h-12 w-full rounded-md bg-accent px-6 py-2 text-base font-semibold text-white disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
            type="submit"
            disabled={busy}
          >
            {busy ? "Analyzing…" : "Analyze text"}
          </button>
          <span className="hidden text-sm text-muted sm:inline">or press Ctrl + Enter in the text field (⌘ + Enter on a Mac)</span>
        </div>

        <p className="sr-only" role="status">{announcement}</p>
        {announcement === "Analysis cancelled." && !busy ? <p className="text-sm text-ink" aria-hidden="true">The analysis was cancelled.</p> : null}
        {result ? null : progress}
        {error ? (
          <p className="[overflow-wrap:anywhere] rounded-md border border-red-300 bg-red-50 px-4 py-3 text-base text-red-900" role="alert">{error}</p>
        ) : null}

        <div className="grid gap-x-8 gap-y-6 border-t border-line pt-5 md:grid-cols-2">
          <UploadControls disabled={busy} ocrLanguage={ocrLanguage} onOcrLanguage={setOcrLanguage} onFiles={(files) => void openFiles(files)} />
          <fieldset className="min-w-0">
            <legend className="text-base font-semibold text-ink">What to look for</legend>
            <p className="mt-1 text-sm leading-6 text-muted">
              The summary, key terms and sentences need a program of about {stageDownloads.summary} MB. The two options below each download a language model once. Your browser then keeps it.
            </p>
            <Option checked={findNames} disabled={busy} onChange={setFindNames}>
              People, places and organisations in English, German and Spanish ({stageDownloads.names} MB)
            </Option>
            <Option checked={findTopics} disabled={busy} onChange={setFindTopics}>
              Topics, meaning sentences about the same thing; best in English ({stageDownloads.topics} MB)
            </Option>
          </fieldset>
        </div>

        <details className="rounded-md border border-line bg-surface px-4">
          <summary className="flex min-h-11 cursor-pointer items-center text-sm font-semibold text-ink">Word classes and sentence structure (needs a program on your computer)</summary>
          <div className="grid gap-2 pb-4">
            <p className="max-w-3xl text-sm leading-6 text-muted">
              Nouns, verbs, base forms and which word depends on which, for English, German and Spanish. This page cannot work them out alone.
              It asks the Stanza program on your own computer. To start it, run <code className="break-all">bash sidecars/stanza/setup.sh</code> once and
              then <code className="break-all">sidecars/stanza/serve</code> in a copy of the source code. Your text is sent only to the address below.
            </p>
            <Option checked={stanzaEnabled} disabled={busy} onChange={setStanzaEnabled}>
              Use the Stanza program on this computer
            </Option>
            <label className="grid gap-1 text-sm text-ink" htmlFor="stanza-url">
              Address of the program
              <input
                id="stanza-url"
                className="min-h-11 w-full max-w-sm rounded-md border border-zinc-500 bg-surface px-3 font-mono text-base text-ink disabled:opacity-60"
                value={stanzaUrl}
                disabled={busy || !stanzaEnabled}
                onChange={(event) => setStanzaUrl(event.target.value)}
              />
            </label>
          </div>
        </details>
      </form>

      {result ? (
        <section className="min-w-0 border-t border-line pt-6" aria-labelledby="analysis-results-heading">
          <h2 ref={resultHeading} id="analysis-results-heading" className="scroll-mt-4 [overflow-wrap:anywhere] text-2xl font-semibold text-ink" tabIndex={-1}>
            Result for “{result.sourceLabel}”
          </h2>
          {progress ? <div className="mt-3">{progress}</div> : null}
          {result.text !== text.trim() ? (
            <p className="mt-3 rounded-md border border-line bg-surface px-4 py-3 text-sm text-ink">You changed the text after this analysis. Analyze it again to update the result.</p>
          ) : null}
          <TextAnalysisResults result={result} stages={stages} activeTab={activeTab} onSelectTab={setActiveTab} onRetry={retry} />
        </section>
      ) : null}
    </div>
  );
}

function isUnfinished(stage: Stage): boolean {
  return stage.status === "waiting" || stage.status === "running";
}

function Option({ checked, disabled, onChange, children }: {
  checked: boolean;
  disabled: boolean;
  onChange: (checked: boolean) => void;
  children: React.ReactNode;
}) {
  return (
    <label className="flex min-h-11 cursor-pointer items-center gap-3 py-1 text-base leading-6 text-ink">
      <input className="h-5 w-5 shrink-0 accent-accent" type="checkbox" checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
      <span>{children}</span>
    </label>
  );
}

/** Where the text came from, and how far a recognised scan can be trusted. */
function ReadingNote({ source }: { source: BrowserTextIngestResult | null }) {
  if (!source) {
    return null;
  }
  const pages = source.pageCount ? `, ${source.pageCount} ${source.pageCount === 1 ? "page" : "pages"}` : "";
  const recognised = source.method === "ocr" || source.method === "pdf+ocr";
  const sure = source.ocrConfidence;
  return (
    <p className={`[overflow-wrap:anywhere] text-sm leading-6 ${recognised ? "text-ink" : "text-muted"}`}>
      Read from {source.sourceLabel}{pages}.
      {recognised ? ` ${source.method === "ocr" ? "The text" : `The text of ${source.ocrPageCount} scanned ${source.ocrPageCount === 1 ? "page" : "pages"}`} was recognised from an image${sure === undefined ? "" : ` with ${Math.round(sure)} % certainty`}.` : null}
      {recognised && sure !== undefined && sure < 75 ? " That is low: expect wrong letters, and try a sharper picture or the other text language." : null}
      {recognised && (sure === undefined || sure >= 75) ? " Check names and numbers for misread letters." : null}
    </p>
  );
}

function ExamplePicker({ selectedId, disabled, onSelect, link }: {
  selectedId: string | null;
  disabled: boolean;
  onSelect: (example: TextAnalysisExample) => void;
  link: () => string;
}) {
  const selected = textAnalysisExamples.find((example) => example.id === selectedId) ?? null;
  return (
    <section className="min-w-0" aria-labelledby="examples-heading">
      <div className="flex min-h-11 flex-wrap items-center justify-between gap-2">
        <h2 id="examples-heading" className="text-base font-semibold text-ink">Try an example</h2>
        {selected ? <CopyButton label="Copy link to example" content={link} /> : null}
      </div>
      <div className="-mx-1 mt-1 flex gap-2 overflow-x-auto p-1 sm:flex-wrap">
        {textAnalysisExamples.map((example) => (
          <button
            key={example.id}
            className={`min-h-11 shrink-0 rounded-md border px-3 py-2 text-sm font-medium text-ink ${example === selected ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-ink"}`}
            type="button"
            disabled={disabled}
            aria-pressed={example === selected}
            onClick={() => onSelect(example)}
          >
            {example.label}
          </button>
        ))}
      </div>
      {selected ? <p className="mt-1 text-sm text-muted">{selected.description} Look at “{selected.showsBest}” in its result.</p> : null}
    </section>
  );
}
