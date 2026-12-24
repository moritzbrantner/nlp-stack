"use client";

import {
  useEffect,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
} from "react";

import {
  browserTextFileAccept,
  ingestBrowserFile,
  type BrowserTextIngestResult,
  type OcrLanguage,
} from "./browser-text-ingest";
import {
  defaultTextAnalysisExample,
  textAnalysisExamples,
  type TextAnalysisExample,
} from "./text-analysis-examples";

import { loadAnalysisRuntime, type AnalysisRuntime } from "./analysis-runtime";
import { analyzeWithStanzaSidecar, defaultStanzaSidecarUrl } from "./stanza-sidecar";
import { TextAnalysisResults, type ResultTab } from "./TextAnalysisResults";
import { documentId, surfaceResult, type JsonRecord } from "./report-values";

export function TextAnalysisStudio() {
  const fileInput = useRef<HTMLInputElement>(null);
  const activeAnalysis = useRef<AbortController | null>(null);
  useEffect(() => () => {
    const controller = activeAnalysis.current;
    activeAnalysis.current = null;
    controller?.abort();
  }, []);
  const [text, setText] = useState(defaultTextAnalysisExample.text);
  const [selectedExampleId, setSelectedExampleId] = useState<string | null>(defaultTextAnalysisExample.id);
  const [source, setSource] = useState<BrowserTextIngestResult | null>(null);
  const [corpusSources, setCorpusSources] = useState<BrowserTextIngestResult[]>([]);
  const [analysisSourceLabel, setAnalysisSourceLabel] = useState<string | null>(null);
  const [analysisCorpusSourceLabels, setAnalysisCorpusSourceLabels] = useState<string[]>([]);
  const [ocrLanguage, setOcrLanguage] = useState<OcrLanguage>("eng+deu");
  const [phase, setPhase] = useState("Choose an example, paste text, or upload one or more documents.");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [documentReport, setDocumentReport] = useState<JsonRecord | null>(null);
  const [semanticReport, setSemanticReport] = useState<JsonRecord | null>(null);
  const [corpusReport, setCorpusReport] = useState<JsonRecord | null>(null);
  const [activeTab, setActiveTab] = useState<ResultTab>(defaultTextAnalysisExample.focus);
  const [stanzaEnabled, setStanzaEnabled] = useState(false);
  const [stanzaUrl, setStanzaUrl] = useState(defaultStanzaSidecarUrl);

  const selectedExample = selectedExampleId
    ? textAnalysisExamples.find((example) => example.id === selectedExampleId) ?? null
    : null;

  function clearResults() {
    setDocumentReport(null);
    setSemanticReport(null);
    setCorpusReport(null);
    setAnalysisSourceLabel(null);
    setAnalysisCorpusSourceLabels([]);
  }

  function selectExample(example: TextAnalysisExample) {
    setSelectedExampleId(example.id);
    setText(example.text);
    setSource(null);
    setCorpusSources([]);
    setError(null);
    clearResults();
    setActiveTab(example.focus);
    setPhase(`${example.label} loaded. Run analysis to inspect ${example.demonstrates}.`);
  }

  async function analyze(
    nextText = text,
    sourceLabel = source?.sourceLabel ?? selectedExample?.label ?? "pasted-text",
    focus: ResultTab = selectedExample?.focus ?? "word-corpus",
    suppliedCorpusSources: BrowserTextIngestResult[] = corpusSources,
  ) {
    if (activeAnalysis.current) return;
    const trimmed = nextText.trim();
    if (!trimmed) {
      setError("Add text or upload a document before running analysis.");
      return;
    }

    const corpusItems = suppliedCorpusSources.length > 0
      ? suppliedCorpusSources.map((item, index) => ({
          id: `${documentId(item.sourceLabel)}-${index + 1}`,
          source: item.sourceLabel,
          text: item.text.trim(),
        }))
      : [{ id: documentId(sourceLabel), source: sourceLabel, text: trimmed }];
    const isMultiDocumentCorpus = corpusItems.length > 1;
    const resolvedFocus = focus === "semantic-corpus" && !isMultiDocumentCorpus ? "semantic-map" : focus;

    const controller = new AbortController();
    activeAnalysis.current = controller;
    setBusy(true);
    setError(null);
    clearResults();
    setPhase("Loading the text-analysis Rust/Wasm runtime…");
    let runtime: AnalysisRuntime | undefined;
    try {
      runtime = await loadAnalysisRuntime(controller.signal);
      controller.signal.throwIfAborted();
      const id = documentId(sourceLabel);
      // Opt-in: lemmas, POS, morphology and dependency syntax from the local Stanza
      // sidecar. Rust/Wasm builds the request and verifies the answer; no fallback.
      let linguistics: Record<string, unknown> = { mode: "modelFree" };
      if (stanzaEnabled) {
        setPhase(`Asking the local Stanza sidecar at ${stanzaUrl} for syntax…`);
        const stanzaRequest = surfaceResult(
          await runtime.runOperation({ operation: "analysis.stanza-request", input: { text: trimmed } }, { signal: controller.signal }),
        );
        const stanzaResponse = await analyzeWithStanzaSidecar(stanzaUrl, stanzaRequest, { signal: controller.signal });
        controller.signal.throwIfAborted();
        linguistics = { mode: "stanza", stanzaResponse };
      }
      setPhase(
        isMultiDocumentCorpus
          ? `Running document analysis and corpus themes across ${corpusItems.length} sources in Rust/Wasm…`
          : "Running document and semantic-map analysis in Rust/Wasm…",
      );
      const [documentResponse, semanticResponse, corpusResponse] = await Promise.all([
        Promise.resolve(
          runtime.runOperation({
            operation: "analysis.document",
            input: {
              id,
              text: trimmed,
              profile: "deterministic",
              keywordLimit: 16,
              summarySentences: 5,
              ngramSizes: [2, 3],
              shingleSizes: [3, 5],
              linguistics,
              embedding: { mode: "off" },
              namedEntities: { mode: "huggingFace" },
            },
          }, { signal: controller.signal }),
        ),
        Promise.resolve(
          runtime.runOperation({
            operation: "analysis.semantic-map",
            input: {
              id,
              text: trimmed,
              neighborsPerUnit: 4,
              neighborThreshold: 0.25,
              clusterThreshold: 0.6,
              includeLinguisticGraph: false,
              includeNeighborhoodEvidence: false,
            },
          }, { signal: controller.signal }),
        ),
        Promise.resolve(
          runtime.runOperation({
            operation: "analysis.semantic-corpus",
            input: {
              items: corpusItems,
              topTerms: Math.max(64, Math.min(corpusItems.reduce((sum, item) => sum + item.text.length, 0), 5000)),
              minConceptUnits: 2,
              neighborsPerUnit: 4,
              neighborThreshold: 0.25,
              clusterThreshold: 0.6,
            },
          }, { signal: controller.signal }),
        ),
      ]);

      controller.signal.throwIfAborted();
      setDocumentReport(surfaceResult(documentResponse));
      setSemanticReport(surfaceResult(semanticResponse));
      setCorpusReport(surfaceResult(corpusResponse));
      setAnalysisSourceLabel(sourceLabel);
      setAnalysisCorpusSourceLabels(corpusItems.map((item) => item.source));
      setActiveTab(resolvedFocus);
      setPhase(
        isMultiDocumentCorpus
          ? `Analysis ready. Corpus themes use ${corpusItems.length} supplied sources; document tabs use ${sourceLabel}.`
          : "Analysis ready. Single-document semantic structure is available in Semantic map; add multiple documents for Corpus themes.",
      );
    } catch (caught) {
      if (activeAnalysis.current !== controller) return;
      const cancelled = controller.signal.aborted;
      // A failed operation also stops any queued sibling operations.
      controller.abort();
      setError(cancelled ? null : caught instanceof Error ? caught.message : "Unable to analyze this text.");
      setPhase(cancelled ? "Analysis cancelled." : "Analysis stopped.");
    } finally {
      runtime?.dispose();
      if (activeAnalysis.current === controller) {
        activeAnalysis.current = null;
        setBusy(false);
      }
    }
  }

  async function ingest(files: File[]) {
    if (busy || files.length === 0) return;
    setBusy(true);
    setError(null);
    setSelectedExampleId(null);
    clearResults();
    try {
      const results: BrowserTextIngestResult[] = [];
      for (let index = 0; index < files.length; index += 1) {
        const file = files[index]!;
        const result = await ingestBrowserFile(
          file,
          { ocrLanguage, ocrScannedPdfPages: true },
          (message) => setPhase(`${index + 1}/${files.length} · ${message}`),
        );
        results.push(result);
      }

      const first = results[0]!;
      setText(first.text);
      setSource(first);
      setCorpusSources(results);
      setPhase(
        results.length > 1
          ? `Extracted ${results.length} documents. ${first.sourceLabel} is the active document.`
          : `Extracted text from ${first.sourceLabel}.`,
      );
      setBusy(false);
      await analyze(
        first.text,
        first.sourceLabel,
        results.length > 1 ? "semantic-corpus" : "word-corpus",
        results,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to read the selected files.");
      setPhase("Document ingestion stopped.");
      setCorpusSources([]);
      setBusy(false);
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    const files = Array.from(event.dataTransfer.files ?? []);
    if (files.length > 0) void ingest(files);
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void analyze();
  }

  return (
    <div className="grid gap-8">
      <form className="grid gap-5" onSubmit={onSubmit}>
        <ExampleSelector
          selectedExampleId={selectedExampleId}
          disabled={busy}
          onSelect={selectExample}
        />

        <div
          className="rounded-lg border border-dashed border-line bg-surface px-5 py-6"
          onDragOver={(event) => event.preventDefault()}
          onDrop={onDrop}
        >
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-base font-semibold text-ink">Or use your own documents</h3>
              <p className="mt-1 max-w-2xl text-sm leading-6 text-muted">
                Upload one document for document analysis, or select/drop several together for genuine cross-source corpus themes. Text, Markdown, CSV, JSON, XML and HTML are parsed directly; PDFs and images can use browser OCR.
              </p>
            </div>
            <button
              className="min-h-11 rounded-md bg-ink px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
              type="button"
              disabled={busy}
              onClick={() => fileInput.current?.click()}
            >
              Choose files
            </button>
          </div>
          <input
            ref={fileInput}
            className="sr-only"
            aria-label="Upload documents"
            type="file"
            accept={browserTextFileAccept}
            multiple
            disabled={busy}
            onChange={(event) => {
              const files = Array.from(event.target.files ?? []);
              if (files.length > 0) void ingest(files);
              event.target.value = "";
            }}
          />
          <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-line pt-4">
            <label className="text-sm font-medium text-ink" htmlFor="ocr-language">OCR language</label>
            <select
              id="ocr-language"
              className="min-h-11 rounded-md border border-line bg-surface px-3 text-base text-ink sm:text-sm"
              value={ocrLanguage}
              disabled={busy}
              onChange={(event) => setOcrLanguage(event.target.value as OcrLanguage)}
            >
              <option value="eng+deu">English + German</option>
              <option value="eng">English</option>
              <option value="deu">German</option>
              <option value="spa">Spanish</option>
            </select>
            {source && corpusSources.length <= 1 ? (
              <span className="text-sm text-muted">
                {source.sourceLabel} · {source.method}
                {source.pageCount ? ` · ${source.pageCount} pages` : ""}
                {source.ocrPageCount ? ` · OCR on ${source.ocrPageCount} page${source.ocrPageCount === 1 ? "" : "s"}` : ""}
              </span>
            ) : null}
            {corpusSources.length > 1 ? (
              <span className="text-sm font-medium text-accent">{corpusSources.length} documents selected for corpus themes</span>
            ) : null}
          </div>
          {corpusSources.length > 1 ? (
            <div className="mt-3 flex flex-wrap gap-2" aria-label="Corpus sources">
              {corpusSources.map((item, index) => (
                <span
                  key={`${item.sourceLabel}-${index}`}
                  className={`rounded-full border px-2.5 py-1 text-xs ${index === 0 ? "border-accent bg-accent-soft text-accent" : "border-line bg-white text-muted"}`}
                >
                  {item.sourceLabel}{index === 0 ? " · active document" : ""}
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <label className="grid gap-2" htmlFor="analysis-text">
          <span className="flex flex-wrap items-center justify-between gap-2 text-sm font-semibold text-ink">
            <span>Text to analyze</span>
            {selectedExample ? <span className="font-normal text-muted">Example: {selectedExample.label}</span> : null}
            {corpusSources.length > 1 ? <span className="font-normal text-muted">Active document: {corpusSources[0]?.sourceLabel}</span> : null}
          </span>
          <textarea
            id="analysis-text"
            className="min-h-64 w-full resize-y rounded-lg border border-line bg-surface px-4 py-3 text-base leading-7 text-ink outline-none focus:border-accent focus:ring-2 focus:ring-accent-soft"
            value={text}
            disabled={busy}
            onChange={(event) => {
              setText(event.target.value);
              setSelectedExampleId(null);
              setSource(null);
              setCorpusSources([]);
              clearResults();
              setPhase("Edited text ready for single-document analysis. Upload multiple files together for corpus themes.");
            }}
          />
        </label>

        <fieldset className="grid gap-2 rounded-lg border border-line bg-surface px-4 py-3">
          <legend className="px-1 text-sm font-semibold text-ink">Syntax from a local Stanza sidecar (optional)</legend>
          <label className="flex items-center gap-2 text-sm text-ink">
            <input
              type="checkbox"
              checked={stanzaEnabled}
              disabled={busy}
              onChange={(event) => setStanzaEnabled(event.target.checked)}
            />
            Use the Stanza sidecar for lemmas, part of speech, morphology and dependency syntax (en, de, es)
          </label>
          <label className="flex flex-wrap items-center gap-2 text-sm text-ink" htmlFor="stanza-url">
            <span>Sidecar URL</span>
            <input
              id="stanza-url"
              className="min-h-11 min-w-64 rounded-md border border-line bg-surface px-3 font-mono text-sm text-ink disabled:opacity-50"
              value={stanzaUrl}
              disabled={busy || !stanzaEnabled}
              onChange={(event) => setStanzaUrl(event.target.value)}
            />
          </label>
          <p className="text-xs text-muted">
            Runs on your machine: <code>bash sidecars/stanza/setup.sh</code> then <code>sidecars/stanza/serve</code> in an
            nlp-stack checkout. The text is sent only to this address. If the sidecar is not reachable the analysis stops;
            there is no fallback.
          </p>
        </fieldset>

        <p className="text-sm text-muted">Browser analysis supports up to 256 KiB of source text and 512 sentences across all documents.</p>
        <div className="flex flex-wrap items-center gap-4">
          <button
            className="min-h-11 rounded-md bg-accent px-5 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
            type="submit"
            disabled={busy || !text.trim()}
          >
            {busy ? "Working…" : corpusSources.length > 1 ? "Analyze corpus" : "Analyze text"}
          </button>
          {busy && activeAnalysis.current ? (
            <button
              className="min-h-11 rounded-md border border-line px-4 py-2 text-sm font-semibold text-ink"
              type="button"
              onClick={() => activeAnalysis.current?.abort()}
            >
              Cancel analysis
            </button>
          ) : null}
          <p className="text-sm text-muted" aria-live="polite">{phase}</p>
        </div>
        {error ? (
          <p className="rounded-md border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-900" role="alert">{error}</p>
        ) : null}
      </form>

      {documentReport ? (
        <TextAnalysisResults
          documentReport={documentReport}
          semanticReport={semanticReport}
          corpusReport={corpusReport}
          sourceLabel={analysisSourceLabel}
          corpusSourceLabels={analysisCorpusSourceLabels}
          activeTab={activeTab}
          onSelectTab={setActiveTab}
        />
      ) : null}
    </div>
  );
}

function ExampleSelector({
  selectedExampleId,
  disabled,
  onSelect,
}: {
  selectedExampleId: string | null;
  disabled: boolean;
  onSelect: (example: TextAnalysisExample) => void;
}) {
  return (
    <section aria-labelledby="examples-heading">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h3 id="examples-heading" className="text-base font-semibold text-ink">Try an example</h3>
          <p className="mt-1 text-sm leading-6 text-muted">Each sample stresses a different part of the single-document NLP surface. Upload multiple files together to exercise corpus themes.</p>
        </div>
        <span className="text-xs text-muted">{textAnalysisExamples.length} examples</span>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {textAnalysisExamples.map((example) => {
          const selected = selectedExampleId === example.id;
          return (
            <button
              key={example.id}
              className={`min-h-32 rounded-lg border p-4 text-left transition ${selected ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-zinc-400"}`}
              type="button"
              disabled={disabled}
              aria-pressed={selected}
              onClick={() => onSelect(example)}
            >
              <span className="text-xs font-semibold uppercase tracking-[0.1em] text-muted">{example.category}</span>
              <span className="mt-1 block text-base font-semibold text-ink">{example.label}</span>
              <span className="mt-2 block text-sm leading-5 text-muted">{example.description}</span>
              <span className="mt-3 block text-xs font-medium text-accent">Shows: {example.demonstrates}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
