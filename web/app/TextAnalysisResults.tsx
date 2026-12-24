import { SentencesPanel } from "./SentencesPanel";
import type { ExampleResultView } from "./text-analysis-examples";
import {
  asArray,
  asRecord,
  asRecordArray,
  formatInteger,
  formatNumber,
  formatPercent,
  numberValue,
  stringValue,
  type JsonRecord,
} from "./report-values";

export type ResultTab = ExampleResultView | "entities" | "technical";

const resultGroups: { label: string; tabs: [ResultTab, string][] }[] = [
  {
    label: "Corpus",
    tabs: [
      ["word-corpus", "Word profile"],
      ["semantic-corpus", "Corpus themes"],
    ],
  },
  {
    label: "Document",
    tabs: [
      ["overview", "Overview"],
      ["sentences", "Sentences"],
      ["keywords", "Keywords"],
      ["entities", "Entities"],
      ["semantic-map", "Semantic map"],
    ],
  },
  { label: "Inspect", tabs: [["technical", "Technical"]] },
];

/** The result tabs of one finished analysis run. */
export function TextAnalysisResults({
  documentReport,
  semanticReport,
  corpusReport,
  sourceLabel,
  corpusSourceLabels,
  activeTab,
  onSelectTab,
}: {
  documentReport: JsonRecord;
  semanticReport: JsonRecord | null;
  corpusReport: JsonRecord | null;
  sourceLabel: string | null;
  corpusSourceLabels: string[];
  activeTab: ResultTab;
  onSelectTab: (tab: ResultTab) => void;
}) {
  const lexical = asRecord(documentReport.lexical);
  const core = asRecord(documentReport.core);
  const enrichedStats = asRecord(documentReport.enrichedStats);
  const semantic = asRecord(semanticReport?.semantic);
  const corpusLexical = asRecord(corpusReport?.lexical);
  const keywords = asRecordArray(lexical?.keywords);
  const phraseKeywords = asRecordArray(lexical?.phraseKeywords);
  const topTerms = asRecordArray(lexical?.topTerms);
  const entities = asRecordArray(documentReport.namedEntities);
  const entityModel = asRecord(documentReport.namedEntityModel);
  const clusters = asRecordArray(semantic?.clusters);
  const units = asRecordArray(semantic?.units);
  const timeline = asRecordArray(semantic?.timeline);
  const unitsById = new Map(units.map((unit) => [stringValue(unit.id), unit]));

  return (
    <section className="border-t border-line pt-7" aria-labelledby="analysis-results-heading">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-sm font-semibold uppercase tracking-[0.12em] text-accent">Local Rust result</p>
          <h3 id="analysis-results-heading" className="mt-1 text-2xl font-semibold text-ink">Analysis</h3>
          {corpusSourceLabels.length > 1 ? (
            <p className="mt-1 text-sm text-muted">
              Corpus: {corpusSourceLabels.length} sources · active document: {sourceLabel}
            </p>
          ) : sourceLabel ? <p className="mt-1 text-sm text-muted">Source: {sourceLabel}</p> : null}
        </div>
        <p className="max-w-xl text-sm leading-6 text-muted">
          Rust/Wasm owns document evidence and corpus statistics. Corpus themes are only presented as cross-source evidence when multiple documents were supplied; the browser owns ingestion and presentation.
        </p>
      </div>

      <ResultNavigation activeTab={activeTab} onSelect={onSelectTab} />

      <div className="pt-6">
        {activeTab === "word-corpus" ? <WordCorpusPanel lexical={corpusLexical} /> : null}
        {activeTab === "semantic-corpus" ? <SemanticCorpusPanel report={corpusReport} /> : null}
        {activeTab === "overview" ? (
          <OverviewPanel
            documentReport={documentReport}
            core={core}
            lexical={lexical}
            enrichedStats={enrichedStats}
            clusters={clusters}
          />
        ) : null}
        {activeTab === "keywords" ? <KeywordsPanel keywords={keywords} phraseKeywords={phraseKeywords} topTerms={topTerms} /> : null}
        {activeTab === "sentences" ? <SentencesPanel documentReport={documentReport} /> : null}
        {activeTab === "entities" ? <EntitiesPanel entities={entities} model={entityModel} /> : null}
        {activeTab === "semantic-map" ? <SemanticMapPanel clusters={clusters} timeline={timeline} unitsById={unitsById} semantic={semantic} /> : null}
        {activeTab === "technical" ? <TechnicalPanel documentReport={documentReport} semanticReport={semanticReport} corpusReport={corpusReport} /> : null}
      </div>
    </section>
  );
}

function ResultNavigation({ activeTab, onSelect }: { activeTab: ResultTab; onSelect: (tab: ResultTab) => void }) {
  return (
    <div className="mt-6 flex gap-7 overflow-x-auto border-b border-line pb-1" role="tablist" aria-label="Analysis sections">
      {resultGroups.map((group) => (
        <div key={group.label} className="min-w-max" role="group" aria-label={group.label}>
          <p className="px-2 text-[0.68rem] font-semibold uppercase tracking-[0.12em] text-muted">{group.label}</p>
          <div className="mt-1 flex gap-1">
            {group.tabs.map(([id, label]) => (
              <button
                key={id}
                className={`min-h-11 whitespace-nowrap border-b-2 px-3 py-2 text-sm font-semibold ${activeTab === id ? "border-accent text-accent" : "border-transparent text-muted hover:text-ink"}`}
                type="button"
                role="tab"
                aria-selected={activeTab === id}
                onClick={() => onSelect(id)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

function WordCorpusPanel({ lexical }: { lexical: JsonRecord | null }) {
  const terms = asRecordArray(lexical?.topTerms);
  const itemCount = numberValue(lexical?.itemCount);
  const uniqueTerms = numberValue(lexical?.uniqueTerms);
  const maxFrequency = terms.reduce((max, term) => Math.max(max, numberValue(term.frequency)), 0);
  return (
    <div className="grid gap-7">
      <section>
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">{itemCount > 1 ? "Corpus view" : "Lexical view"}</p>
        <h4 className="mt-1 text-xl font-semibold text-ink">{itemCount > 1 ? "Word corpus" : "Word profile"}</h4>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          {itemCount > 1
            ? "Corpus-wide normalized term frequencies from Rust across all supplied documents."
            : "Normalized term frequencies for the current document. Upload multiple documents together for corpus-wide lexical evidence."}
          {" "}Bars compare relative frequency within this result; they do not introduce a second scoring algorithm.
        </p>
        <dl className="mt-4 grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <Fact label="Items" value={formatInteger(lexical?.itemCount)} />
          <Fact label="Words" value={formatInteger(lexical?.wordCount)} />
          <Fact label="Unique terms" value={formatInteger(lexical?.uniqueTerms)} />
          <Fact label="Lexical diversity" value={formatNumber(lexical?.lexicalDiversity)} />
        </dl>
        {uniqueTerms > terms.length ? (
          <p className="mt-3 text-xs text-muted">Showing the {terms.length.toLocaleString()} highest-frequency terms of {uniqueTerms.toLocaleString()} unique terms.</p>
        ) : null}
      </section>

      <section>
        <h4 className="text-lg font-semibold text-ink">Ranked terms</h4>
        {terms.length ? (
          <div className="mt-3 max-h-[38rem] overflow-auto rounded-md border border-line bg-surface">
            <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
              <thead className="sticky top-0 z-10 bg-surface">
                <tr className="border-b border-line text-muted">
                  <th className="px-3 py-2 font-medium">#</th>
                  <th className="px-3 py-2 font-medium">Term</th>
                  <th className="px-3 py-2 text-right font-medium">Count</th>
                  <th className="px-3 py-2 text-right font-medium">Frequency</th>
                </tr>
              </thead>
              <tbody>
                {terms.map((term, index) => {
                  const relative = maxFrequency > 0 ? numberValue(term.frequency) / maxFrequency : 0;
                  return (
                    <tr key={`${stringValue(term.term)}-${index}`} className="border-b border-line/70 last:border-0">
                      <td className="px-3 py-2 text-muted">{index + 1}</td>
                      <td className="px-3 py-2">
                        <span className="font-medium text-ink">{stringValue(term.term)}</span>
                        <span className="mt-1 block h-1.5 overflow-hidden rounded-full bg-zinc-100" aria-hidden="true">
                          <span className="block h-full rounded-full bg-accent" style={{ width: `${Math.max(2, relative * 100)}%` }} />
                        </span>
                      </td>
                      <td className="px-3 py-2 text-right text-ink">{formatInteger(term.count)}</td>
                      <td className="px-3 py-2 text-right text-muted">{formatPercent(term.frequency)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : <p className="mt-3 text-sm text-muted">No terms were produced.</p>}
      </section>
    </div>
  );
}

function SemanticCorpusPanel({ report }: { report: JsonRecord | null }) {
  const concepts = asRecordArray(report?.concepts);
  const sources = asRecordArray(report?.sources);
  const semantic = asRecord(report?.semantic);
  const timeline = asRecordArray(semantic?.timeline);
  const embeddingModel = asRecord(semantic?.embeddingModel);
  const itemCount = numberValue(report?.itemCount);
  const nonConceptUnitCount = numberValue(report?.nonConceptUnitCount);
  const maxMembers = concepts.reduce((max, concept) => Math.max(max, numberValue(concept.memberUnitCount)), 0);
  const modelName = stringValue(embeddingModel?.model_name, "unknown embedding backend");
  const dimensions = numberValue(embeddingModel?.dimensions);

  if (itemCount < 2) {
    return (
      <div className="grid gap-6">
        <section>
          <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Corpus view</p>
          <h4 className="mt-1 text-xl font-semibold text-ink">Corpus themes</h4>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted">
            Corpus themes require at least two supplied documents. This analysis contains one item, so cross-source theme evidence is intentionally not presented here. Use Semantic map for structure inside the current document, or select/drop multiple files together.
          </p>
          <dl className="mt-4 grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <Fact label="Corpus items" value={formatInteger(report?.itemCount)} />
            <Fact label="Sources" value={String(sources.length)} />
            <Fact label="Semantic units" value={String(timeline.length)} />
            <Fact label="Embedding" value={modelName} />
          </dl>
        </section>
        <p className="rounded-md border border-line bg-surface px-4 py-3 text-sm text-muted">
          The raw one-item corpus operation remains available in Technical for inspection, but the product surface does not label within-document clusters as corpus themes.
        </p>
      </div>
    );
  }

  return (
    <div className="grid gap-8">
      <section>
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Corpus view</p>
        <h4 className="mt-1 text-xl font-semibold text-ink">Corpus themes</h4>
        <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
          Recurring, cohesion-preserving themes across the supplied sources. A cluster must have at least two supporting sentence units before it is promoted as a theme; one-off evidence remains available in Technical instead of becoming a fake concept.
        </p>
        <p className="mt-2 max-w-3xl text-xs leading-5 text-muted">
          Embedding evidence: {modelName}{dimensions > 0 ? ` · ${dimensions} dimensions` : ""}. Browser semantic analysis requires learned Hugging Face model evidence; it does not substitute a hashed semantic fallback.
        </p>
        <dl className="mt-4 grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-5">
          <Fact label="Corpus items" value={formatInteger(report?.itemCount)} />
          <Fact label="Sources" value={String(sources.length)} />
          <Fact label="Supported themes" value={String(concepts.length)} />
          <Fact label="Low-support units" value={formatInteger(nonConceptUnitCount)} />
          <Fact label="Semantic units" value={String(timeline.length)} />
        </dl>
      </section>

      <section>
        <h4 className="text-lg font-semibold text-ink">Theme evidence</h4>
        {concepts.length ? (
          <div className="mt-3 grid gap-4 lg:grid-cols-2">
            {concepts.map((concept) => {
              const representative = asRecord(concept.representative);
              const relativeSize = maxMembers > 0 ? numberValue(concept.memberUnitCount) / maxMembers : 0;
              const keyTerms = asArray(concept.keyTerms).map((term) => stringValue(term, "")).filter(Boolean);
              return (
                <article key={stringValue(concept.clusterId)} className="rounded-lg border border-line bg-surface p-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h5 className="text-sm font-semibold text-ink">{stringValue(concept.label, stringValue(concept.clusterId))}</h5>
                      <span className="mt-1 block text-xs text-accent">{stringValue(concept.clusterId)}</span>
                    </div>
                    <span className="text-right text-xs text-muted">
                      {formatInteger(concept.memberUnitCount)} units · {formatInteger(concept.sourceItemCount)} sources<br />
                      coherence {formatNumber(concept.coherence)}
                    </span>
                  </div>
                  {keyTerms.length ? (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {keyTerms.map((term) => <span key={term} className="rounded-full bg-zinc-100 px-2 py-1 text-xs text-muted">{term}</span>)}
                    </div>
                  ) : null}
                  <p className="mt-3 text-sm font-semibold leading-6 text-ink">{stringValue(representative?.text)}</p>
                  <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-zinc-100" aria-hidden="true">
                    <div className="h-full rounded-full bg-accent" style={{ width: `${Math.max(3, relativeSize * 100)}%` }} />
                  </div>
                  <dl className="mt-3 grid gap-2 text-xs text-muted">
                    <div className="flex justify-between gap-3"><dt>Representative source</dt><dd className="text-right">{stringValue(representative?.source, stringValue(representative?.sourceId))}</dd></div>
                    {asArray(concept.authors).length ? <div className="flex justify-between gap-3"><dt>Authors</dt><dd className="text-right">{stringValue(concept.authors)}</dd></div> : null}
                  </dl>
                </article>
              );
            })}
          </div>
        ) : (
          <p className="mt-3 rounded-md border border-line bg-surface px-4 py-3 text-sm text-muted">
            No recurring theme met the minimum support and coherence thresholds. This is preferable to promoting unrelated or one-off sentences as concepts.
          </p>
        )}
      </section>
    </div>
  );
}

function OverviewPanel({ documentReport, core, lexical, enrichedStats, clusters }: {
  documentReport: JsonRecord;
  core: JsonRecord | null;
  lexical: JsonRecord | null;
  enrichedStats: JsonRecord | null;
  clusters: JsonRecord[];
}) {
  const scriptProfile = asRecord(core?.scriptProfile);
  const readability = asRecord(lexical?.readability);
  return (
    <div className="grid gap-8">
      <section>
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Document view</p>
        <h4 className="mt-1 text-xl font-semibold text-ink">Document facts</h4>
        <dl className="mt-3 grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <Fact label="Language" value={stringValue(documentReport.language, "undetermined")} />
          <Fact label="Dominant script" value={stringValue(scriptProfile?.dominantScript, "undetermined")} />
          <Fact label="Tokens" value={String(asArray(core?.tokens).length)} />
          <Fact label="Sentences" value={String(asArray(core?.sentences).length)} />
          <Fact label="Paragraphs" value={String(asArray(core?.paragraphs).length)} />
          <Fact label="Lexical density" value={formatNumber(enrichedStats?.lexicalDensity)} />
          <Fact label="Shannon entropy" value={formatNumber(enrichedStats?.shannonEntropy)} />
          <Fact label="Average sentence words" value={formatNumber(readability?.averageSentenceWords)} />
          <Fact label="Average word characters" value={formatNumber(readability?.averageWordChars)} />
        </dl>
      </section>
      <section>
        <div>
          <h4 className="text-lg font-semibold text-ink">Leading semantic concepts</h4>
          {clusters.length ? (
            <ul className="mt-3 grid gap-3">{clusters.slice(0, 6).map((cluster) => (
              <li key={stringValue(cluster.id)} className="text-sm leading-6"><span className="font-medium text-ink">{stringValue(cluster.representativeText)}</span><span className="ml-2 text-muted">mean similarity {formatNumber(cluster.meanSimilarity)}</span></li>
            ))}</ul>
          ) : <p className="mt-2 text-sm text-muted">No semantic clusters were produced.</p>}
        </div>
      </section>
    </div>
  );
}

function KeywordsPanel({ keywords, phraseKeywords, topTerms }: { keywords: JsonRecord[]; phraseKeywords: JsonRecord[]; topTerms: JsonRecord[] }) {
  return <div className="grid gap-8 lg:grid-cols-3"><RankedTextList title="Keywords" items={keywords} /><RankedTextList title="Phrase keywords" items={phraseKeywords} /><RankedTextList title="Top terms" items={topTerms} /></div>;
}

function RankedTextList({ title, items }: { title: string; items: JsonRecord[] }) {
  return (
    <section>
      <h4 className="text-lg font-semibold text-ink">{title}</h4>
      {items.length ? <ol className="mt-3 grid gap-2">{items.map((item, index) => (
        <li key={`${stringValue(item.text ?? item.term)}-${index}`} className="flex items-baseline justify-between gap-3 border-b border-line py-2 text-sm">
          <span className="font-medium text-ink">{stringValue(item.text ?? item.term ?? item.terms)}</span>
          <span className="shrink-0 text-muted">{typeof item.score === "number" ? formatNumber(item.score) : typeof item.count === "number" ? `${item.count}×` : ""}</span>
        </li>
      ))}</ol> : <p className="mt-2 text-sm text-muted">No items.</p>}
    </section>
  );
}

function EntitiesPanel({ entities, model }: { entities: JsonRecord[]; model: JsonRecord | null }) {
  const sentences = asRecordArray(model?.sentences);
  const skipped = sentences.filter((sentence) => sentence.status !== "completed").length;
  return (
    <section>
      <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Model-backed NLP</p>
      <h4 className="mt-1 text-xl font-semibold text-ink">Named entities</h4>
      <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
        Named entity recognition from the Hugging Face token-classification model {stringValue(model?.name, "unknown model")} at revision {stringValue(model?.revision, "unknown").slice(0, 8)}, run on each sentence in its detected language ({asArray(model?.supportedLanguages).join(", ")})
        {skipped ? `; ${skipped} of ${sentences.length} sentences were not labelled because their language is unsupported or undecided (see Sentences)` : ""}. No capitalization heuristic or rule-based entity fallback is used.
      </p>
      {entities.length ? (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-line text-muted">
                <th className="py-2 pr-4 font-medium">Entity</th>
                <th className="py-2 pr-4 font-medium">Type</th>
                <th className="py-2 pr-4 text-right font-medium">Confidence</th>
                <th className="py-2 font-medium">UTF-8 span</th>
              </tr>
            </thead>
            <tbody>
              {entities.map((entity, index) => {
                const span = asRecord(entity.span);
                return (
                  <tr key={`${stringValue(entity.text)}-${index}`} className="border-b border-line/70">
                    <td className="py-3 pr-4 font-medium text-ink">{stringValue(entity.text)}</td>
                    <td className="py-3 pr-4 text-muted">{stringValue(entity.kind)}</td>
                    <td className="py-3 pr-4 text-right text-muted">{formatPercent(entity.score)}</td>
                    <td className="py-3 text-muted">{formatInteger(span?.byte_start)}–{formatInteger(span?.byte_end)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : <p className="mt-3 text-sm text-muted">The model did not identify any named entities.</p>}
    </section>
  );
}

function SemanticMapPanel({ clusters, timeline, unitsById, semantic }: { clusters: JsonRecord[]; timeline: JsonRecord[]; unitsById: Map<string, JsonRecord>; semantic: JsonRecord | null }) {
  const maxMembers = clusters.reduce((max, cluster) => Math.max(max, asArray(cluster.memberUnitIds).length), 0);
  return (
    <div className="grid gap-8">
      <section>
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Document view</p>
        <h4 className="mt-1 text-xl font-semibold text-ink">Semantic map</h4>
        <p className="mt-1 text-sm leading-6 text-muted">Concepts and trajectory for this document only. Upload multiple files together for cross-source Corpus themes.</p>
        <div className="mt-4 grid gap-4 lg:grid-cols-2">{clusters.map((cluster) => {
          const members = asArray(cluster.memberUnitIds).length;
          const relativeSize = maxMembers > 0 ? members / maxMembers : 0;
          return (
            <article key={stringValue(cluster.id)} className="rounded-md border border-line bg-surface p-4">
              <p className="text-sm font-semibold text-ink">{stringValue(cluster.representativeText)}</p>
              <p className="mt-1 text-xs leading-5 text-muted">{stringValue(cluster.id)} · {members} units · mean similarity {formatNumber(cluster.meanSimilarity)}</p>
              <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-zinc-100" aria-hidden="true"><div className="h-full rounded-full bg-accent" style={{ width: `${Math.max(3, relativeSize * 100)}%` }} /></div>
            </article>
          );
        })}</div>
      </section>
      <section>
        <h4 className="text-lg font-semibold text-ink">Semantic trajectory</h4>
        {timeline.length ? <ol className="mt-4 grid gap-3">{timeline.map((point, index) => {
          const unit = unitsById.get(stringValue(point.unitId));
          return <li key={`${stringValue(point.unitId)}-${index}`} className="grid gap-1 border-l-2 border-line pl-4 sm:grid-cols-[minmax(0,1fr)_auto] sm:gap-4"><span className="text-sm leading-6 text-ink">{stringValue(unit?.text, stringValue(point.unitId))}</span><span className="text-xs text-muted">{stringValue(point.clusterId)} · shift {formatNumber(point.semanticShift)}</span></li>;
        })}</ol> : <p className="mt-3 text-sm text-muted">No semantic timeline was produced.</p>}
      </section>
      <section><h4 className="text-lg font-semibold text-ink">Hotspots and neighborhood evidence</h4><JsonBlock value={{ hotspots: semantic?.hotspots, neighbors: semantic?.neighbors }} /></section>
    </div>
  );
}

function TechnicalPanel({ documentReport, semanticReport, corpusReport }: { documentReport: JsonRecord; semanticReport: JsonRecord | null; corpusReport: JsonRecord | null }) {
  return (
    <div className="grid gap-4">
      <details className="rounded-md border border-line bg-surface px-4 py-3" open><summary className="cursor-pointer text-sm font-semibold text-ink">Document analysis JSON</summary><JsonBlock value={documentReport} /></details>
      <details className="rounded-md border border-line bg-surface px-4 py-3"><summary className="cursor-pointer text-sm font-semibold text-ink">Semantic map JSON</summary><JsonBlock value={semanticReport} /></details>
      <details className="rounded-md border border-line bg-surface px-4 py-3"><summary className="cursor-pointer text-sm font-semibold text-ink">Corpus analysis JSON</summary><JsonBlock value={corpusReport} /></details>
    </div>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return <div className="border-b border-line pb-2"><dt className="text-muted">{label}</dt><dd className="mt-1 font-medium text-ink">{value}</dd></div>;
}

function JsonBlock({ value }: { value: unknown }) {
  return <pre className="mt-3 max-h-[36rem] overflow-auto whitespace-pre-wrap break-words rounded-md bg-zinc-950 p-4 text-xs leading-5 text-zinc-100">{JSON.stringify(value ?? null, null, 2)}</pre>;
}
