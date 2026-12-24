import {
  languageName,
  sentenceViews,
  type OperationStatus,
  type PassageView,
  type ReportingNode,
  type ReportingView,
  type ScopeNode,
  type ScopeView,
  type SyntaxView,
} from "./sentence-operations";
import type { JsonRecord } from "./report-values";

const statusLabels: Record<OperationStatus, string> = {
  supported: "Supported",
  partial: "Partial",
  unsupported: "Unsupported",
  unknown: "Unknown",
  "rust-only": "Rust only",
};

const statusStyles: Record<OperationStatus, string> = {
  supported: "border-emerald-300 bg-emerald-50 text-emerald-900",
  partial: "border-amber-300 bg-amber-50 text-amber-900",
  unsupported: "border-zinc-300 bg-zinc-100 text-zinc-800",
  unknown: "border-zinc-300 bg-white text-zinc-700",
  "rust-only": "border-sky-300 bg-sky-50 text-sky-900",
};

function Passage({ passage, label }: { passage: PassageView; label: string }) {
  return (
    <span title={`${label}, UTF-8 bytes ${passage.byteStart}–${passage.byteEnd}`} data-byte-start={passage.byteStart} data-byte-end={passage.byteEnd}>
      {passage.text}
    </span>
  );
}

function ReportingTree({ node }: { node: ReportingNode }) {
  const kind = node.kind === "belief" ? "belief" : "speech";
  return (
    <li className="mt-2" aria-label={`${kind} construction: ${node.source?.text ?? "no stated source"} ${node.cue.text}`}>
      <p className="text-sm text-ink">
        <span className="font-semibold">
          {node.source ? <Passage passage={node.source} label="source" /> : <em className="font-normal text-muted">no stated source</em>}
        </span>
        {" — "}
        <em><Passage passage={node.cue} label="cue" /></em>
        <span className="ml-2 text-xs text-muted">
          {kind} · {node.form === "direct" ? "quotation" : "clausal complement"} · cue bytes {node.cue.byteStart}–{node.cue.byteEnd} · parse confidence {node.confidence.toFixed(2)}
        </span>
      </p>
      <div className="ml-4 border-l-2 border-line pl-3">
        <p className="text-sm text-muted">
          content “<Passage passage={node.content} label="content" />” · bytes {node.content.byteStart}–{node.content.byteEnd}
        </p>
        {node.children.length > 0 ? (
          <ul>
            {node.children.map((child) => <ReportingTree key={child.id} node={child} />)}
          </ul>
        ) : null}
      </div>
    </li>
  );
}

function ReportingSection({ reporting }: { reporting: ReportingView }) {
  return (
    <div className="mt-3" aria-label="Reported speech and belief">
      <p className="text-sm font-semibold text-ink">
        Reported speech and belief{" "}
        <span className={`ml-1 inline-block rounded-full border px-2 py-0.5 text-xs font-semibold ${statusStyles[reporting.status]}`}>
          {statusLabels[reporting.status]}
        </span>
      </p>
      <p className="mt-1 text-xs text-muted">
        {reporting.producer ? <span className="font-mono text-ink">{reporting.producer}</span> : null}
        {reporting.producer && reporting.detail ? " · " : null}
        {reporting.detail}
      </p>
      {reporting.roots.length > 0 ? (
        <>
          <ul>{reporting.roots.map((node) => <ReportingTree key={node.id} node={node} />)}</ul>
          <p className="mt-2 text-xs text-muted">
            This records what the text reports. It does not say that a source endorses the content, that anyone holds the
            belief, or that the content is true.
          </p>
        </>
      ) : reporting.status === "supported" ? (
        <p className="mt-1 text-xs text-muted">No reporting or belief construction in this sentence.</p>
      ) : null}
    </div>
  );
}

const scopeKindLabels: Record<ScopeNode["kind"], string> = {
  negation: "negation",
  uncertainty: "uncertainty in the text",
  hypothetical: "conditional",
};

function ScopeTree({ node }: { node: ScopeNode }) {
  const kind = scopeKindLabels[node.kind];
  return (
    <li className="mt-2" aria-label={`${kind} operator: ${node.cue.text}`}>
      <p className="text-sm text-ink">
        <span className="font-semibold">{kind}</span>
        {" "}
        <em><Passage passage={node.cue} label="cue" /></em>
        <span className="ml-2 text-xs text-muted">
          {node.cueRelation ? `${node.cueRelation} · ` : null}cue bytes {node.cue.byteStart}–{node.cue.byteEnd}
          {node.confidence !== null ? ` · parse confidence ${node.confidence.toFixed(2)}` : null}
        </span>
      </p>
      <div className="ml-4 border-l-2 border-line pl-3 text-sm text-muted">
        {node.resolved && node.scope ? (
          <>
            <p>
              {node.kind === "hypothetical" ? "antecedent" : "modifies"}{" "}
              {node.head && node.kind !== "hypothetical" ? (
                <>
                  <em><Passage passage={node.head} label="head" /></em>{" in "}
                </>
              ) : null}
              “<Passage passage={node.scope} label="scope" />” · bytes {node.scope.byteStart}–{node.scope.byteEnd}
            </p>
            {node.consequent ? (
              <p>
                consequent “<Passage passage={node.consequent} label="consequent" />” · bytes {node.consequent.byteStart}–
                {node.consequent.byteEnd}
              </p>
            ) : null}
            {node.reportingTarget ? <p>applies to the construction {node.reportingTarget.label}</p> : null}
          </>
        ) : (
          <p>unresolved scope: {node.unresolvedReason ?? "the parse does not determine it"}</p>
        )}
        {node.reportedWithin ? <p>inside the content of {node.reportedWithin.label}</p> : null}
        {node.children.length > 0 ? (
          <ul>
            {node.children.map((child) => <ScopeTree key={child.id} node={child} />)}
          </ul>
        ) : null}
      </div>
    </li>
  );
}

function ScopeSection({ scope }: { scope: ScopeView }) {
  return (
    <div className="mt-3" aria-label="Negation, uncertainty and conditionals">
      <p className="text-sm font-semibold text-ink">
        Negation, uncertainty and conditionals{" "}
        <span className={`ml-1 inline-block rounded-full border px-2 py-0.5 text-xs font-semibold ${statusStyles[scope.status]}`}>
          {statusLabels[scope.status]}
        </span>
      </p>
      <p className="mt-1 text-xs text-muted">
        {scope.producer ? <span className="font-mono text-ink">{scope.producer}</span> : null}
        {scope.producer && scope.detail ? " · " : null}
        {scope.detail}
      </p>
      {scope.roots.length > 0 ? (
        <>
          <ul>{scope.roots.map((node) => <ScopeTree key={node.id} node={node} />)}</ul>
          <p className="mt-2 text-xs text-muted">
            These mark how the text frames its content. A negated belief is not a false statement, an uncertain or
            conditional event is not one that happened, and parse confidence is about the parser, not the text.
          </p>
        </>
      ) : scope.status === "supported" ? (
        <p className="mt-1 text-xs text-muted">No negation, uncertainty or conditional in this sentence.</p>
      ) : null}
    </div>
  );
}

function SyntaxSection({ syntax }: { syntax: SyntaxView | null }) {
  if (!syntax) return null;
  return (
    <div className="mt-4 border-t border-line pt-3">
      <p className="text-sm font-semibold text-ink">Syntax</p>
      <p className="mt-1 text-xs text-muted">
        <span className="font-mono text-ink">{syntax.producer}</span> · {syntax.models}
      </p>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[36rem] border-collapse text-left text-sm" aria-label="Syntactic words">
          <thead>
            <tr className="border-b border-line text-muted">
              <th className="py-1 pr-3 font-medium">Word</th>
              <th className="py-1 pr-3 font-medium">Lemma</th>
              <th className="py-1 pr-3 font-medium">UPOS</th>
              <th className="py-1 pr-3 font-medium">Features</th>
              <th className="py-1 font-medium">Head and relation</th>
            </tr>
          </thead>
          <tbody>
            {syntax.words.map((word) => (
              <tr key={word.index} className="border-b border-line/70 align-top">
                <th scope="row" className="py-1 pr-3 font-medium text-ink">
                  {word.form}
                  {word.token ? <span className="ml-1 text-xs font-normal text-muted">(in {word.token})</span> : null}
                </th>
                <td className="py-1 pr-3">{word.lemma ?? "–"}</td>
                <td className="py-1 pr-3 font-mono text-xs">{word.upos ?? "–"}</td>
                <td className="py-1 pr-3 font-mono text-xs break-all">{word.feats}</td>
                <td className="py-1">
                  <span className="font-mono text-xs">{word.relation}</span>
                  {word.head ? ` → ${word.head}` : " (sentence root)"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function SentencesPanel({ documentReport }: { documentReport: JsonRecord | null }) {
  const sentences = sentenceViews(documentReport);
  return (
    <section>
      <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Per-sentence routing</p>
      <h4 className="mt-1 text-xl font-semibold text-ink">Sentences</h4>
      <p className="mt-1 max-w-3xl text-sm leading-6 text-muted">
        Each sentence is analyzed in its own detected language. Language-detection confidence is the detector&apos;s
        relative score between languages; it is not model or extraction confidence. Operations without a producer for a
        sentence&apos;s language say so instead of borrowing another language&apos;s results, and no relation is drawn across
        sentences.
      </p>
      <div className="mt-4 grid gap-4">
        {sentences.map((sentence) => (
          <article
            key={sentence.index}
            className="rounded-md border border-line bg-surface p-4"
            aria-label={`Sentence ${sentence.index + 1}: ${languageName(sentence.language)}`}
          >
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="text-sm font-semibold text-ink">
                Sentence {sentence.index + 1} · {languageName(sentence.language)}
              </p>
              <p className="text-xs text-muted">UTF-8 bytes {sentence.byteStart}–{sentence.byteEnd}</p>
            </div>
            <blockquote className="mt-2 border-l-2 border-line pl-3 text-base leading-7 text-ink">{sentence.text}</blockquote>
            <p className="mt-2 text-xs text-muted">Language: {sentence.detection}</p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-line text-muted">
                    <th className="py-2 pr-4 font-medium">Operation</th>
                    <th className="py-2 pr-4 font-medium">Status</th>
                    <th className="py-2 font-medium">Producer and evidence</th>
                  </tr>
                </thead>
                <tbody>
                  {sentence.rows.map((row) => (
                    <tr key={row.operation} className="border-b border-line/70 align-top">
                      <th scope="row" className="py-2 pr-4 font-medium text-ink">{row.label}</th>
                      <td className="py-2 pr-4">
                        <span className={`inline-block rounded-full border px-2 py-0.5 text-xs font-semibold ${statusStyles[row.status]}`}>
                          {statusLabels[row.status]}
                        </span>
                      </td>
                      <td className="py-2 text-muted">
                        {row.producer ? <span className="font-mono text-xs text-ink">{row.producer}</span> : null}
                        {row.producer && row.detail ? " · " : null}
                        {row.detail}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <ReportingSection reporting={sentence.reporting} />
            <ScopeSection scope={sentence.scope} />
            <SyntaxSection syntax={sentence.syntax} />
          </article>
        ))}
      </div>
    </section>
  );
}
