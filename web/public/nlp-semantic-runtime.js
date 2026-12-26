import { assertAnalysisTextBudget, assertAnalysisSentenceBudget } from "./nlp-analysis-budget.js";
// Canonical browser NER from @moritzbrantner/text-linguistics-wasm, copied by build-wasm-assets.sh.
import { createBrowserNer } from "./ner/browser-ner.js";

const semanticEmbeddingModel = "onnx-community/all-MiniLM-L6-v2-ONNX";
// Model work stops when it has reported nothing for this long. A slow download that still
// moves is not a failure.
const modelSilenceTimeoutMs = 45_000;
// A batch is padded to its longest text, so small batches of similar length finish sooner.
const semanticEmbeddingBatchSize = 8;
const namedEntityBatchSize = 16;
const maxCachedVectors = 2048;
let semanticWorkerInstance = null;
let semanticWorkerRequestSequence = 0;
const pendingSemanticWorkerRequests = new Map();
const browserNer = createBrowserNer();
// Vectors of this session's texts: the semantic map and corpus themes embed a text once.
const embeddingCache = { modelName: null, dimensions: null, vectors: new Map() };

/** Calls `onSilence` once `touch` was not called for `modelSilenceTimeoutMs`. */
function silenceTimer(onSilence) {
  let timer = setTimeout(onSilence, modelSilenceTimeoutMs);
  return {
    touch() {
      clearTimeout(timer);
      timer = setTimeout(onSilence, modelSilenceTimeoutMs);
    },
    stop: () => clearTimeout(timer),
  };
}

/**
 * Turns Transformers.js per-file events into `{ kind: "download", loadedBytes, totalBytes }`,
 * at most one per 150 ms, and calls `touch` for every event.
 */
function downloadProgress(touch, onProgress) {
  const files = new Map();
  let reportedAt = 0;
  return (detail) => {
    touch();
    if (detail?.status !== "progress" || !(detail.total > 0)) return;
    files.set(detail.file, detail);
    const now = Date.now();
    if (now - reportedAt < 150 && detail.loaded < detail.total) return;
    reportedAt = now;
    let loadedBytes = 0;
    let totalBytes = 0;
    for (const file of files.values()) {
      loadedBytes += file.loaded;
      totalBytes += file.total;
    }
    onProgress?.({ kind: "download", loadedBytes, totalBytes });
  };
}

function fromWasmValue(value) {
  if (value instanceof Map) {
    return Object.fromEntries(
      Array.from(value.entries(), ([key, entry]) => [key, fromWasmValue(entry)]),
    );
  }

  if (Array.isArray(value)) {
    return value.map(fromWasmValue);
  }

  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, fromWasmValue(entry)]),
    );
  }

  return value;
}

function surfaceResult(response) {
  const value = response?.value;
  return value?.result ?? value ?? {};
}

function semanticUnitTexts(documentResult, sourceText) {
  const core = documentResult?.core ?? {};
  const sentenceTexts = Array.isArray(core.sentences)
    ? core.sentences.map((sentence) => sentence?.text).filter((text) => typeof text === "string" && text.length > 0)
    : [];
  const paragraphTexts = Array.isArray(core.paragraphs)
    ? core.paragraphs.map((paragraph) => paragraph?.text).filter((text) => typeof text === "string" && text.length > 0)
    : [];
  return Array.from(new Set([...sentenceTexts, ...paragraphTexts, sourceText]));
}

function hasSuppliedSemanticEvidence(input) {
  // Preserve caller-owned metadata and malformed evidence for Rust validation.
  // An empty list without model metadata still means no supplied embeddings.
  return Object.hasOwn(input, "embeddingModel")
    || (Object.hasOwn(input, "importedEmbeddings")
      && (!Array.isArray(input.importedEmbeddings) || input.importedEmbeddings.length > 0));
}

function semanticWorkerError(error) {
  return error instanceof Error ? error : new Error(String(error));
}

function resetSemanticWorker(error) {
  const worker = semanticWorkerInstance;
  semanticWorkerInstance = null;
  worker?.terminate();

  const failure = semanticWorkerError(error);
  for (const pending of pendingSemanticWorkerRequests.values()) {
    pending.reject(failure);
  }
  pendingSemanticWorkerRequests.clear();
}

function semanticWorker() {
  if (semanticWorkerInstance) {
    return semanticWorkerInstance;
  }
  if (typeof Worker === "undefined") {
    throw new Error("Web Workers are unavailable in this browser.");
  }

  const worker = new Worker(new URL("./nlp-semantic-worker.js", import.meta.url), { type: "module" });
  semanticWorkerInstance = worker;
  worker.addEventListener("message", (event) => {
    const id = event.data?.id;
    const pending = pendingSemanticWorkerRequests.get(id);
    if (!pending) {
      return;
    }
    if (event.data?.progress) {
      pending.onDownload(event.data.progress);
      return;
    }
    pendingSemanticWorkerRequests.delete(id);
    if (event.data?.error) {
      pending.reject(new Error(event.data.error));
    } else {
      pending.resolve(event.data);
    }
  });
  worker.addEventListener("error", (event) => {
    resetSemanticWorker(event.message || "Semantic model worker failed.");
  });
  return worker;
}

function requestSemanticEmbeddings(texts, onDownload) {
  const id = ++semanticWorkerRequestSequence;
  return new Promise((resolve, reject) => {
    let worker;
    try {
      worker = semanticWorker();
    } catch (error) {
      reject(semanticWorkerError(error));
      return;
    }

    pendingSemanticWorkerRequests.set(id, { resolve, reject, onDownload });
    try {
      worker.postMessage({ id, texts });
    } catch (error) {
      pendingSemanticWorkerRequests.delete(id);
      reject(semanticWorkerError(error));
    }
  });
}

/**
 * Each sentence's language from the Rust per-sentence routing records (matched by
 * UTF-8 start offset), or the caller's language hint for every sentence.
 */
function sentenceLanguages(documentResult, sentences, languageHint) {
  if (typeof languageHint === "string" && languageHint.trim()) {
    return sentences.map(() => ({ language: languageHint, source: "input" }));
  }
  const records = Array.isArray(documentResult?.linguistic?.sentences) ? documentResult.linguistic.sentences : [];
  const byStart = new Map(records.map((record) => [Number(record?.span?.byte_start), record]));
  return sentences.map((sentence) => {
    const record = byStart.get(Number(sentence?.span?.byte_start ?? 0));
    return { language: typeof record?.language === "string" ? record.language : null, source: "detected" };
  });
}

/**
 * Runs the browser NER model once per sentence language. Sentences in unsupported
 * languages are reported as such without loading the model; sentences with an
 * undecided language are not labelled.
 */
async function modelNamedEntities(documentResult, input, onProgress) {
  const sentences = Array.isArray(documentResult?.core?.sentences) ? documentResult.core.sentences : [];
  const languages = sentenceLanguages(documentResult, sentences, input?.languageHint);
  const groups = new Map();
  const sentenceReports = sentences.map((sentence, index) => {
    const { language, source } = languages[index];
    if (typeof sentence?.text === "string" && sentence.text.length > 0 && language !== null) {
      if (!groups.has(language)) groups.set(language, []);
      groups.get(language).push({ id: index, text: sentence.text, byteStart: Number(sentence?.span?.byte_start ?? 0) });
    }
    return { sentenceIndex: index, language, languageSource: source, status: "unknown-language", entityCount: 0, truncated: false };
  });

  const controller = new AbortController();
  const silence = silenceTimer(() => {
    controller.abort(new Error(`The named entity model did not respond for ${modelSilenceTimeoutMs / 1000} seconds.`));
  });
  const onDownload = downloadProgress(silence.touch, onProgress);
  const batches = [];
  for (const [language, segments] of groups) {
    for (let offset = 0; offset < segments.length; offset += namedEntityBatchSize) {
      batches.push({ language, segments: segments.slice(offset, offset + namedEntityBatchSize) });
    }
  }
  const total = batches.reduce((sum, batch) => sum + batch.segments.length, 0);
  let done = 0;
  const entities = [];
  try {
    for (const { language, segments } of batches) {
      const result = await browserNer.analyze(
        { language, segments },
        { signal: controller.signal, onProgress: ({ detail }) => onDownload(detail) },
      );
      silence.touch();
      done += segments.length;
      onProgress?.({ kind: "sentences", done, total });
      for (const segment of result.segments) {
        Object.assign(sentenceReports[segment.id], {
          status: result.status,
          entityCount: segment.entityCount,
          truncated: segment.truncated,
        });
      }
      for (const entity of result.entities) {
        entities.push({
          text: entity.text,
          kind: entity.label,
          score: entity.score,
          span: { byte_start: entity.byteStart, byte_end: entity.byteEnd },
          sentenceIndex: entity.segmentId,
          language,
        });
      }
    }
  } finally {
    silence.stop();
  }
  entities.sort((left, right) => left.span.byte_start - right.span.byte_start);
  const { model } = browserNer.capabilities();
  return {
    model: {
      name: model.id,
      revision: model.revision,
      supportedLanguages: model.supportedLanguages,
      sentences: sentenceReports,
    },
    entities,
  };
}

async function runModelBackedDocumentAnalysis(wasm, request, onProgress) {
  const response = fromWasmValue(wasm.runOperation(request));
  const result = surfaceResult(response);
  const namedEntities = await modelNamedEntities(result, request?.input, onProgress);
  result.namedEntities = namedEntities.entities;
  result.namedEntityModel = namedEntities.model;
  return response;
}

async function modelEmbeddingEvidence(texts, onProgress) {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new Error("Semantic model analysis requires at least one text unit.");
  }

  const cache = embeddingCache;
  if (cache.vectors.size + texts.length > maxCachedVectors) {
    cache.vectors.clear();
  }
  const missing = Array.from(new Set(texts))
    .filter((text) => !cache.vectors.has(text))
    .sort((left, right) => left.length - right.length);
  const silence = silenceTimer(() => {
    resetSemanticWorker(new Error(`The semantic model did not respond for ${modelSilenceTimeoutMs / 1000} seconds.`));
  });
  const onDownload = downloadProgress(silence.touch, onProgress);

  try {
    for (let offset = 0; offset < missing.length; offset += semanticEmbeddingBatchSize) {
      const batchTexts = missing.slice(offset, offset + semanticEmbeddingBatchSize);
      const modelResult = await requestSemanticEmbeddings(batchTexts, onDownload);
      silence.touch();
      const batchVectors = modelResult?.vectors;
      const batchDimensions = modelResult?.dimensions;
      const batchModelName = modelResult?.modelName || semanticEmbeddingModel;
      if (
        !Array.isArray(batchVectors)
        || batchVectors.length !== batchTexts.length
        || !Array.isArray(batchVectors[0])
        || !Number.isInteger(batchDimensions)
        || batchDimensions <= 0
        || batchVectors.some((vector) => !Array.isArray(vector) || vector.length !== batchDimensions)
      ) {
        throw new Error(`Hugging Face semantic model ${semanticEmbeddingModel} returned an unexpected embedding shape.`);
      }
      if (cache.dimensions !== null && cache.dimensions !== batchDimensions) {
        throw new Error(`Hugging Face semantic model ${semanticEmbeddingModel} changed embedding dimensions between batches.`);
      }
      if (cache.modelName !== null && cache.modelName !== batchModelName) {
        throw new Error(`Hugging Face semantic model identity changed between embedding batches.`);
      }

      cache.dimensions = batchDimensions;
      cache.modelName = batchModelName;
      batchTexts.forEach((text, index) => cache.vectors.set(text, batchVectors[index]));
      onProgress?.({ kind: "sentences", done: offset + batchTexts.length, total: missing.length });
    }
  } finally {
    silence.stop();
  }

  return {
    importedEmbeddings: texts.map((text) => ({ text, vector: cache.vectors.get(text) })),
    embeddingModel: {
      name: cache.modelName,
      dimensions: cache.dimensions,
      maxTokens: 256,
    },
  };
}

function documentSemanticUnits(wasm, id, text) {
  const segmentationResponse = fromWasmValue(
    wasm.runOperation({
      operation: "analysis.document",
      input: {
        id,
        text,
        profile: "deterministic",
        linguistics: { mode: "off" },
        embedding: { mode: "off" },
      },
    }),
  );
  const result = surfaceResult(segmentationResponse);
  return {
    texts: semanticUnitTexts(result, text),
    sentenceCount: result.core?.sentences?.length ?? 0,
  };
}

async function computeModelBackedSemanticMap(wasm, request, texts, onProgress) {
  const input = request?.input ?? {};
  const evidence = await modelEmbeddingEvidence(texts, onProgress);

  return fromWasmValue(
    wasm.runOperation({
      ...request,
      input: {
        ...input,
        ...evidence,
      },
    }),
  );
}

async function runModelBackedSemanticMap(wasm, request, onProgress) {
  const input = request?.input ?? {};
  const text = typeof input.text === "string" ? input.text : "";
  const units = text.trim() ? documentSemanticUnits(wasm, input.id ?? "semantic-doc", text) : null;
  assertAnalysisSentenceBudget(units?.sentenceCount ?? 0);
  if (!units || hasSuppliedSemanticEvidence(input)) {
    return fromWasmValue(wasm.runOperation(request));
  }

  return computeModelBackedSemanticMap(wasm, request, units.texts, onProgress);
}

function validSemanticCorpusItems(input) {
  const items = input?.items;
  if (!Array.isArray(items) || items.length === 0) {
    return null;
  }
  const ids = new Set();
  for (const item of items) {
    if (
      typeof item?.id !== "string"
      || !item.id.trim()
      || typeof item?.text !== "string"
      || !item.text.trim()
      || ids.has(item.id)
    ) {
      return null;
    }
    ids.add(item.id);
  }
  return items;
}

async function computeModelBackedSemanticCorpus(wasm, request, texts, onProgress) {
  const input = request?.input ?? {};
  const evidence = await modelEmbeddingEvidence(texts, onProgress);

  return fromWasmValue(
    wasm.runOperation({
      ...request,
      input: {
        ...input,
        ...evidence,
      },
    }),
  );
}

async function runModelBackedSemanticCorpus(wasm, request, onProgress) {
  const input = request?.input ?? {};
  const items = validSemanticCorpusItems(input);
  let sentenceCount = 0;
  const texts = new Set();
  for (const item of items ?? []) {
    const units = documentSemanticUnits(wasm, item.id, item.text);
    sentenceCount += units.sentenceCount;
    // Count occurrences before deduplicating embedding inputs.
    assertAnalysisSentenceBudget(sentenceCount);
    for (const text of units.texts) texts.add(text);
  }
  if (!items || hasSuppliedSemanticEvidence(input)) {
    return fromWasmValue(wasm.runOperation(request));
  }

  return computeModelBackedSemanticCorpus(wasm, request, Array.from(texts), onProgress);
}

export function createTextAnalysisRuntime(wasm, coreWasm) {
  return {
    packageSurface: () => fromWasmValue(wasm.packageSurface()),
    runOperation: async (request, { onProgress } = {}) => {
      assertAnalysisTextBudget(request);
      const input = request?.input;
      const texts = request?.operation === "analysis.semantic-corpus" && Array.isArray(input?.items)
        ? input.items.map((item) => item?.text)
        : [input?.text];
      let sentenceCount = 0;
      for (const text of texts) {
        if (typeof text !== "string") continue;
        // Count with the same Rust splitter before lexical, linguistic or semantic work.
        const statistics = surfaceResult(fromWasmValue(coreWasm.runOperation({
          operation: "text.statistics", input: { text },
        })));
        sentenceCount += statistics.sentenceCount;
        assertAnalysisSentenceBudget(sentenceCount);
      }
      if (request?.operation === "analysis.document" && input?.namedEntities?.mode === "huggingFace") {
        return runModelBackedDocumentAnalysis(wasm, request, onProgress);
      }
      if (request?.operation === "analysis.semantic-map") {
        return runModelBackedSemanticMap(wasm, request, onProgress);
      }
      if (request?.operation === "analysis.semantic-corpus") {
        return runModelBackedSemanticCorpus(wasm, request, onProgress);
      }
      return fromWasmValue(wasm.runOperation(request));
    },
  };
}
