export type OcrLanguage = "eng" | "deu" | "eng+deu" | "spa";

export interface BrowserTextIngestOptions {
  ocrLanguage: OcrLanguage;
  ocrScannedPdfPages?: boolean;
  /** Stops before the next PDF page. */
  signal?: AbortSignal;
}

export interface BrowserTextIngestResult {
  text: string;
  sourceLabel: string;
  method: "text" | "markup" | "pdf" | "pdf+ocr" | "ocr";
  pageCount?: number;
  ocrPageCount?: number;
  /** Mean certainty of the recognised pages in percent, as Tesseract reports it. */
  ocrConfidence?: number;
}

type ProgressReporter = (message: string) => void;

type OcrWorker = {
  recognize: (image: File | HTMLCanvasElement) => Promise<{ data: { text: string; confidence: number } }>;
  terminate: () => Promise<void>;
};

type TesseractApi = {
  createWorker: (
    languages: string | string[],
    oem?: number,
    options?: { logger?: (message: { status?: string; progress?: number }) => void },
  ) => Promise<OcrWorker>;
};

type PdfTextItem = { str?: string; hasEOL?: boolean };
type PdfPage = {
  getTextContent: () => Promise<{ items: PdfTextItem[] }>;
  getViewport: (options: { scale: number }) => { width: number; height: number };
  render: (options: {
    canvasContext: CanvasRenderingContext2D;
    viewport: { width: number; height: number };
  }) => { promise: Promise<void> };
};
type PdfDocument = {
  numPages: number;
  getPage: (pageNumber: number) => Promise<PdfPage>;
};
type PdfJsApi = {
  GlobalWorkerOptions: { workerSrc: string };
  getDocument: (options: { data: Uint8Array }) => { promise: Promise<PdfDocument> };
};

declare global {
  interface Window {
    Tesseract?: TesseractApi;
    pdfjsLib?: PdfJsApi;
  }
}

const TESSERACT_SCRIPT = "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js";
const PDF_JS_SCRIPT = "https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.min.js";
const PDF_JS_WORKER = "https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.worker.min.js";
const MAX_FILE_BYTES = 64 * 1024 * 1024;
const MAX_PDF_PAGES = 100;
const TEXT_EXTENSIONS = new Set([
  "txt",
  "md",
  "markdown",
  "csv",
  "tsv",
  "json",
  "yaml",
  "yml",
  "log",
  "srt",
  "vtt",
]);
const MARKUP_EXTENSIONS = new Set(["html", "htm", "xml", "xhtml"]);
const IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"]);
const scriptLoads = new Map<string, Promise<void>>();

export const browserTextFileAccept = [
  ".txt",
  ".md",
  ".markdown",
  ".csv",
  ".tsv",
  ".json",
  ".yaml",
  ".yml",
  ".log",
  ".srt",
  ".vtt",
  ".html",
  ".htm",
  ".xml",
  ".xhtml",
  ".pdf",
  "image/*",
].join(",");

export function normalizeExtractedText(text: string): string {
  return text
    .replace(/\r\n?/g, "\n")
    .replace(/[\t ]+\n/g, "\n")
    .replace(/[\t ]{2,}/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function extractMarkupText(
  markup: string,
  mimeType: DOMParserSupportedType = "text/html",
): string {
  const documentNode = new DOMParser().parseFromString(markup, mimeType);
  if (mimeType === "text/html") {
    for (const node of documentNode.querySelectorAll("script, style, noscript, template")) {
      node.remove();
    }
  }
  return normalizeExtractedText(documentNode.body?.textContent ?? documentNode.documentElement.textContent ?? "");
}

export async function ingestBrowserFile(
  file: File,
  options: BrowserTextIngestOptions,
  reportProgress: ProgressReporter = () => undefined,
): Promise<BrowserTextIngestResult> {
  if (file.size > MAX_FILE_BYTES) {
    throw new Error(`${file.name} is larger than 64 MB. Open a smaller file, or paste the part you need.`);
  }

  const extension = fileExtension(file.name);
  if (file.type === "application/pdf" || extension === "pdf") {
    return extractPdf(file, options, reportProgress);
  }

  if (file.type.startsWith("image/") || IMAGE_EXTENSIONS.has(extension)) {
    reportProgress("Loading the text recognition program…");
    const worker = await createOcrWorker(options.ocrLanguage, reportProgress);
    try {
      reportProgress(`Recognizing text in ${file.name}…`);
      const result = await worker.recognize(file);
      const text = normalizeExtractedText(result.data.text);
      if (!text) {
        throw new Error(`No text was recognised in ${file.name}. Try a sharper, straight picture of printed text, and check the language of photos and scans.`);
      }
      return { text, sourceLabel: file.name, method: "ocr", ocrPageCount: 1, ocrConfidence: result.data.confidence };
    } finally {
      await worker.terminate();
    }
  }

  if (MARKUP_EXTENSIONS.has(extension) || file.type === "text/html" || file.type.includes("xml")) {
    reportProgress(`Reading ${file.name}…`);
    const source = await file.text();
    const mimeType: DOMParserSupportedType = extension === "xml" || extension === "xhtml" || file.type.includes("xml")
      ? "application/xml"
      : "text/html";
    const text = extractMarkupText(source, mimeType);
    if (!text) {
      throw new Error(`${file.name} contains no readable text.`);
    }
    return { text, sourceLabel: file.name, method: "markup" };
  }

  if (TEXT_EXTENSIONS.has(extension) || file.type.startsWith("text/") || file.type === "application/json") {
    reportProgress(`Reading ${file.name}…`);
    const text = normalizeExtractedText(await file.text());
    if (!text) {
      throw new Error(`${file.name} is empty.`);
    }
    return { text, sourceLabel: file.name, method: "text" };
  }

  throw new Error(
    `${file.name} is a kind of file this page cannot read. Open a text, Markdown, CSV, JSON, HTML, XML or subtitle file, a PDF or a picture. Save Word documents as PDF first.`,
  );
}

async function extractPdf(
  file: File,
  options: BrowserTextIngestOptions,
  reportProgress: ProgressReporter,
): Promise<BrowserTextIngestResult> {
  reportProgress("Loading the PDF reader…");
  const pdfjs = await loadPdfJs();
  const data = new Uint8Array(await file.arrayBuffer());
  const documentNode = await pdfjs.getDocument({ data }).promise.catch((caught: unknown) => {
    const locked = caught instanceof Error && caught.name === "PasswordException";
    throw new Error(locked
      ? `${file.name} is protected with a password. Save a copy without it and open that.`
      : `${file.name} could not be read as a PDF. It may be damaged.`);
  });
  if (documentNode.numPages > MAX_PDF_PAGES) {
    throw new Error(`${file.name} has ${documentNode.numPages} pages. This page reads up to ${MAX_PDF_PAGES}. Save the part you need as its own PDF.`);
  }

  const pages: string[] = [];
  let worker: OcrWorker | null = null;
  let ocrPageCount = 0;
  let ocrConfidenceSum = 0;
  try {
    for (let pageNumber = 1; pageNumber <= documentNode.numPages; pageNumber += 1) {
      options.signal?.throwIfAborted();
      reportProgress(`Reading page ${pageNumber} of ${documentNode.numPages}…`);
      const page = await documentNode.getPage(pageNumber);
      const textContent = await page.getTextContent();
      let pageText = normalizeExtractedText(
        textContent.items
          .map((item) => `${item.str ?? ""}${item.hasEOL ? "\n" : " "}`)
          .join(""),
      );

      if ((options.ocrScannedPdfPages ?? true) && pageText.length < 20) {
        worker ??= await createOcrWorker(options.ocrLanguage, reportProgress);
        reportProgress(`Page ${pageNumber} is a picture. Recognising its text…`);
        const recognised = await ocrPdfPage(page, worker);
        pageText = recognised.text;
        if (pageText) {
          ocrPageCount += 1;
          ocrConfidenceSum += recognised.confidence;
        }
      }

      if (pageText) {
        pages.push(pageText);
      }
    }
  } finally {
    if (worker) {
      await worker.terminate();
    }
  }

  const text = normalizeExtractedText(pages.join("\n\n"));
  if (!text) {
    throw new Error(`No text was found in ${file.name}. If it is a scan, check the language of photos and scans.`);
  }

  return {
    text,
    sourceLabel: file.name,
    method: ocrPageCount > 0 ? "pdf+ocr" : "pdf",
    pageCount: documentNode.numPages,
    ocrPageCount,
    ...(ocrPageCount > 0 ? { ocrConfidence: ocrConfidenceSum / ocrPageCount } : {}),
  };
}

async function ocrPdfPage(page: PdfPage, worker: OcrWorker): Promise<{ text: string; confidence: number }> {
  const viewport = page.getViewport({ scale: 1.75 });
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.ceil(viewport.width));
  canvas.height = Math.max(1, Math.ceil(viewport.height));
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("The browser could not create a canvas for PDF OCR.");
  }
  await page.render({ canvasContext: context, viewport }).promise;
  const result = await worker.recognize(canvas);
  return { text: normalizeExtractedText(result.data.text), confidence: result.data.confidence };
}

async function createOcrWorker(
  language: OcrLanguage,
  reportProgress: ProgressReporter,
): Promise<OcrWorker> {
  await loadScript("nlp-stack-tesseract", TESSERACT_SCRIPT);
  const tesseract = window.Tesseract;
  if (!tesseract) {
    throw new Error("The OCR runtime loaded without exposing Tesseract.");
  }
  const languages = language.split("+");
  return tesseract.createWorker(languages, undefined, {
    logger: (message) => {
      if (!message.status) {
        return;
      }
      const percent = typeof message.progress === "number" ? `, ${Math.round(message.progress * 100)} %` : "";
      reportProgress(`${message.status === "recognizing text" ? "Recognising the text" : "Loading the text recognition program"}${percent}`);
    },
  });
}

async function loadPdfJs(): Promise<PdfJsApi> {
  await loadScript("nlp-stack-pdfjs", PDF_JS_SCRIPT);
  const pdfjs = window.pdfjsLib;
  if (!pdfjs) {
    throw new Error("The PDF parser loaded without exposing pdfjsLib.");
  }
  pdfjs.GlobalWorkerOptions.workerSrc = PDF_JS_WORKER;
  return pdfjs;
}

function loadScript(id: string, src: string): Promise<void> {
  const cached = scriptLoads.get(id);
  if (cached) {
    return cached;
  }

  const existing = document.getElementById(id) as HTMLScriptElement | null;
  if (existing?.dataset.ready === "true") {
    return Promise.resolve();
  }

  const promise = new Promise<void>((resolve, reject) => {
    const script = existing ?? document.createElement("script");
    const onLoad = () => {
      script.dataset.ready = "true";
      resolve();
    };
    const onError = () => {
      // Forget the failure, so the next attempt downloads again.
      scriptLoads.delete(id);
      script.remove();
      reject(new Error("The program that reads this kind of file could not be downloaded. Check your connection, and that no blocker stops cdn.jsdelivr.net, then try again."));
    };
    script.addEventListener("load", onLoad, { once: true });
    script.addEventListener("error", onError, { once: true });
    if (!existing) {
      script.id = id;
      script.src = src;
      script.async = true;
      document.head.append(script);
    }
  });
  scriptLoads.set(id, promise);
  return promise;
}

function fileExtension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : "";
}
