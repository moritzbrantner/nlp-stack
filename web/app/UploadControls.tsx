"use client";

import { useRef } from "react";

import { browserTextFileAccept, type OcrLanguage } from "./browser-text-ingest";
import { quietButton } from "./ExportBar";

export function UploadControls({ disabled, ocrLanguage, onOcrLanguage, onFiles }: {
  disabled: boolean;
  ocrLanguage: OcrLanguage;
  onOcrLanguage: (language: OcrLanguage) => void;
  onFiles: (files: File[]) => void;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  return (
    <section className="min-w-0" aria-labelledby="upload-heading">
      <h2 id="upload-heading" className="text-base font-semibold text-ink">Open a file instead</h2>
      <p id="upload-limits" className="mt-1 text-sm leading-6 text-muted">
        Text, Markdown, CSV, JSON, HTML, XML or subtitles, a PDF of up to 100 pages, or a photo or scan. Up to 64 MB per file.
        Open several files together to see which themes they share. Files are read on your device and never uploaded.
      </p>
      <div className="mt-3 flex flex-wrap items-end gap-3">
        <button className={quietButton} type="button" disabled={disabled} aria-describedby="upload-limits" onClick={() => fileInput.current?.click()}>
          Choose files
        </button>
        <label className="grid gap-1 text-sm text-ink" htmlFor="ocr-language">
          Language of photos and scans
          <select
            id="ocr-language"
            className="min-h-11 rounded-md border border-zinc-500 bg-surface px-3 text-base text-ink"
            value={ocrLanguage}
            disabled={disabled}
            onChange={(event) => onOcrLanguage(event.target.value as OcrLanguage)}
          >
            <option value="eng+deu">English and German</option>
            <option value="eng">English</option>
            <option value="deu">German</option>
            <option value="spa">Spanish</option>
          </select>
        </label>
      </div>
      <p className="mt-2 text-sm leading-6 text-muted">Text in photos works best sharp, straight and printed. Handwriting is rarely recognised.</p>
      <input
        ref={fileInput}
        className="sr-only"
        aria-label="Upload documents"
        type="file"
        accept={browserTextFileAccept}
        multiple
        disabled={disabled}
        tabIndex={-1}
        onChange={(event) => {
          onFiles(Array.from(event.target.files ?? []));
          event.target.value = "";
        }}
      />
    </section>
  );
}
