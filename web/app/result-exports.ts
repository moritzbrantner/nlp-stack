import { documentId } from "./report-values";

export type ExportFile = {
  extension: "txt" | "csv" | "json";
  content: () => string;
};

const mediaTypes: Record<ExportFile["extension"], string> = {
  txt: "text/plain;charset=utf-8",
  csv: "text/csv;charset=utf-8",
  json: "application/json",
};

export function csv(rows: (string | number)[][]): string {
  return rows
    .map((row) => row.map((cell) => {
      const value = String(cell);
      return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
    }).join(","))
    .join("\r\n")
    .concat("\r\n");
}

/** `field-notes.pdf` and "names" become `field-notes-pdf-names.csv`. */
export function exportFileName(sourceLabel: string, part: string, extension: string): string {
  return `${documentId(sourceLabel)}-${part}.${extension}`;
}

export function downloadExport(file: ExportFile, fileName: string): void {
  // The byte order mark makes spreadsheet programs read a CSV as UTF-8.
  const content = file.extension === "csv" ? `﻿${file.content()}` : file.content();
  const url = URL.createObjectURL(new Blob([content], { type: mediaTypes[file.extension] }));
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
