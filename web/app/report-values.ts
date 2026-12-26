// Reading the JSON reports of the Rust/Wasm operations: missing or malformed fields
// become empty values instead of errors, so a panel can always render.

import type { SurfaceResponse } from "../../packages/nlp-app-ui/dist/package-surface/index.js";

export type JsonRecord = Record<string, unknown>;

export function surfaceResult(response: SurfaceResponse): JsonRecord {
  const value = asRecord(response.value);
  const nested = asRecord(value?.result);
  return nested ?? value ?? {};
}

export function asRecord(value: unknown): JsonRecord | null {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : null;
}

export function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

export function asRecordArray(value: unknown): JsonRecord[] {
  return asArray(value).map(asRecord).filter((entry): entry is JsonRecord => entry !== null);
}

export function stringValue(value: unknown, fallback = "—"): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return value.map((entry) => stringValue(entry, "")).filter(Boolean).join(" ");
  return fallback;
}

export function numberValue(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

export function formatNumber(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value)
    : "—";
}

export function formatInteger(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? Math.trunc(value).toLocaleString() : "—";
}

export function formatPercent(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 }).format(value)
    : "—";
}

const languageNames = new Intl.DisplayNames(["en"], { type: "language" });

/** `de` becomes `German`; a code without a name stays a code. */
export function plainLanguageName(code: string): string {
  try {
    return languageNames.of(code) ?? code;
  } catch {
    return code;
  }
}

export function documentId(sourceLabel: string): string {
  return sourceLabel.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 64) || "browser-text";
}
