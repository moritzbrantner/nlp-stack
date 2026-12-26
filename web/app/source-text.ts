// Finding report evidence in the analysed text. The Rust reports count UTF-8 bytes,
// browser strings count UTF-16 units.

import { asRecord, asRecordArray, numberValue, stringValue, type JsonRecord } from "./report-values";

export type TextRange = { start: number; end: number };

export type NameKind = "person" | "place" | "organisation" | "date" | "other";

export type FoundName = {
  key: string;
  text: string;
  kind: NameKind;
  /** Mean model score of the occurrences, 0 to 1. */
  score: number;
  ranges: TextRange[];
};

export type Certainty = "very sure" | "fairly sure" | "unsure";

const nameKinds: Record<string, NameKind> = {
  PER: "person",
  LOC: "place",
  ORG: "organisation",
  DATE: "date",
};

export const nameKindOrder: NameKind[] = ["person", "place", "organisation", "date", "other"];

/** Maps UTF-8 byte offsets of `text` to string indices. */
export function byteToIndex(text: string): (byte: number) => number {
  const indices: number[] = [];
  let index = 0;
  for (const character of text) {
    const bytes = utf8Length(character.codePointAt(0) ?? 0);
    for (let step = 0; step < bytes; step += 1) {
      indices.push(index);
    }
    index += character.length;
  }
  return (byte) => indices[byte] ?? index;
}

function utf8Length(codePoint: number): number {
  if (codePoint < 0x80) {
    return 1;
  }
  if (codePoint < 0x800) {
    return 2;
  }
  return codePoint < 0x10000 ? 3 : 4;
}

function spanRange(value: unknown, toIndex: (byte: number) => number): TextRange {
  const span = asRecord(value);
  return { start: toIndex(numberValue(span?.byte_start)), end: toIndex(numberValue(span?.byte_end)) };
}

/** The report's entities, one entry per name and type, most frequent first. */
export function foundNames(entities: JsonRecord[], text: string): FoundName[] {
  const toIndex = byteToIndex(text);
  const names = new Map<string, FoundName>();
  for (const entity of entities) {
    const label = stringValue(entity.text, "").replace(/\s+/g, " ");
    const kind = nameKinds[stringValue(entity.kind, "")] ?? "other";
    const key = `${kind}:${label}`;
    const name = names.get(key) ?? { key, text: label, kind, score: 0, ranges: [] };
    name.score = (name.score * name.ranges.length + numberValue(entity.score)) / (name.ranges.length + 1);
    name.ranges.push(spanRange(entity.span, toIndex));
    names.set(key, name);
  }
  return Array.from(names.values()).sort((left, right) => right.ranges.length - left.ranges.length);
}

/** Where a key term or phrase occurs, matched on the report's own normalized tokens. */
export function termRanges(term: string, documentReport: JsonRecord, text: string): TextRange[] {
  const words = term.split(" ").filter(Boolean);
  const tokens = asRecordArray(asRecord(documentReport.core)?.tokens);
  if (words.length === 0) {
    return [];
  }
  const toIndex = byteToIndex(text);
  const ranges: TextRange[] = [];
  for (let offset = 0; offset + words.length <= tokens.length; offset += 1) {
    if (words.every((word, step) => tokens[offset + step]?.normalized === word)) {
      ranges.push({
        start: spanRange(tokens[offset]?.span, toIndex).start,
        end: spanRange(tokens[offset + words.length - 1]?.span, toIndex).end,
      });
    }
  }
  return ranges;
}

export function certainty(score: number): Certainty {
  if (score >= 0.9) {
    return "very sure";
  }
  return score >= 0.7 ? "fairly sure" : "unsure";
}
