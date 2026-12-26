import { describe, expect, it } from "vitest";

import { csv, exportFileName } from "./result-exports";
import { byteToIndex, certainty, foundNames, termRanges } from "./source-text";

const encoder = new TextEncoder();

/** The UTF-8 span of the `occurrence`-th `part` in `text`, as the Rust reports give it. */
function span(text: string, part: string, occurrence = 0) {
  let start = -1;
  for (let step = 0; step <= occurrence; step += 1) {
    start = text.indexOf(part, start + 1);
  }
  const byte_start = encoder.encode(text.slice(0, start)).length;
  return { byte_start, byte_end: byte_start + encoder.encode(part).length };
}

describe("source text evidence", () => {
  it("maps byte offsets behind two-, three- and four-byte characters", () => {
    const text = "é€😀x";
    const toIndex = byteToIndex(text);
    expect([0, 2, 5, 9, 10].map(toIndex)).toEqual([0, 1, 2, 4, 5]);
  });

  it("groups names by text and type and finds each occurrence", () => {
    const text = "Zoë traf Ana. Ana lachte.";
    const names = foundNames([
      { text: "Zoë", kind: "PER", score: 0.6, span: span(text, "Zoë") },
      { text: "Ana", kind: "PER", score: 1, span: span(text, "Ana") },
      { text: "Ana", kind: "PER", score: 0.8, span: span(text, "Ana", 1) },
    ], text);
    expect(names.map((name) => [name.text, name.kind, name.ranges.length])).toEqual([["Ana", "person", 2], ["Zoë", "person", 1]]);
    expect(names[0]!.ranges.map((range) => text.slice(range.start, range.end))).toEqual(["Ana", "Ana"]);
    expect(names.map((name) => certainty(name.score))).toEqual(["very sure", "unsure"]);
  });

  it("finds a phrase across the punctuation between its words", () => {
    const text = "Große text-analysis, dann Text.";
    const tokens = ["Große", "text", "analysis", "dann", "Text"].map((word) => ({
      normalized: word.toLowerCase(),
      span: span(text, word),
    }));
    const report = { core: { tokens } };
    expect(termRanges("text analysis", report, text).map((range) => text.slice(range.start, range.end))).toEqual(["text-analysis"]);
    expect(termRanges("text", report, text)).toHaveLength(2);
    expect(termRanges("missing", report, text)).toEqual([]);
  });
});

describe("result exports", () => {
  it("quotes CSV cells that need it", () => {
    expect(csv([["a", 1], ['say "hi", now', "x\ny"]])).toBe('a,1\r\n"say ""hi"", now","x\ny"\r\n');
  });

  it("names a file after its source and content", () => {
    expect(exportFileName("Field notes.pdf", "names", "csv")).toBe("field-notes-pdf-names.csv");
  });
});
