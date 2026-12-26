import { describe, expect, it } from "vitest";

import { defaultTextAnalysisExample, textAnalysisExamples } from "./text-analysis-examples";

describe("text analysis examples", () => {
  it("keeps a varied, selectable single-document example catalog", () => {
    expect(textAnalysisExamples.length).toBeGreaterThanOrEqual(5);
    expect(new Set(textAnalysisExamples.map((example) => example.id)).size).toBe(textAnalysisExamples.length);
    expect(new Set(textAnalysisExamples.map((example) => example.showsBest)).size).toBe(4);
    expect(textAnalysisExamples.every((example) => example.text.trim().length > 100)).toBe(true);
  });

  it("keeps substantial examples for topics and names", () => {
    const longExamples = textAnalysisExamples.filter((example) => ["Topics", "Names"].includes(example.showsBest));
    expect(longExamples.length).toBeGreaterThanOrEqual(3);
    expect(longExamples.every((example) => example.text.trim().length > 1_500)).toBe(true);
  });

  it("starts with the first catalog entry", () => {
    expect(defaultTextAnalysisExample).toBe(textAnalysisExamples[0]);
  });
});
