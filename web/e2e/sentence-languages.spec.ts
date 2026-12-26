import { expect, test } from "playwright/test";

// The en/de/es journey over the seven core operations (#116, #117). Rust/Wasm, workers
// and per-sentence routing are real; only the NER model is the E2E server's fixture.

type Status = "Supported" | "Partial" | "Unsupported" | "Unknown" | "Not in the browser";

const operations = [
  "Language detection",
  "Sentence segmentation",
  "Tokenization",
  "Named entities",
  "Lemma and morphology",
  "Part of speech",
  "Dependency syntax",
] as const;

const sentences: {
  name: string;
  text: string;
  bytes: string;
  statuses: Status[];
  evidence: Partial<Record<(typeof operations)[number], RegExp>>;
}[] = [
  {
    name: "Sentence 1: English (en)",
    text: "Sarah says John is late.",
    bytes: "0–24",
    statuses: ["Supported", "Supported", "Supported", "Supported", "Not in the browser", "Not in the browser", "Not in the browser"],
    evidence: {
      "Language detection": /detected \(en 0\.\d\d/,
      Tokenization: /5 tokens/,
      "Named entities": /distilbert-base-multilingual-cased-ner-hrl@c2a4dbf5 \(browser\) · 2 entities/,
      "Part of speech": /English UD model .* runs only in the native Rust library/,
    },
  },
  {
    name: "Sentence 2: German (de)",
    text: "Er glaubt, dass John nicht kommen wird.",
    bytes: "25–64",
    statuses: ["Supported", "Supported", "Supported", "Supported", "Not in the browser", "Not in the browser", "Not in the browser"],
    evidence: {
      "Language detection": /detected \(de 0\.\d\d/,
      "Named entities": /1 entity/,
      "Lemma and morphology": /German UD model .* runs only in the native Rust library/,
      "Dependency syntax": /not available in the browser/,
    },
  },
  {
    name: "Sentence 3: Spanish (es)",
    text: "María explicó que Ana llegó tarde.",
    bytes: "65–102",
    statuses: ["Supported", "Supported", "Supported", "Supported", "Not in the browser", "Not in the browser", "Not in the browser"],
    evidence: {
      "Language detection": /detected \(es 0\.\d\d/,
      "Named entities": /2 entities/,
      "Part of speech": /Spanish UD model/,
    },
  },
  {
    name: "Sentence 4: Undecided",
    text: "Thanks.",
    bytes: "103–110",
    statuses: ["Unknown", "Supported", "Supported", "Unknown", "Unknown", "Unknown", "Unknown"],
    evidence: {
      "Language detection": /too few words to decide a language/,
      "Named entities": /language undecided, so the model was not run/,
    },
  },
  {
    name: "Sentence 5: French (fr)",
    text: "Nous partirons demain matin pour Lyon.",
    bytes: "111–149",
    statuses: ["Supported", "Supported", "Supported", "Unsupported", "Unsupported", "Unsupported", "Unsupported"],
    evidence: {
      "Named entities": /supports en, de, es, not fr/,
      "Part of speech": /no model for `fr`/,
    },
  },
];

test("analyzes each en/de/es sentence in its own language and reports unsupported operations", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Four languages/ }).click();
  await expect(page.getByLabel("Text to analyze")).toHaveValue(/María explicó que Ana llegó tarde\./);
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(page.getByText("Analysis ready.", { exact: true })).toBeVisible({ timeout: 30_000 });

  await page.getByRole("tab", { name: "Sentences" }).click();
  await expect(page.getByRole("heading", { name: "Sentences", exact: true })).toBeVisible();
  await expect(page.getByRole("article")).toHaveCount(sentences.length);
  for (const sentence of sentences) {
    const card = page.getByRole("article", { name: sentence.name, exact: true });
    await expect(card).toBeVisible();
    await expect(card.getByRole("blockquote")).toHaveText(sentence.text);
    await card.getByText("How this sentence was analyzed").click();
    await expect(card).toContainText(`UTF-8 bytes ${sentence.bytes}`);
    for (const [index, operation] of operations.entries()) {
      const row = card.getByRole("row", { name: new RegExp(`^${operation}`) });
      await expect(row.getByRole("cell").first(), `${sentence.name} · ${operation}`).toHaveText(sentence.statuses[index]!);
      const evidence = sentence.evidence[operation];
      if (evidence) await expect(row).toContainText(evidence);
    }
  }

  // Entities come only from sentences whose language the model supports: French
  // "Lyon" stays unlabelled although the fixture model would tag it.
  await page.getByRole("tab", { name: "Names" }).click();
  await expect(page.getByText(/2 of 5 sentences were not searched: written in French or too short to tell the language/)).toBeVisible();
  for (const name of ["Sarah", "John", "María", "Ana"]) {
    await expect(page.getByRole("button", { name: `${name} `, exact: false }).filter({ hasText: "×" })).toBeVisible();
  }
  await expect(page.getByRole("button", { name: /^Lyon/ })).toHaveCount(0);
});

// Nested reporting (#113) needs a UD dependency parse. The Pages analysis runs no
// dependency model (and no heuristic stand-in), so the section says so instead of
// guessing a structure.
test("reports nested reporting evidence as unsupported without a UD dependency parse", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Text to analyze").fill("Sarah reports that John believes the river is polluted.");
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await page.getByRole("tab", { name: "Sentences" }).click();

  const card = page.getByRole("article", { name: "Sentence 1: English (en)", exact: true });
  await expect(card).toBeVisible({ timeout: 30_000 });
  await card.getByText("How this sentence was analyzed").click();
  const reporting = card.getByLabel("Reported speech and belief");
  await expect(reporting).toContainText("Unsupported");
  await expect(reporting).toContainText(/no dependency tree: not requested/);
  await expect(reporting.getByRole("listitem")).toHaveCount(0);
  await expect(page.getByText(/Sarah\s+—\s+believes/)).toHaveCount(0);
});

// Negation/uncertainty/conditional scope (#115) also needs a UD dependency parse. Both
// contrasting negation sentences and a conditional get an explicit unsupported state
// on Pages instead of a cue-word guess.
test("reports negation, uncertainty and conditional scope as unsupported without a UD dependency parse", async ({ page }) => {
  await page.goto("/");
  await page
    .getByLabel("Text to analyze")
    .fill("Sarah says John does not believe it. Sarah does not say John believes it. If John leaves, Sarah will call.");
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await page.getByRole("tab", { name: "Sentences" }).click();

  for (const index of [1, 2, 3]) {
    const card = page.getByRole("article", { name: `Sentence ${index}: English (en)`, exact: true });
    await expect(card).toBeVisible({ timeout: 30_000 });
    await card.getByText("How this sentence was analyzed").click();
    const scope = card.getByLabel("Negation, uncertainty and conditionals");
    await expect(scope).toContainText("Unsupported");
    await expect(scope).toContainText(/no dependency tree: not requested/);
    await expect(scope.getByRole("listitem")).toHaveCount(0);
  }
  await expect(page.getByText(/negation operator/)).toHaveCount(0);
});
