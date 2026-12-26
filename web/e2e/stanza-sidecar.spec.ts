import { readFileSync } from "node:fs";

import { expect, test, type Locator, type Page } from "playwright/test";

// The opt-in local Stanza sidecar (#190). The browser posts the Rust/Wasm-built
// request to the sidecar URL; this test answers it with the committed recording of
// the real sidecar, so Rust/Wasm, workers and routing stay real and CI stays offline.

const fixtures = new URL("../../crates/text/text-linguistics/tests/fixtures/stanza/", import.meta.url);
const sample = readFileSync(new URL("sample-en-de-es.txt", fixtures), "utf8").trim();
const recorded = readFileSync(new URL("sample-en-de-es.json", fixtures), "utf8");
const sidecar = "http://127.0.0.1:8765/v1/analyze";

async function useStanza(page: Page) {
  await page.getByText("Word classes and sentence structure (needs a program on your computer)").click();
  await page.getByLabel("Use the Stanza program on this computer").check();
}

/** The card of one sentence, with its analysis steps opened. */
async function openedSentence(page: Page, name: string): Promise<Locator> {
  const card = page.getByRole("article", { name, exact: true });
  await expect(card).toBeVisible({ timeout: 30_000 });
  await card.getByText("How this sentence was analyzed").click();
  return card;
}

test("shows real en/de/es syntax from the local Stanza sidecar", async ({ page }) => {
  const posted: unknown[] = [];
  await page.route(sidecar, async (route) => {
    posted.push(route.request().postDataJSON());
    await route.fulfill({ status: 200, contentType: "application/json", body: recorded });
  });
  await page.goto("/");
  await page.getByLabel("Text to analyze").fill(sample);
  await useStanza(page);
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await page.getByRole("tab", { name: "Sentences" }).click();

  const languages = [
    ["Sentence 1: English (en)", "en"],
    ["Sentence 2: German (de)", "de"],
    ["Sentence 3: Spanish (es)", "es"],
  ] as const;
  for (const [name, language] of languages) {
    const card = await openedSentence(page, name);
    for (const operation of ["Lemma and morphology", "Part of speech", "Dependency syntax"]) {
      const row = card.getByRole("row", { name: new RegExp(`^${operation}`) });
      await expect(row.getByRole("cell").first()).toHaveText("Supported");
      await expect(row).toContainText(`stanza-1.15.1:${language}/combined_charlm`);
    }
    await expect(card).toContainText(`stanfordnlp/stanza-${language}@`);
  }
  expect(posted).toHaveLength(1);
  expect((posted[0] as { sentences: { language: string }[] }).sentences.map((item) => item.language)).toEqual(["en", "de", "es"]);

  const german = page.getByRole("article", { name: "Sentence 2: German (de)", exact: true }).getByRole("table", { name: "Syntactic words" });
  const zu = german.getByRole("row", { name: /^zu\s*\(in zum\)/ });
  await expect(zu).toContainText("ADP");
  await expect(zu).toContainText("case → Bahnhof");
  const dem = german.getByRole("row", { name: /^dem\s*\(in zum\)/ });
  await expect(dem).toContainText("Case=Dat");
  const spanish = page.getByRole("article", { name: "Sentence 3: Spanish (es)", exact: true }).getByRole("table", { name: "Syntactic words" });
  await expect(spanish.getByRole("row", { name: /^niño/ })).toContainText("nsubj → volvió");
  // The same parse in plain words, without opening the steps.
  await expect(
    page.getByRole("article", { name: "Sentence 3: Spanish (es)", exact: true })
      .getByRole("list", { name: "Word classes" }).getByRole("listitem").filter({ hasText: /^niño/ }),
  ).toContainText("belongs to “volvió”");
});

test("stops with the reason when the Stanza sidecar is not running", async ({ page }) => {
  await page.route(sidecar, (route) => route.abort("connectionrefused"));
  await page.goto("/");
  await page.getByLabel("Text to analyze").fill(sample);
  await useStanza(page);
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: /Stanza sidecar/ })).toContainText(
    /Stanza sidecar at http:\/\/127\.0\.0\.1:8765 is not reachable/,
    { timeout: 30_000 },
  );
  await expect(page.getByRole("heading", { name: /^Result for/ })).toHaveCount(0);
});

// #113: the nested report → belief → statement tree from a real Stanza parse.
const reportingText = readFileSync(new URL("reporting-en.txt", fixtures), "utf8").trim();
const reportingRecorded = readFileSync(new URL("reporting-en.json", fixtures), "utf8");

test("shows nested reported speech and belief from the Stanza parse", async ({ page }) => {
  await page.route(sidecar, (route) => route.fulfill({ status: 200, contentType: "application/json", body: reportingRecorded }));
  await page.goto("/");
  await page.getByLabel("Text to analyze").fill(reportingText);
  await useStanza(page);
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await page.getByRole("tab", { name: "Sentences" }).click();

  const first = await openedSentence(page, "Sentence 1: English (en)");
  const reporting = first.getByLabel("Reported speech and belief");
  await expect(reporting).toContainText("Supported");
  await expect(reporting).toContainText("stanza-1.15.1:en/combined_charlm");

  // Sarah — reports → (John — believes → "the river is polluted"), nested.
  const report = reporting.getByRole("listitem", { name: "speech construction: Sarah reports", exact: true });
  await expect(report).toContainText("content “John believes the river is polluted”");
  const belief = report.getByRole("listitem", { name: "belief construction: John believes", exact: true });
  await expect(belief).toContainText("content “the river is polluted”");
  // UTF-8 byte span of the innermost content in the pasted text.
  const inner = reportingText.indexOf("the river is polluted");
  await expect(belief.locator(`[data-byte-start="${inner}"][data-byte-end="${inner + "the river is polluted".length}"]`)).toHaveText(
    "the river is polluted",
  );
  // The report is not shown as Sarah's belief, and nothing claims endorsement.
  await expect(reporting.getByRole("listitem", { name: /^belief construction: Sarah/ })).toHaveCount(0);
  await expect(reporting).toContainText("does not say that a source endorses the content");

  // A plain statement gets no reporting construction; a quotation stays speech.
  const plain = await openedSentence(page, "Sentence 2: English (en)");
  await expect(plain.getByLabel("Reported speech and belief")).toContainText("No reporting or belief construction in this sentence.");
  const quoted = (await openedSentence(page, "Sentence 3: English (en)")).getByLabel("Reported speech and belief");
  await expect(quoted.getByRole("listitem", { name: "speech construction: John said", exact: true })).toContainText("quotation");
  await expect(quoted.getByRole("listitem", { name: /^belief construction/ })).toHaveCount(0);
});
