import { expect, test, type Page } from "playwright/test";

const analysisReady = (page: Page) => page.getByText("Analysis ready.", { exact: true });
const openTestDataExport = (page: Page) => page.getByText("For developers: export a set of texts as test data").click();

test("analyzes an example, then shows shared themes for several files", async ({ page }) => {
  // The test server supplies the model fixture; workers and Rust/WASM remain real.
  await page.goto("/");

  await expect(page.getByRole("heading", { level: 1, name: "See what is in a text" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Try an example" })).toBeVisible();
  await expect(page.getByLabel("Text to analyze")).toBeVisible();
  await expect(page.getByLabel("Upload documents")).toHaveAttribute("multiple", "");

  const dialogue = page.getByRole("button", { name: /Meeting dialogue/ });
  await expect(dialogue).toBeVisible();
  await dialogue.click();
  await expect(page.getByLabel("Text to analyze")).toHaveValue(/Maya:/);

  const analyze = page.getByRole("button", { name: "Analyze text" });
  await expect(analyze).toBeEnabled();
  await analyze.click();

  await expect(page.getByRole("heading", { name: "Result for “Meeting dialogue”" })).toBeFocused({ timeout: 20_000 });
  await expect(page.getByRole("heading", { name: "Summary", exact: true })).toBeVisible();
  await expect(analysisReady(page)).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole("tab", { name: "Shared themes" })).toHaveCount(0);

  await page.getByRole("tab", { name: "Names" }).click();
  await expect(page.getByRole("heading", { name: "People, places and organisations" })).toBeVisible();
  const maya = page.getByRole("button", { name: /^Maya/ });
  await maya.click();
  await expect(maya).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText(/^Maya: 1 of \d+$/)).toBeVisible();
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await expect(page.getByText(/^Maya: 2 of \d+$/)).toBeVisible();
  await expect(page.getByRole("region", { name: "Analysed text" }).locator("mark").first()).toHaveText("Maya person");
  await page.getByText("How sure is this?").click();
  await expect(page.getByText(/Xenova\/distilbert-base-multilingual-cased-ner-hrl, version c2a4dbf5/)).toBeVisible();

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download CSV" }).click();
  expect((await download).suggestedFilename()).toBe("meeting-dialogue-names.csv");

  await page.getByRole("tab", { name: "Names" }).press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Key terms" })).toBeFocused();
  await expect(page.getByRole("heading", { name: "Key terms" })).toBeVisible();
  await page.getByText("Count of every word").click();
  await expect(page.getByRole("region", { name: "Word counts" }).getByRole("row").nth(1)).toBeVisible();

  await page.getByRole("tab", { name: "Topics" }).click();
  await expect(page.getByRole("heading", { name: "Topics", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: /^Topic 1, \d+ sentences$/ })).toBeVisible();

  await page.getByLabel("Upload documents").setInputFiles([
    {
      name: "search-a.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "Semantic search improves retrieval. Vector indexes support semantic search. Tomatoes grow in soil.",
      ),
    },
    {
      name: "search-b.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "Semantic search improves retrieval. Vector indexes support semantic search. Roses grow in soil.",
      ),
    },
  ]);

  await expect(page.getByRole("heading", { name: "Result for “search-a.txt”" })).toBeVisible({ timeout: 20_000 });
  await expect(analysisReady(page)).toBeVisible({ timeout: 20_000 });
  await page.getByRole("tab", { name: "Shared themes" }).click();
  await expect(page.getByRole("heading", { name: "Themes your texts share" })).toBeVisible();
  await expect(page.getByText(/Sentences from your 2 texts/)).toBeVisible();
  await expect(page.getByText("Model: fixture/browser-semantic-model")).toBeVisible();
  await expect(page.getByText(/\d+ sentences in 2 texts/).first()).toBeVisible();

  await page.getByRole("button", { name: "search-b.txt" }).click();
  await expect(page.getByRole("heading", { name: "Result for “search-b.txt”" })).toBeVisible({ timeout: 20_000 });
  await expect(page.getByLabel("Text to analyze")).toHaveValue(/Roses/);
});

test("keeps the summary when the names model fails, and says why", async ({ page }) => {
  // Chromium reaches the nested model workers past page routing, so fail the reply instead.
  await page.route("**/nlp-analysis-worker.js", async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    await route.fulfill({
      response,
      body: `${body}\nconst post = self.postMessage.bind(self);\nself.postMessage = (message) => post(message.value?.value?.result?.namedEntityModel ? { id: message.id, error: "Browser NER model could not be loaded" } : message);`,
    });
  });
  await page.goto("/");
  await page.getByLabel("Text to analyze").press("Control+Enter");
  await expect(page.getByText("Analysis finished, but one part failed.")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole("heading", { name: "Summary", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: /^Names \(failed\)/ }).click();
  await expect(page.getByRole("tabpanel").getByRole("alert")).toContainText("could not be downloaded");
  await expect(page.getByRole("button", { name: "Try again" })).toBeVisible();
  await page.getByRole("tab", { name: "Topics" }).click();
  await expect(page.getByRole("heading", { name: "Topics", exact: true })).toBeVisible();
});

test("restores an example and settings from a link, but never a visitor's own text", async ({ page }) => {
  await page.goto("/?example=climate-research-memo&topics=off");
  await expect(page.getByLabel("Text to analyze")).toHaveValue(/city climate office/);
  await expect(page.getByLabel(/^Topics/)).not.toBeChecked();
  await expect(page.getByLabel(/^People, places/)).toBeChecked();
  await expect(page.getByRole("button", { name: "Copy link to example" })).toBeVisible();
  await page.getByLabel("Text to analyze").fill("My private text.");
  await expect(page.getByRole("button", { name: "Copy link to example" })).toHaveCount(0);
});

test("asks for a text instead of analyzing nothing", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Clear text" }).click();
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("There is no text yet");
  await expect(page.getByLabel("Text to analyze")).toBeFocused();
});

test("explains an unreadable file in plain words", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Upload documents").setInputFiles({ name: "notes.docx", mimeType: "application/zip", buffer: Buffer.from("PK") });
  await expect(page.getByRole("main").getByRole("alert")).toContainText("notes.docx is a kind of file this page cannot read");
});

test.describe("on a phone", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("no result section scrolls the page sideways", async ({ page }) => {
    await page.goto("/");
    await page.getByLabel("Text to analyze").fill(`${"Verkehrsinfrastrukturfinanzierung".repeat(6)} hilft Maya in Berlin. Maya bleibt heute in Berlin.`);
    await page.getByRole("button", { name: "Analyze text", exact: true }).click();
    await expect(analysisReady(page)).toBeVisible({ timeout: 20_000 });
    for (const name of ["Summary", "Names", "Key terms", "Topics", "Sentences", "Raw data"]) {
      await page.getByRole("tab", { name }).click();
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow, name).toBe(0);
    }
  });
});

test("cancels a busy worker while the page stays responsive and can analyze again", async ({ page }) => {
  // A synchronous loop cannot handle a cancellation message; termination must stop it.
  await page.route("**/nlp-analysis-worker.js", (route) => route.fulfill({
    contentType: "application/javascript",
    body: `self.addEventListener("message", () => { console.log("analysis-fixture-running"); while (true) {} });`,
  }), { times: 1 });
  await page.goto("/");
  const started = page.waitForEvent("console", { predicate: (message) => message.text() === "analysis-fixture-running" });
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await started;
  // The baseline studio has an independent job; it can finish while this worker is busy.
  await openTestDataExport(page);
  await page.getByLabel("Text", { exact: true }).fill("Cats sleep.");
  await page.getByRole("button", { name: "Add text to corpus", exact: true }).click();
  await page.getByRole("button", { name: "Build semantic baseline", exact: true }).click();
  await expect(page.getByText(/Baseline ready with 1 source/)).toBeVisible({ timeout: 20_000 });
  await page.getByRole("button", { name: "Cancel analysis", exact: true }).click();
  await expect(page.getByRole("button", { name: "Export JSON", exact: true })).toBeEnabled();
  await expect(page.getByText("Analysis cancelled.", { exact: true })).toBeVisible();
  await expect(page.getByRole("main").getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(analysisReady(page)).toBeVisible({ timeout: 20_000 });
});

test("rejects oversized analysis with an actionable message and allows a smaller input", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Text to analyze").fill("Cats sleep. ".repeat(513));
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("512 sentences");
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Choose a shorter passage");
  await page.getByLabel("Text to analyze").fill("Cats sleep.");
  await page.getByRole("button", { name: "Analyze text", exact: true }).click();
  await expect(analysisReady(page)).toBeVisible({ timeout: 20_000 });
});

test("cancels baseline analysis without enabling export and can rebuild", async ({ page }) => {
  await page.route("**/nlp-analysis-worker.js", (route) => route.fulfill({
    contentType: "application/javascript",
    body: `self.addEventListener("message", () => { console.log("baseline-fixture-running"); while (true) {} });`,
  }), { times: 1 });
  await page.goto("/");
  await openTestDataExport(page);
  await page.getByLabel("Text", { exact: true }).fill("Cats sleep.");
  await page.getByRole("button", { name: "Add text to corpus", exact: true }).click();
  const started = page.waitForEvent("console", { predicate: (message) => message.text() === "baseline-fixture-running" });
  await page.getByRole("button", { name: "Build semantic baseline", exact: true }).click();
  await started;
  await page.getByRole("button", { name: "Cancel baseline analysis", exact: true }).click();
  await expect(page.getByText("Baseline analysis cancelled.", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Export JSON", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Build semantic baseline", exact: true }).click();
  await expect(page.getByText(/Baseline ready with 1 source/)).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole("button", { name: "Export JSON", exact: true })).toBeEnabled();
});
