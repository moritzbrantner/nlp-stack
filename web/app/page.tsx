import { CorpusBaselineStudio } from "./CorpusBaselineStudio";
import { StackIntro } from "./StackIntro";
import { TextAnalysisStudio } from "./TextAnalysisStudio";

export default function Home() {
  return (
    <>
      <StackIntro />
      <main className="mx-auto max-w-6xl px-5 py-6 sm:px-8 sm:py-8">
        <TextAnalysisStudio />

        <details className="mt-14 rounded-lg border border-line px-4 sm:px-6">
          <summary className="flex min-h-14 cursor-pointer items-center text-base font-semibold text-ink">
            For developers: export a set of texts as test data
          </summary>
          <div className="pb-6">
            <h2 id="corpus-baseline-heading" className="sr-only">Test data export</h2>
            <p className="mb-6 max-w-3xl text-base leading-7 text-muted">
              Collect texts and files into one JSON file that holds each text, where it came from, the analysis settings and the shared themes found.
              The same texts give the same file, so you can compare two versions of the analysis.
            </p>
            <CorpusBaselineStudio />
          </div>
        </details>
      </main>
      <footer className="mx-auto max-w-6xl px-5 pb-10 text-sm leading-6 text-muted sm:px-8">
        <p className="max-w-3xl border-t border-line pt-5">
          The analysis is written in Rust and runs in this page as WebAssembly. Language models come from huggingface.co, and the programs that read PDFs
          and photos from cdn.jsdelivr.net. These sites see that you download a file, not your text.
        </p>
      </footer>
    </>
  );
}
