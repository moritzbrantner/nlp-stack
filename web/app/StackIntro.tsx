export function StackIntro() {
  return (
    <header className="border-b border-line bg-surface">
      <div className="mx-auto max-w-6xl px-5 py-6 sm:px-8 sm:py-8">
        <p className="flex min-h-11 flex-wrap items-center justify-between gap-x-6 text-base font-semibold text-accent">
          NLP Stack
          <a className="inline-flex min-h-11 items-center text-sm underline underline-offset-4" href="https://github.com/moritzbrantner/nlp-stack">
            Source code on GitHub
          </a>
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight text-ink sm:text-4xl">See what is in a text</h1>
        <p className="mt-3 max-w-3xl text-base leading-7 text-ink sm:text-lg">
          Paste a text or open a file. You get a short summary, the key terms, the people, places and organisations it mentions, and its topics.
        </p>
        <p className="mt-2 max-w-3xl text-base leading-7 text-muted">
          Your text stays on this device. English, German and Spanish work fully. Other languages get a summary, key terms and topics, but no names.
        </p>
      </div>
    </header>
  );
}
