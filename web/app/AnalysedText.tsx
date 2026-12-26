"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";

import { quietButton } from "./ExportBar";
import type { NameKind, TextRange } from "./source-text";

export type TextMark = TextRange & { group: string; kind?: NameKind };

export const nameKindLabels: Record<NameKind, { one: string; many: string }> = {
  person: { one: "person", many: "People" },
  place: { one: "place", many: "Places" },
  organisation: { one: "organisation", many: "Organisations" },
  date: { one: "date", many: "Dates" },
  other: { one: "other", many: "Other names" },
};

export const nameKindStyles: Record<NameKind, string> = {
  person: "bg-blue-100 text-blue-950",
  place: "bg-emerald-100 text-emerald-950",
  organisation: "bg-amber-100 text-amber-950",
  date: "bg-violet-100 text-violet-950",
  other: "bg-zinc-200 text-zinc-950",
};

/**
 * The analysed text with marked passages. Marks with a `kind` always show and carry the
 * kind as a word; the `selected` group is outlined and can be stepped through. The box
 * stays in view while the list next to it scrolls.
 */
export function AnalysedText({ text, marks, selected }: {
  text: string;
  marks: TextMark[];
  selected: { group: string; label: string } | null;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState({ group: selected?.group ?? null, index: 0 });
  const matches = marks.filter((mark) => mark.group === selected?.group);
  const index = step.group === selected?.group ? step.index : 0;
  const current = matches[index] ?? null;
  const currentStart = current?.start ?? null;

  useEffect(() => {
    const container = box.current;
    const target = currentStart === null ? null : container?.querySelector(`[data-start="${currentStart}"]`);
    if (container && target) {
      const offset = target.getBoundingClientRect().top - container.getBoundingClientRect().top;
      container.scrollTop += offset - container.clientHeight / 3;
    }
  }, [currentStart, selected?.group]);

  const pieces: ReactNode[] = [];
  let position = 0;
  for (const mark of [...marks].sort((left, right) => left.start - right.start)) {
    if (mark.start < position) {
      continue;
    }
    pieces.push(text.slice(position, mark.start));
    const isSelected = mark.group === selected?.group;
    const style = mark.kind ? nameKindStyles[mark.kind] : "bg-amber-100 text-amber-950";
    const outline = mark === current ? "outline outline-[3px] outline-accent" : "outline outline-1 outline-accent";
    pieces.push(
      <mark
        key={mark.start}
        data-start={mark.start}
        className={`rounded px-0.5 ${style} ${isSelected ? outline : ""}`}
      >
        {text.slice(mark.start, mark.end)}
        {mark.kind ? <span className="text-[0.7rem] font-semibold">{` ${nameKindLabels[mark.kind].one}`}</span> : null}
      </mark>,
    );
    position = mark.end;
  }
  pieces.push(text.slice(position));

  return (
    <div className="sticky top-0 z-10 bg-canvas pb-2 pt-2 lg:self-start">
      <div className="flex min-h-11 flex-wrap items-center justify-between gap-2 text-sm">
        <p className="min-w-0 [overflow-wrap:anywhere] text-muted" role="status">
          {selected && matches.length > 0 ? (
            <><span className="font-semibold text-ink">{selected.label}</span>: {index + 1} of {matches.length}</>
          ) : null}
          {selected && matches.length === 0 ? `${selected.label} could not be located in the text.` : null}
          {selected ? null : "Select an entry to see where it occurs."}
        </p>
        {matches.length > 1 ? (
          <span className="flex gap-2">
            <button
              className={quietButton}
              type="button"
              onClick={() => setStep({ group: selected?.group ?? null, index: (index + matches.length - 1) % matches.length })}
            >
              Previous
            </button>
            <button
              className={quietButton}
              type="button"
              onClick={() => setStep({ group: selected?.group ?? null, index: (index + 1) % matches.length })}
            >
              Next
            </button>
          </span>
        ) : null}
      </div>
      <div
        ref={box}
        className="mt-1 max-h-[34vh] overflow-y-auto whitespace-pre-wrap [overflow-wrap:anywhere] rounded-lg border border-line bg-surface p-4 text-base leading-8 text-ink lg:max-h-[70vh]"
        role="region"
        aria-label="Analysed text"
        tabIndex={0}
      >
        {pieces}
      </div>
    </div>
  );
}
