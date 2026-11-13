"use client";

import { useState } from "react";

import type { Run } from "@/lib/swarm";

const PREVIEW = 3;

/** Plain-language narration of the run up to the playhead: the overall situation, then tick by tick. */
export default function WorldSummary({
  run,
  tick,
  live,
  onSeek,
}: {
  run: Run;
  tick: number;
  live: boolean;
  onSeek: (tick: number) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const summaries = (run.summaries ?? []).filter((s) => s.tick <= tick);
  const latest = summaries.at(-1);
  const now = summaries.find((s) => s.tick === tick);
  const pending = tick > 0 && !now && (live || tick === run.ticks); // narrator still writing this tick
  const earlier = summaries.filter((s) => s.tick !== tick).reverse();
  const shown = expanded ? earlier : earlier.slice(0, PREVIEW);

  return (
    <section aria-label="World summary" className="flex flex-col gap-3 bg-white p-6">
      <div className="flex items-baseline justify-between">
        <h2 className="text-lg font-semibold text-[#1F1F1F]">World</h2>
        <span className="text-[13px] text-[#717171]">at tick {tick}</span>
      </div>

      <p className="text-sm leading-relaxed text-[#1F1F1F]">
        {latest?.situation ?? (run.description || run.prompt)}
      </p>

      {tick > 0 && (
        <div className="rounded-lg bg-[#F4F8F4] px-3 py-2.5">
          <p className="text-xs font-semibold text-[#2F8F2F]">This tick</p>
          <p className="mt-1 text-sm text-[#1F1F1F]" aria-live="polite">
            {now?.happened ?? (pending ? "Summarizing…" : "No summary for this tick.")}
          </p>
        </div>
      )}

      {earlier.length > 0 && (
        <>
          <p className="text-xs font-semibold text-[#717171]">Earlier</p>
          <ol className="flex flex-col gap-2.5">
            {shown.map((s) => (
              <li key={s.tick} className="flex items-start gap-3">
                <button
                  type="button"
                  onClick={() => onSeek(s.tick)}
                  title={`Jump to tick ${s.tick}`}
                  className="shrink-0 rounded-md bg-[#F2F2F2] px-2 py-0.5 text-xs font-semibold text-[#4A4A4A] hover:bg-[#E6E6E6]"
                >
                  t{s.tick}
                </button>
                <span className="min-w-0 text-[13px] break-words text-[#4A4A4A]">{s.happened}</span>
              </li>
            ))}
          </ol>
          {earlier.length > PREVIEW && (
            <button
              type="button"
              onClick={() => setExpanded(!expanded)}
              className="self-start text-[13px] font-semibold text-[#0077FF]"
            >
              {expanded ? "Show fewer" : `Show all ${earlier.length} ticks`}
            </button>
          )}
        </>
      )}
    </section>
  );
}
