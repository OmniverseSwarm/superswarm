"use client";

import { useRef, type KeyboardEvent, type PointerEvent } from "react";

import { ErrorMark, FinishFlag } from "@/components/icons";
import { agentColor, clock, tint, type Run, type SwarmEvent } from "@/lib/swarm";

// Geometry from the design: the track starts 188px in and stops 52px short of the right edge.
const TRACK_LEFT = 188;
const TRACK_RIGHT = 52;
const LANES_TOP = 68;
const LANE_HEIGHT = 34;
const LANE_STEP = 40;
const at = (frac: number) => `calc(${TRACK_LEFT}px + (100% - ${TRACK_LEFT + TRACK_RIGHT}px) * ${frac})`;

function rulerSteps(total: number) {
  const major = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find((s) => total / s <= 8) ?? 600;
  const minor = major % 6 === 0 ? major / 6 : major % 5 === 0 && major > 5 ? major / 5 : major > 1 ? 1 : 0;
  return { major, minor };
}

function Mark({ event, x, color }: { event: SwarmEvent; x: string; color: string }) {
  const base = { left: x, position: "absolute" as const };
  switch (event.kind) {
    case "send":
      return <span className="-ml-px h-[13px] w-0.5" style={{ ...base, top: 3, backgroundColor: color }} />;
    case "receive":
      return (
        <span
          className="-ml-px h-[13px] w-0.5"
          style={{ ...base, top: 18, backgroundColor: event.peer === "user" ? "#1F1F1F" : color }}
        />
      );
    case "wait":
      return <span className="-ml-0.5 size-1 rounded-full bg-[#9A9A9A]" style={{ ...base, top: 7 }} />;
    case "finish":
      return (
        <span className="-ml-px flex items-start" style={{ ...base, top: 1 }}>
          <span className="h-[18px] w-0.5 bg-[#1F1F1F]" />
          <FinishFlag />
        </span>
      );
    case "error":
      return (
        <span className="-ml-[5px] leading-none" style={{ ...base, top: 2 }}>
          <ErrorMark />
        </span>
      );
  }
}

function LegendItem({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <span className="flex items-center gap-2">
      <span className="flex h-3.5 w-2.5 items-center justify-center">{children}</span>
      {label}
    </span>
  );
}

export default function Timeline({
  run,
  tick,
  selected,
  onSeek,
  onSelect,
}: {
  run: Run;
  tick: number;
  selected: string;
  onSeek: (tick: number) => void;
  onSelect: (id: string) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const total = Math.max(run.ticks, 1);
  const { major, minor } = rulerSteps(total);
  const lanesHeight = run.agents.length * LANE_STEP + 4;
  const height = LANES_TOP + run.agents.length * LANE_STEP + 20;
  const playhead = at(tick / total);

  function seekTo(clientX: number) {
    const rect = ref.current!.getBoundingClientRect();
    const frac = (clientX - rect.left - TRACK_LEFT) / (rect.width - TRACK_LEFT - TRACK_RIGHT);
    onSeek(Math.round(Math.min(1, Math.max(0, frac)) * total));
  }

  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    if ((e.target as HTMLElement).closest("button")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekTo(e.clientX);
  }

  function onKeyDown(e: KeyboardEvent) {
    const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
    if (step) onSeek(Math.min(total, Math.max(0, tick + step)));
    else if (e.key === "Home") onSeek(0);
    else if (e.key === "End") onSeek(total);
    else return;
    e.preventDefault();
  }

  const marks = [];
  for (let t = 0; t <= total; t += minor || major) {
    const isMajor = t % major === 0;
    marks.push(
      <span
        key={t}
        className="absolute w-px"
        style={{
          left: at(t / total),
          top: isMajor ? 46 : 52,
          height: isMajor ? 14 : 8,
          backgroundColor: isMajor ? "#8A8A8A" : "#CFCFCF",
        }}
      />,
    );
    if (isMajor)
      marks.push(
        <span
          key={`label-${t}`}
          className="absolute top-[31px] -translate-x-1/2 text-[11px] text-[#717171]"
          style={{ left: at(t / total) }}
        >
          {clock(t)}
        </span>,
      );
  }

  return (
    <section
      ref={ref}
      aria-label="Session timeline"
      onPointerDown={onPointerDown}
      onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && seekTo(e.clientX)}
      className="relative shrink-0 touch-none overflow-hidden bg-white select-none"
      style={{ height }}
    >
      <span className="absolute top-[31px] left-6 text-xs font-semibold text-[#717171]">
        Session overview
      </span>
      {marks}
      <span
        className="absolute top-[60px] h-px bg-[#D0D0D0]"
        style={{ left: TRACK_LEFT, right: TRACK_RIGHT }}
      />

      {run.agents.map((agent, i) => {
        const color = agentColor(run.agents, agent.id);
        const top = LANES_TOP + i * LANE_STEP;
        return (
          <div
            key={agent.id}
            className="absolute right-6 left-6 rounded-md"
            style={{ top, height: LANE_HEIGHT, backgroundColor: selected === agent.id ? tint(color) : "#F7F7F7" }}
          >
            <span
              className="absolute top-[17px] h-px bg-[#DDDDDD]"
              style={{ left: TRACK_LEFT - 24, right: TRACK_RIGHT - 24 }}
            />
            <button
              type="button"
              onClick={() => onSelect(agent.id)}
              className="absolute top-2 left-[11px] flex items-center gap-[13px] rounded text-[13px] font-semibold text-[#1F1F1F]"
            >
              <span className="size-2.5 rounded-full" style={{ backgroundColor: color }} />
              {agent.id}
            </button>
            {/* Marks are positioned against the lane, which is inset 24px on both sides. */}
            <div className="absolute inset-y-0 -right-6 -left-6">
              {run.events
                .filter((e) => e.agent === agent.id)
                .map((event, j) => (
                  <Mark key={j} event={event} x={at(event.tick / total)} color={color} />
                ))}
            </div>
          </div>
        );
      })}

      {/* Zoom window and veil are clipped to the lanes; the veil hides events after the playhead. */}
      <div className="pointer-events-none absolute inset-x-6 overflow-hidden" style={{ top: 62, height: lanesHeight }}>
        <div className="absolute inset-y-0 -right-6 -left-6">
          <span
            className="absolute inset-y-0 -translate-x-1/2 border border-[#2F8F2F] bg-[#2F8F2F]/14"
            style={{ left: `calc(${playhead} + 1px)`, width: 104 }}
          />
          <span
            className="absolute inset-y-0 right-6 bg-white/60"
            style={{ left: `calc(${playhead} + 1px)` }}
          />
        </div>
      </div>
      <span
        className="pointer-events-none absolute -ml-px w-0.5 bg-[#2F8F2F]"
        style={{ left: `calc(${playhead} + 1px)`, top: 26, height: 36 + lanesHeight }}
      />
      <span
        role="slider"
        tabIndex={0}
        aria-label="Playhead"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={tick}
        aria-valuetext={`${clock(tick)}, tick ${tick}`}
        onKeyDown={onKeyDown}
        className="absolute top-1.5 flex h-[22px] w-12 -translate-x-1/2 cursor-grab items-center justify-center rounded-[11px] bg-[#2F8F2F] text-xs font-semibold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1F1F1F]"
        style={{ left: `calc(${playhead} + 1px)` }}
      >
        {clock(tick)}
      </span>

      <div
        className="absolute right-6 flex items-center gap-5 text-[11px] text-[#717171]"
        style={{ top: LANES_TOP + run.agents.length * LANE_STEP }}
      >
        <LegendItem label="send">
          <span className="h-[7px] w-0.5 self-start bg-[#1F1F1F]" />
        </LegendItem>
        <LegendItem label="receive">
          <span className="h-[7px] w-0.5 self-end bg-[#1F1F1F]" />
        </LegendItem>
        <LegendItem label="wait">
          <span className="size-1 rounded-full bg-[#9A9A9A]" />
        </LegendItem>
        <LegendItem label="error">
          <ErrorMark />
        </LegendItem>
        <LegendItem label="finish">
          <span className="h-2.5 w-0.5 bg-[#1F1F1F]" />
        </LegendItem>
      </div>
    </section>
  );
}
