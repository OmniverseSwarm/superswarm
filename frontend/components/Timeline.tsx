"use client";

import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type WheelEvent,
} from "react";

import { ErrorMark, FinishFlag } from "@/components/icons";
import {
  agentColor,
  clock,
  describe,
  initials,
  SENTIMENT_COLORS,
  shade,
  tint,
  type Run,
  type SwarmEvent,
} from "@/lib/swarm";

// Geometry from the design: the track starts 188px in and stops 52px short of the right edge.
const TRACK_LEFT = 188;
const TRACK_RIGHT = 52;
const LANES_TOP = 68;
const LANE_HEIGHT = 34;
const LANE_STEP = 40;
const PAD = 24; // marks may spill this far past the track before they are clipped
const CHIP_STEP = 38; // spacing between events an agent has in the same tick
const MIN_TICK = 56; // narrowest a tick may get, in px

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Smallest "nice" tick step whose labels are at least 64px apart. */
function rulerStep(slot: number) {
  return [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find((s) => s * slot >= 64) ?? 600;
}

function Mood({ event }: { event: SwarmEvent }) {
  if (!event.sentiment) return null;
  return (
    <span
      className="size-1.5 shrink-0 rounded-full ring-1 ring-white"
      style={{ backgroundColor: SENTIMENT_COLORS[event.sentiment.label] }}
    />
  );
}

function Chip({ event, color, peerColor }: { event: SwarmEvent; color: string; peerColor: string }) {
  const base = "flex h-[18px] items-center gap-1 rounded-full px-1.5 text-[10px] leading-none font-semibold";
  switch (event.kind) {
    case "send":
      return (
        <span className={base} style={{ backgroundColor: color, color: "#FFFFFF" }}>
          → {initials(event.peer ?? "")}
          <Mood event={event} />
        </span>
      );
    case "receive":
      return (
        <span
          className={`${base} border bg-white`}
          style={{ borderColor: peerColor, color: shade(peerColor, 74) }}
        >
          ← {event.peer === "user" ? "you" : initials(event.peer ?? "")}
          <Mood event={event} />
        </span>
      );
    case "wait":
      return <span className="size-2 rounded-full border-2 border-[#9A9A9A] bg-white" />;
    case "finish":
      return (
        <span className={`${base} bg-[#1F1F1F] text-white`}>
          <FinishFlag color="#FFFFFF" /> done
        </span>
      );
    case "error":
      return (
        <span className={`${base} border border-[#D92D20] bg-[#FEF3F2] text-[#B42318]`}>
          <ErrorMark /> error
        </span>
      );
  }
}

function LegendItem({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      {children}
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
  const pan = useRef<{ x: number; offset: number } | null>(null);
  const [width, setWidth] = useState(0);
  const [offset, setOffset] = useState(Infinity); // px scrolled; starts at the newest tick
  const [panning, setPanning] = useState(false);
  const [prevTick, setPrevTick] = useState(tick);

  useEffect(() => {
    const el = ref.current!;
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const total = Math.max(run.ticks, 1);
  const trackWidth = Math.max(width - TRACK_LEFT - TRACK_RIGHT, 1);

  // Events per agent per tick, in order: what it received, then what it did.
  const groups = new Map<string, SwarmEvent[]>();
  for (const e of run.events) {
    const key = `${e.agent}|${e.tick}`;
    groups.set(key, [...(groups.get(key) ?? []), e]);
  }
  const busiest = Math.max(1, ...[...groups.values()].map((g) => g.length));
  const slot = Math.max(trackWidth / total, MIN_TICK, busiest * CHIP_STEP + 12);
  const maxOffset = Math.max(total * slot - trackWidth, 0);
  const off = clamp(offset, 0, maxOffset);
  const panTo = (next: number) => setOffset(clamp(next, 0, maxOffset));

  // Keep the playhead in view when it moves (playback, keys, Back/Forward).
  if (tick !== prevTick) {
    setPrevTick(tick);
    const right = tick * slot;
    const left = right - slot;
    if (left < off) panTo(left - PAD);
    else if (right > off + trackWidth) panTo(right - trackWidth + PAD);
  }

  /** x of a tick boundary, relative to the clipped track viewport. */
  const x = (t: number) => PAD + t * slot - off;
  const lanesHeight = run.agents.length * LANE_STEP + 4;
  const height = LANES_TOP + run.agents.length * LANE_STEP + 20;
  const playhead = x(tick);

  function seekTo(clientX: number) {
    const rect = ref.current!.getBoundingClientRect();
    const pos = (clientX - rect.left - TRACK_LEFT + off) / slot;
    // a tick's events sit in the slot before its boundary, so clicking them picks that tick
    onSeek(clamp(Math.ceil(pos - 0.2), 0, total));
  }

  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    if (e.button === 1) {
      e.preventDefault(); // no autoscroll
      e.currentTarget.setPointerCapture(e.pointerId);
      pan.current = { x: e.clientX, offset: off };
      setPanning(true);
      return;
    }
    if (e.button !== 0 || (e.target as HTMLElement).closest("button")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekTo(e.clientX);
  }

  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    if (pan.current) panTo(pan.current.offset - (e.clientX - pan.current.x));
    else if (e.currentTarget.hasPointerCapture(e.pointerId)) seekTo(e.clientX);
  }

  function endPan() {
    pan.current = null;
    setPanning(false);
  }

  function onWheel(e: WheelEvent) {
    const dx = e.shiftKey ? e.deltaY : e.deltaX;
    if (dx) panTo(off + dx);
  }

  function onKeyDown(e: KeyboardEvent) {
    const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
    if (step) onSeek(clamp(tick + step, 0, total));
    else if (e.key === "Home") onSeek(0);
    else if (e.key === "End") onSeek(total);
    else return;
    e.preventDefault();
  }

  // Ruler: only the ticks in view.
  const first = Math.max(0, Math.floor(off / slot));
  const last = Math.min(total, Math.ceil((off + trackWidth) / slot));
  const major = rulerStep(slot);
  const marks = [];
  for (let t = first; t <= last; t++) {
    const isMajor = t % major === 0;
    marks.push(
      <span
        key={t}
        className="absolute w-px"
        style={{
          left: x(t),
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
          className="absolute top-[31px] -translate-x-1/2 text-[11px] whitespace-nowrap text-[#717171]"
          style={{ left: x(t) }}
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
      onPointerMove={onPointerMove}
      onPointerUp={endPan}
      onPointerCancel={endPan}
      onMouseDown={(e) => e.button === 1 && e.preventDefault()}
      onAuxClick={(e) => e.button === 1 && e.preventDefault()} // no middle-click paste
      onWheel={onWheel}
      className={`relative shrink-0 touch-none overflow-hidden bg-white select-none ${panning ? "cursor-grabbing" : ""}`}
      style={{ height }}
    >
      <span className="absolute top-[31px] left-6 text-xs font-semibold text-[#717171]">
        Session overview
      </span>
      {maxOffset > 0 && (
        <span className="absolute top-[47px] left-6 text-[11px] text-[#9A9A9A]">
          Middle-drag to pan
        </span>
      )}

      {run.agents.map((agent, i) => {
        const color = agentColor(run.agents, agent.id);
        return (
          <div
            key={agent.id}
            className="absolute right-6 left-6 rounded-md"
            style={{
              top: LANES_TOP + i * LANE_STEP,
              height: LANE_HEIGHT,
              backgroundColor: selected === agent.id ? tint(color) : "#F7F7F7",
            }}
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
          </div>
        );
      })}

      {/* Everything on the time axis lives in this clipped viewport, shifted by the pan offset. */}
      <div
        className="pointer-events-none absolute inset-y-0 overflow-hidden"
        style={{ left: TRACK_LEFT - PAD, right: TRACK_RIGHT - PAD }}
      >
        {marks}
        <span className="absolute top-[60px] h-px bg-[#D0D0D0]" style={{ left: x(0), width: total * slot }} />

        {run.agents.map((agent, i) => {
          const color = agentColor(run.agents, agent.id);
          const top = LANES_TOP + i * LANE_STEP;
          const chips: React.ReactNode[] = [];
          for (let t = first; t <= Math.min(total, last + 1); t++) {
            const group = groups.get(`${agent.id}|${t}`) ?? [];
            group.forEach((event, j) => {
              const peerColor = event.peer === "user" ? "#1F1F1F" : agentColor(run.agents, event.peer ?? "");
              chips.push(
                <span
                  key={`${t}-${j}`}
                  title={`t${event.tick} · ${describe(event)}${event.sentiment ? ` · ${event.sentiment.label}` : ""}`}
                  className="pointer-events-auto absolute flex h-[34px] -translate-x-1/2 items-center"
                  style={{ top, left: x(t) - slot / 2 + (j - (group.length - 1) / 2) * CHIP_STEP }}
                >
                  <Chip event={event} color={color} peerColor={peerColor} />
                </span>,
              );
            });
          }
          return chips;
        })}

        {/* Current tick's window, and a veil over everything after the playhead. */}
        <span
          className="absolute border-x border-[#2F8F2F] bg-[#2F8F2F]/10"
          style={{ top: 62, height: lanesHeight, left: playhead - slot, width: slot }}
        />
        <span className="absolute right-0 bg-white/60" style={{ top: 62, height: lanesHeight, left: playhead + 1 }} />
        <span
          className="absolute -ml-px w-0.5 bg-[#2F8F2F]"
          style={{ left: playhead, top: 26, height: 36 + lanesHeight }}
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
          className="pointer-events-auto absolute top-1.5 flex h-[22px] w-12 -translate-x-1/2 cursor-grab items-center justify-center rounded-[11px] bg-[#2F8F2F] text-xs font-semibold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1F1F1F]"
          style={{ left: playhead }}
        >
          {clock(tick)}
        </span>
      </div>

      <div
        className="absolute right-6 flex items-center gap-4 text-[11px] text-[#717171]"
        style={{ top: LANES_TOP + run.agents.length * LANE_STEP }}
      >
        <LegendItem label="sent">
          <span className="rounded-full bg-[#1F1F1F] px-1.5 text-[10px] font-semibold text-white">→ ID</span>
        </LegendItem>
        <LegendItem label="received">
          <span className="rounded-full border border-[#1F1F1F] px-1.5 text-[10px] font-semibold text-[#1F1F1F]">
            ← ID
          </span>
        </LegendItem>
        <LegendItem label="wait">
          <span className="size-2 rounded-full border-2 border-[#9A9A9A]" />
        </LegendItem>
        <LegendItem label="error">
          <ErrorMark />
        </LegendItem>
        <LegendItem label="finish">
          <FinishFlag />
        </LegendItem>
      </div>
    </section>
  );
}
