"use client";

import { useEffect, useRef, useState } from "react";

import {
  agentColor,
  agentSentiment,
  clock,
  initials,
  SENTIMENT_COLORS,
  type Run,
  type SwarmEvent,
} from "@/lib/swarm";

type Point = { x: number; y: number };
type Body = Point & { vx: number; vy: number; phase: number };

const NODE_RADIUS = 28;
// Min-distance field: an ellipse around each node, wider than tall because labels are.
const MIN_X = 180; // centre to centre, side by side: two label widths
const MIN_Y = 115; // centre to centre, stacked: node plus name and title
const HEADER = 90; // keep nodes clear of the "State at" heading
const LABEL = 80; // node's lower half plus name and title
const SIDE = 90; // half a label's width
const WANDER = 6; // drift speed, px/s
const PUSH = 5; // separation strength, in field radii per s²
const DAMPING = 2.5; // per second
const TRAVEL = 1.4; // seconds for a message to cross its curve
const PERIOD = 2.4; // seconds between repeats while a tick is shown
const PULSE = 0.6; // seconds the arrival ring takes to fade

/** Starting spots: goal agent in the middle, the rest on a ring around it. */
function seed(ids: string[], goal: string, width: number, height: number): Record<string, Body> {
  const cx = width / 2;
  const cy = (HEADER + height - LABEL) / 2;
  const others = ids.filter((id) => id !== goal);
  const bodies: Record<string, Body> = { [goal]: { x: cx, y: cy, vx: 0, vy: 0, phase: 0 } };
  const rx = Math.max(width / 2 - SIDE, 0);
  const ry = Math.max((height - HEADER - LABEL) / 2 - NODE_RADIUS, 0);
  others.forEach((id, i) => {
    const angle = (2 * Math.PI * i) / others.length - Math.PI / 2;
    bodies[id] = {
      x: cx + Math.cos(angle) * rx,
      y: cy + Math.sin(angle) * ry,
      vx: 0,
      vy: 0,
      phase: (i + 1) * 2.399, // golden angle, so neighbours drift out of step
    };
  });
  return bodies;
}

/** One step: each node wanders, pairs inside each other's min-distance field repel, walls push back. */
function step(bodies: Body[], dt: number, time: number, width: number, height: number, drift: number) {
  for (const b of bodies) {
    let ax = Math.cos(time * 0.21 + b.phase) * Math.sin(time * 0.13 + b.phase * 1.7) * WANDER * drift;
    let ay = Math.sin(time * 0.17 + b.phase) * Math.cos(time * 0.11 + b.phase * 0.6) * WANDER * drift;

    // min-distance field, measured in ellipse-normalised space: zero outside, growing
    // linearly as nodes overlap
    for (const o of bodies) {
      if (o === b) continue;
      let dx = (b.x - o.x) / MIN_X;
      let dy = (b.y - o.y) / MIN_Y;
      let d = Math.hypot(dx, dy);
      if (d >= 1) continue;
      if (d < 0.001) [dx, dy, d] = [Math.cos(b.phase), Math.sin(b.phase), 1];
      // back to pixels: the push spans the field's own radius on each axis
      ax += (dx / d) * (1 - d) * PUSH * MIN_X;
      ay += (dy / d) * (1 - d) * PUSH * MIN_Y;
    }

    const wall = (pos: number, lo: number, hi: number) =>
      pos < lo ? (lo - pos) * 4 : pos > hi ? (hi - pos) * 4 : 0;
    ax += wall(b.x, SIDE, width - SIDE);
    ay += wall(b.y, HEADER + NODE_RADIUS, height - LABEL);

    b.vx = (b.vx + ax * dt) * Math.exp(-DAMPING * dt);
    b.vy = (b.vy + ay * dt) * Math.exp(-DAMPING * dt);
    b.x += b.vx * dt;
    b.y += b.vy * dt;
  }
}

/** Positions in pixels and the frame time in seconds, updated every animation frame. */
function useFloatingLayout(run: Run) {
  const container = useRef<HTMLDivElement>(null);
  const [frame, setFrame] = useState<{ points: Record<string, Point>; time: number; reduced: boolean }>({
    points: {},
    time: 0,
    reduced: false,
  });
  const ids = run.agents.map((a) => a.id).join(",");
  const goal = run.goal ?? run.agents[0].id;

  useEffect(() => {
    const el = container.current;
    if (!el) return;
    const size = { width: el.clientWidth, height: el.clientHeight };
    const bodies = seed(ids.split(","), goal, size.width, size.height);
    const observer = new ResizeObserver(() => {
      size.width = el.clientWidth;
      size.height = el.clientHeight;
    });
    observer.observe(el);
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

    let frame = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      step(Object.values(bodies), dt, now / 1000, size.width, size.height, reduced.matches ? 0 : 1);
      setFrame({
        points: Object.fromEntries(Object.entries(bodies).map(([id, b]) => [id, { x: b.x, y: b.y }])),
        time: now / 1000,
        reduced: reduced.matches,
      });
      frame = requestAnimationFrame(loop);
    };
    frame = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [ids, goal]);

  return { container, ...frame };
}

/** Control point for a quadratic bezier, bowed to the left of the from→to direction. */
function control(from: Point, to: Point, bend = 0.22): Point {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  return { x: (from.x + to.x) / 2 + dy * bend, y: (from.y + to.y) / 2 - dx * bend };
}

/** A curve from one node's rim to another's, plus its midpoint and a point-at-t sampler. */
function curve(from: Point, to: Point, bend?: number) {
  const c = control(from, to, bend);
  const rim = (p: Point, toward: Point) => {
    const d = Math.hypot(toward.x - p.x, toward.y - p.y) || 1;
    return { x: p.x + ((toward.x - p.x) / d) * (NODE_RADIUS + 4), y: p.y + ((toward.y - p.y) / d) * (NODE_RADIUS + 4) };
  };
  const a = rim(from, c);
  const b = rim(to, c);
  const at = (t: number): Point => ({
    x: (1 - t) ** 2 * a.x + 2 * (1 - t) * t * c.x + t ** 2 * b.x,
    y: (1 - t) ** 2 * a.y + 2 * (1 - t) * t * c.y + t ** 2 * b.y,
  });
  return { d: `M ${a.x} ${a.y} Q ${c.x} ${c.y} ${b.x} ${b.y}`, mid: at(0.5), at };
}

const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

/** Where each send's message is in its cycle: travelling (0–1), then an arrival ring (0–1). */
function transmission(elapsed: number) {
  const phase = elapsed % PERIOD;
  return {
    travel: phase <= TRAVEL ? ease(phase / TRAVEL) : null,
    arrival: phase > TRAVEL && phase <= TRAVEL + PULSE ? (phase - TRAVEL) / PULSE : null,
  };
}

function pairs(edges: [string, string][]) {
  const seen = new Map<string, [string, string]>();
  for (const [a, b] of edges) {
    const key = [a, b].sort();
    seen.set(key.join("|"), key as [string, string]);
  }
  return [...seen.values()];
}

export default function AgentGraph({
  run,
  tick,
  current,
  selected,
  onSelect,
}: {
  run: Run;
  tick: number;
  current: SwarmEvent[];
  selected: string;
  onSelect: (id: string) => void;
}) {
  const { container, points, time, reduced } = useFloatingLayout(run);
  // Restart the transmission animation whenever a different tick is shown.
  const [shown, setShown] = useState({ tick, start: time });
  if (shown.tick !== tick) setShown({ tick, start: time });
  const { travel, arrival } = transmission(Math.max(time - shown.start, 0));
  const ready = run.agents.every((a) => points[a.id]);
  const sends = current.filter((e) => e.kind === "send" && e.peer);
  const acting = new Set(current.filter((e) => e.kind !== "receive").map((e) => e.agent));
  const involved = new Set(current.map((e) => e.agent));

  return (
    <div ref={container} className="relative min-w-0 flex-1 overflow-hidden bg-[#FAFAFA]">
      <div className="absolute top-3.5 left-6 flex flex-col gap-1.5">
        <p className="text-base font-semibold text-[#1F1F1F]">
          State at {clock(tick)} · tick {tick}
        </p>
        <p className="text-[13px] text-[#717171]">Drag the playhead to replay earlier moments</p>
      </div>

      <div className="absolute bottom-3 left-6 z-20 flex items-center gap-3 text-[11px] text-[#717171]">
        Sentiment of last message
        {Object.entries(SENTIMENT_COLORS).map(([label, c]) => (
          <span key={label} className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full border-[3px]" style={{ borderColor: c }} />
            {label}
          </span>
        ))}
      </div>

      {ready && (
        <>
          <svg className="absolute inset-0 size-full" aria-hidden="true">
            <defs>
              {run.agents.map((agent) => (
                <marker
                  key={agent.id}
                  id={`arrow-${agent.id}`}
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="7"
                  markerHeight="7"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 0 L 10 5 L 0 10 z" fill={agentColor(run.agents, agent.id)} />
                </marker>
              ))}
            </defs>
            {pairs(run.edges).map(([a, b]) => (
              <path
                key={`${a}-${b}`}
                d={curve(points[a], points[b], 0.15).d}
                fill="none"
                stroke="#E4E4E7"
                strokeWidth={1}
              />
            ))}
            {sends.map((e, i) => {
              const d = curve(points[e.agent], points[e.peer!]).d;
              return (
                <g key={i}>
                  <path
                    d={d}
                    fill="none"
                    stroke={agentColor(run.agents, e.agent)}
                    strokeWidth={2}
                    strokeOpacity={0.45}
                    markerEnd={reduced ? `url(#arrow-${e.agent})` : undefined} // packets show direction otherwise
                  />
                  {/* wide invisible stroke, so the message is easy to hover */}
                  <path d={d} fill="none" stroke="transparent" strokeWidth={12} pointerEvents="stroke">
                    <title>{`${e.agent} → ${e.peer}: ${e.content.slice(0, 200)}`}</title>
                  </path>
                </g>
              );
            })}
          </svg>

          {/* Messages in flight. */}
          {!reduced && (
            <svg className="pointer-events-none absolute inset-0 z-10 size-full" aria-hidden="true">
              {sends.map((e, i) => {
                const color = agentColor(run.agents, e.agent);
                const path = curve(points[e.agent], points[e.peer!]);
                if (travel !== null) {
                  const head = path.at(travel);
                  return (
                    <g key={i}>
                      {[0.09, 0.06, 0.03].map((lag, j) => {
                        const p = path.at(Math.max(travel - lag, 0));
                        return <circle key={j} cx={p.x} cy={p.y} r={1.5 + j * 0.75} fill={color} opacity={0.15 + j * 0.1} />;
                      })}
                      <circle
                        cx={head.x}
                        cy={head.y}
                        r={5}
                        fill={e.sentiment ? SENTIMENT_COLORS[e.sentiment.label] : color}
                        stroke="#FFFFFF"
                        strokeWidth={2}
                      />
                    </g>
                  );
                }
                if (arrival !== null) {
                  const to = points[e.peer!];
                  return (
                    <circle
                      key={i}
                      cx={to.x}
                      cy={to.y}
                      r={NODE_RADIUS + 2 + arrival * 18}
                      fill="none"
                      stroke={color}
                      strokeWidth={3 * (1 - arrival) + 0.5}
                      opacity={1 - arrival}
                    />
                  );
                }
                return null;
              })}
            </svg>
          )}

          {run.agents.map((agent) => {
            const color = agentColor(run.agents, agent.id);
            const point = points[agent.id];
            const faded = !involved.has(agent.id);
            const mood = agentSentiment(run.events, agent.id, tick);
            const moodText = mood ? `${mood.label} (${Math.round(mood.score * 100)}%)` : null;
            return (
              <button
                key={agent.id}
                type="button"
                onClick={() => onSelect(agent.id)}
                aria-pressed={selected === agent.id}
                aria-label={`${agent.id}, ${agent.title || agent.role}${moodText ? `, last message ${moodText}` : ""}`}
                className="absolute flex w-[176px] -translate-x-1/2 flex-col items-center rounded-lg focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#1F1F1F]"
                style={{ left: point.x, top: point.y - NODE_RADIUS }}
              >
                <span
                  className="relative grid size-14 place-items-center"
                  title={moodText ? `Last message: ${moodText}` : undefined}
                >
                  {acting.has(agent.id) && (
                    <span
                      className="absolute size-[76px] rounded-full"
                      style={{ backgroundColor: color, opacity: 0.18 }}
                    />
                  )}
                  {/* Sentiment ring: the tone of the last message this agent sent */}
                  {mood && (
                    <span
                      className="absolute -inset-[7px] rounded-full border-4 bg-[#FAFAFA] transition-colors duration-500"
                      style={{ borderColor: SENTIMENT_COLORS[mood.label] }}
                    />
                  )}
                  <span
                    className="absolute inset-0 rounded-full"
                    style={{ backgroundColor: color, opacity: faded ? 0.55 : 1 }}
                  />
                  <span
                    className="relative text-base font-semibold"
                    style={{ color: faded ? "#1F1F1F" : "#FFFFFF" }}
                  >
                    {initials(agent.id)}
                  </span>
                </span>
                <span
                  className={`mt-3.5 max-w-full truncate text-sm font-semibold text-[#1F1F1F] ${selected === agent.id ? "underline underline-offset-4" : ""}`}
                >
                  {agent.id}
                </span>
                {agent.title && (
                  <span title={agent.title} className="max-w-full truncate text-xs text-[#717171]">
                    {agent.title}
                  </span>
                )}
              </button>
            );
          })}
        </>
      )}
    </div>
  );
}
