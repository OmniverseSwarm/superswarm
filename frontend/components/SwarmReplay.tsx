"use client";

import { useEffect, useState } from "react";

import AgentGraph from "@/components/AgentGraph";
import AgentHistory from "@/components/AgentHistory";
import Timeline from "@/components/Timeline";
import WorldSummary from "@/components/WorldSummary";
import { SECONDS_PER_TICK, clock, fetchRun, type Run } from "@/lib/swarm";

const outline =
  "rounded-[18px] border border-[#CFCFCF] px-4 py-2 text-sm font-semibold text-[#1F1F1F] disabled:opacity-40";

/** ": alvarez thinking", ": alvarez, sam thinking", ": 5 agents thinking", or nothing. */
function thinkingLabel(thinking: string[] | string | null) {
  const ids = Array.isArray(thinking) ? thinking : thinking ? [thinking] : []; // older runs sent one id
  if (ids.length === 0) return "";
  return `: ${ids.length <= 2 ? ids.join(", ") : `${ids.length} agents`} thinking`;
}

function Status({ children }: { children: React.ReactNode }) {
  return (
    <main className="grid min-h-screen place-items-center bg-white text-sm text-[#717171]">
      {children}
    </main>
  );
}

function Replay({ run, goal }: { run: Run; goal: string }) {
  // null follows the newest tick, so a running swarm is shown live.
  const [pinned, setPinned] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState(goal);
  const live = run.status === "running";
  const tick = pinned ?? run.ticks;
  const setTick = (next: number) => setPinned(live && next >= run.ticks ? null : next);

  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      const next = tick + 1;
      setTick(next);
      if (next >= run.ticks) setPlaying(false);
    }, SECONDS_PER_TICK * 1000);
    return () => clearTimeout(id);
  }, [playing, tick, run.ticks]);

  function seek(next: number) {
    setPlaying(false);
    setTick(next);
  }

  function togglePlay() {
    if (playing) return setPlaying(false);
    if (tick >= run.ticks) setTick(0);
    setPlaying(true);
  }

  const current = run.events.filter((e) => e.tick === tick);

  return (
    <main className="flex h-screen min-w-[960px] flex-col overflow-hidden bg-white">
      <header className="flex h-16 shrink-0 items-center justify-between px-6">
        <h1 className="text-xl font-semibold text-[#1F1F1F]">Swarm timeline</h1>
        <div className="flex items-center gap-2.5">
          <span className="text-sm font-semibold whitespace-pre text-[#1F1F1F]" aria-live="polite">
            {clock(tick)} / {clock(run.ticks)}  ·  Tick {tick} / {run.ticks}
            {live && `  ·  Live${thinkingLabel(run.thinking)}`}
            {run.status === "failed" && `  ·  Failed: ${run.error}`}
          </span>
          <button type="button" className={outline} disabled={tick <= 0} onClick={() => seek(tick - 1)}>
            Back
          </button>
          <button
            type="button"
            onClick={togglePlay}
            className="rounded-[18px] bg-[#1F1F1F] px-4 py-2 text-sm font-semibold text-white"
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            className={outline}
            disabled={tick >= run.ticks}
            onClick={() => seek(tick + 1)}
          >
            Forward
          </button>
        </div>
      </header>
      <hr className="border-[#E2E2E2]" />

      {/* Graph and timeline share the left column; the sidebar runs the full height on the right. */}
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <AgentGraph run={run} tick={tick} current={current} selected={selected} onSelect={setSelected} />
          <hr className="border-[#E2E2E2]" />
          <Timeline run={run} tick={tick} selected={selected} onSeek={seek} onSelect={setSelected} />
        </div>
        <div className="w-px shrink-0 bg-[#E2E2E2]" />
        <div className="flex w-96 shrink-0 flex-col overflow-y-auto">
          <WorldSummary run={run} tick={tick} live={live} onSeek={seek} />
          <hr className="border-[#E2E2E2]" />
          <AgentHistory key={selected} run={run} tick={tick} agentId={selected} />
        </div>
      </div>
    </main>
  );
}

const POLL_MS = 1500;
const PENDING = { planning: "Designing agents from your files…", running: "Running the swarm…" };

export default function SwarmReplay({ id }: { id: string }) {
  const [state, setState] = useState<{ run?: Run; error?: string }>({});

  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = () =>
      fetchRun(id).then(
        (run) => {
          if (!live) return;
          setState({ run });
          if (run.status === "planning" || run.status === "running") timer = setTimeout(load, POLL_MS);
        },
        (err: Error) => live && setState({ error: err.message }),
      );
    load();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [id]);

  const { run, error } = state;
  if (error) return <Status>{error}</Status>;
  if (!run) return <Status>Loading swarm…</Status>;
  if (run.status === "planning" || (run.status === "running" && run.agents.length === 0))
    return <Status>{PENDING[run.status]}</Status>;
  if (!run.goal || run.agents.length === 0) return <Status>{run.error ?? "The swarm could not be created."}</Status>;
  return <Replay run={run} goal={run.goal} />;
}
