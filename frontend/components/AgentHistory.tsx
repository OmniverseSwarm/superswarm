"use client";

import { useState } from "react";

import { agentColor, describe, shade, tint, type Run } from "@/lib/swarm";

const PREVIEW = 4;

export default function AgentHistory({
  run,
  tick,
  agentId,
}: {
  run: Run;
  tick: number;
  agentId: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const agent = run.agents.find((a) => a.id === agentId)!;
  const color = agentColor(run.agents, agentId);
  const history = run.events.filter((e) => e.agent === agentId && e.tick <= tick);
  const shown = expanded ? history : history.slice(-PREVIEW);

  return (
    <aside
      aria-label={`${agent.id} history`}
      className="flex w-80 shrink-0 flex-col gap-4 overflow-y-auto bg-white p-6"
    >
      <div className="flex items-center gap-2.5">
        <span className="size-3 rounded-full" style={{ backgroundColor: color }} />
        <h2 className="text-lg font-semibold text-[#1F1F1F]">{agent.id}</h2>
        {agent.title && <span className="text-[13px] text-[#717171]">{agent.title}</span>}
      </div>
      <p className="text-[13px] text-[#717171]">History up to tick {tick}</p>

      {history.length === 0 ? (
        <p className="text-sm text-[#1F1F1F]">No events yet.</p>
      ) : (
        <ol className="flex flex-col gap-4">
          {shown.map((event, i) => (
            <li key={`${event.tick}-${i}`} className="flex items-start gap-3">
              <span
                className="shrink-0 rounded-md px-2 py-0.5 text-xs font-semibold"
                style={{ backgroundColor: tint(color), color: shade(color) }}
              >
                t{event.tick}
              </span>
              <span title={event.content} className="min-w-0 text-sm break-words text-[#1F1F1F]">
                {describe(event)}
              </span>
            </li>
          ))}
        </ol>
      )}

      {history.length > PREVIEW && (
        <button
          type="button"
          onClick={() => setExpanded(!expanded)}
          className="self-start text-[13px] font-semibold text-[#0077FF]"
        >
          {expanded ? "Show latest events" : `View all ${history.length} events`}
        </button>
      )}
      <p className="text-xs text-[#8A8A8A]">Later events stay hidden until you scrub forward.</p>
    </aside>
  );
}
