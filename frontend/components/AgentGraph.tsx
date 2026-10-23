import { agentColor, clock, initials, shade, type Run, type SwarmEvent } from "@/lib/swarm";

type Point = { x: number; y: number };

/** Goal agent top-centre, the rest spread along a lower row (matches the design for three agents). */
function layout(run: Run): Record<string, Point> {
  const goal = run.goal ?? run.agents[0].id;
  const others = run.agents.filter((a) => a.id !== goal);
  const points: Record<string, Point> = { [goal]: { x: 50, y: 22.3 } };
  others.forEach((agent, i) => {
    const x = others.length === 1 ? 50 : 27.1 + (45.9 * i) / (others.length - 1);
    points[agent.id] = { x, y: 62.8 };
  });
  return points;
}

function pairs(edges: [string, string][]) {
  const seen = new Map<string, [string, string]>();
  for (const [a, b] of edges) seen.set([a, b].sort().join("|"), [a, b]);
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
  const points = layout(run);
  const sends = current.filter((e) => e.kind === "send" && e.peer);
  const acting = new Set(current.filter((e) => e.kind !== "receive").map((e) => e.agent));
  const involved = new Set(current.map((e) => e.agent));

  return (
    <div className="relative min-w-0 flex-1 bg-[#FAFAFA]">
      <div className="absolute top-3.5 left-6 flex flex-col gap-1.5">
        <p className="text-base font-semibold text-[#1F1F1F]">
          State at {clock(tick)} · tick {tick}
        </p>
        <p className="text-[13px] text-[#717171]">Drag the playhead to replay earlier moments</p>
      </div>

      <svg className="absolute inset-0 size-full" aria-hidden="true">
        {pairs(run.edges).map(([a, b]) => (
          <line
            key={`${a}-${b}`}
            x1={`${points[a].x}%`}
            y1={`${points[a].y}%`}
            x2={`${points[b].x}%`}
            y2={`${points[b].y}%`}
            stroke="#C9CACD"
            strokeWidth={2}
          />
        ))}
        {sends.map((e, i) => (
          <line
            key={i}
            x1={`${points[e.agent].x}%`}
            y1={`${points[e.agent].y}%`}
            x2={`${points[e.peer!].x}%`}
            y2={`${points[e.peer!].y}%`}
            stroke={agentColor(run.agents, e.agent)}
            strokeWidth={3}
            strokeDasharray="8 6"
          />
        ))}
      </svg>

      {sends.map((e, i) => {
        const color = agentColor(run.agents, e.agent);
        const from = points[e.agent];
        const to = points[e.peer!];
        return (
          <span
            key={i}
            title={e.content}
            className="absolute -translate-x-1/2 -translate-y-1/2 rounded-[10px] border bg-white px-2.5 py-[3px] text-xs font-semibold whitespace-nowrap"
            style={{
              left: `${(from.x + to.x) / 2}%`,
              top: `${(from.y + to.y) / 2}%`,
              borderColor: color,
              color: shade(color, 74),
            }}
          >
            {e.agent} → {e.peer} · t{e.tick}
          </span>
        );
      })}

      {run.agents.map((agent) => {
        const color = agentColor(run.agents, agent.id);
        const point = points[agent.id];
        const faded = !involved.has(agent.id);
        return (
          <button
            key={agent.id}
            type="button"
            onClick={() => onSelect(agent.id)}
            aria-pressed={selected === agent.id}
            aria-label={`${agent.id}, ${agent.title || agent.role}`}
            className="absolute flex -translate-x-1/2 flex-col items-center rounded-lg focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#1F1F1F]"
            style={{ left: `${point.x}%`, top: `calc(${point.y}% - 28px)` }}
          >
            <span className="relative grid size-14 place-items-center">
              {acting.has(agent.id) && (
                <span
                  className="absolute size-[76px] rounded-full"
                  style={{ backgroundColor: color, opacity: 0.18 }}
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
              className={`mt-3.5 text-sm font-semibold text-[#1F1F1F] ${selected === agent.id ? "underline underline-offset-4" : ""}`}
            >
              {agent.id}
            </span>
            {agent.title && <span className="text-xs text-[#717171]">{agent.title}</span>}
          </button>
        );
      })}
    </div>
  );
}
