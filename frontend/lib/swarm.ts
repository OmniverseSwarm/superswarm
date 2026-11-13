export type EventKind = "receive" | "send" | "wait" | "finish" | "error";

export type Sentiment = { label: "positive" | "neutral" | "negative"; score: number };

export type SwarmEvent = {
  tick: number;
  agent: string;
  kind: EventKind;
  peer: string | null;
  content: string;
  /** Scored by bertweet-base-sentiment-analysis on the backend; null when unscored. */
  sentiment?: Sentiment | null;
};

/** Designed by the model from the uploaded files: name, label, role and priors, starting context. */
export type AgentInfo = { id: string; title: string; role: string; context: string };

export type TickSummary = { tick: number; happened: string; situation: string };

export type Run = {
  id: string;
  name: string;
  description: string;
  goal: string | null;
  prompt: string;
  status: "planning" | "running" | "finished" | "failed";
  result: string | null;
  error: string | null;
  /** Agents waiting on the model right now; several at once, since a tick's decisions run in parallel. */
  thinking: string[];
  /** The backend's plain-language narration, one entry per finished tick. */
  summaries?: TickSummary[];
  ticks: number;
  agents: AgentInfo[];
  edges: [string, string][];
  events: SwarmEvent[];
  files: { name: string; size: number }[];
};

export const MAX_FILE_BYTES = 25 * 1024 * 1024;
export const ACCEPTED = [".md", ".pdf", ".txt", ".csv", ".json"];

/** The design's clock runs at 30 ticks per minute. */
export const SECONDS_PER_TICK = 2;

// First three colors come from the design; the rest extend it for larger swarms.
const PALETTE = ["#0077FF", "#FFA500", "#12A594", "#8E4EC6", "#D6409F", "#5B5BD6"];

export function agentColor(agents: AgentInfo[], id: string) {
  const index = agents.findIndex((a) => a.id === id);
  return PALETTE[(index < 0 ? 0 : index) % PALETTE.length];
}

/** Light tint for chips and lanes, e.g. #0077FF → #EAF3FF. */
export const tint = (color: string) => `color-mix(in srgb, ${color} 8%, white)`;

/** Dark shade for text on a tint, e.g. #0077FF → #005FCC. */
export const shade = (color: string, amount = 80) =>
  `color-mix(in srgb, ${color} ${amount}%, black)`;

export const SENTIMENT_COLORS: Record<Sentiment["label"], string> = {
  positive: "#16A34A",
  neutral: "#A1A1AA",
  negative: "#DC2626",
};

/** The sentiment of the last message an agent sent or finished with, up to `tick`. */
export function agentSentiment(events: SwarmEvent[], agent: string, tick: number): Sentiment | null {
  let latest: Sentiment | null = null;
  for (const e of events) {
    if (e.tick > tick) break;
    if (e.agent === agent && (e.kind === "send" || e.kind === "finish") && e.sentiment) latest = e.sentiment;
  }
  return latest;
}

export const initials = (id: string) => id.slice(0, 2).toUpperCase();

export function clock(tick: number) {
  const seconds = tick * SECONDS_PER_TICK;
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

export function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function quote(text: string, limit = 80) {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > limit ? `${flat.slice(0, limit - 1)}…` : flat;
}

export function describe(event: SwarmEvent) {
  switch (event.kind) {
    case "receive":
      return `Received from ${event.peer}: ${quote(event.content)}`;
    case "send":
      return `Sent to ${event.peer}: ${quote(event.content)}`;
    case "wait":
      return "Waited: no new input";
    case "finish":
      return `Finished: ${quote(event.content)}`;
    case "error":
      return `Error: ${quote(event.content)}`;
  }
}

async function check(response: Response) {
  if (response.ok) return response.json();
  const body = await response.json().catch(() => null);
  throw new Error(body?.detail ?? `Request failed (${response.status})`);
}

export const fetchRun = (id: string): Promise<Run> =>
  fetch(`/api/projects/${encodeURIComponent(id)}`).then(check);

export function createProject(goal: string, files: File[]): Promise<Run> {
  const body = new FormData();
  body.append("goal", goal);
  for (const file of files) body.append("files", file);
  return fetch("/api/projects", { method: "POST", body }).then(check);
}
