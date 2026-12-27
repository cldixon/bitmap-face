/** What can be asked about a performance. Shared by the page and the server. */

export type Task = "compare" | "rate" | "name";

/**
 * To add a kind of question: a mode here, and how it looks in Annotate.svelte. A mode with a
 * `source` asks only about lines from there, and other comparisons leave those lines to it.
 */
export const MODES = {
  takes: { task: "compare", set: "train", source: "dot-takes", title: "Pick the livelier take", about: "Dot acts the same line twice. Pick the take that feels more alive." },
  compare: { task: "compare", set: "train", title: "Compare two", about: "Two faces say the same line. Pick the better one. Tap a face to see it alone." },
  rate: { task: "rate", set: "train", title: "Rate one", about: "One face, one line. Say if it works, and what is off." },
  name: { task: "name", set: "train", title: "Name the feeling", about: "A face with no words. Say what it seems to feel." },
  test: { task: "compare", set: "test", title: "Test the models", about: "Compare two models on lines that are never trained on." },
} as const satisfies Record<string, { task: Task; set: "train" | "test"; source?: string; title: string; about: string }>;

export type Mode = keyof typeof MODES;

export const VERDICTS = {
  compare: ["first", "second", "both", "neither"],
  rate: ["good", "okay", "wrong"],
  name: ["warm", "sad", "angry", "scared", "surprised", "disgusted", "puzzled", "plain", "unclear"],
} as const satisfies Record<Task, readonly string[]>;

export const TAGS = ["wrong feeling", "too flat", "too much", "too early", "too late", "jittery", "badly drawn"] as const;

/** `said` is when each word of the reply starts, in seconds. */
export type Words = { user: string; reply: string; said: number[] };

/** Lines to look at with the models named. `clips` maps what made a clip to its key. */
export type Named = {
  lines: { words: Words; fps: number; feeling: string | null; clips: Record<string, string> }[];
  /** Pairs still to be judged blind. Their lines are not here. */
  waiting: number;
};

/** One question. `clips` are opaque: nothing in them says which model acted. */
export type Item = {
  mode: Mode;
  clips: string[];
  fps: number;
  words?: Words;
};

export type Answer = {
  /** Made by the page, so that sending it again is harmless. */
  id: string;
  mode: Mode;
  clips: string[];
  verdict: string;
  tags: string[];
  /** Moments that looked off, in seconds from the first frame. */
  marks: number[];
  note: string;
  seconds: number;
  plays: number;
};

export type Progress = { answers: number; covered: number; of: number };

const list = (x: unknown, ok: (y: unknown) => boolean, max: number) => Array.isArray(x) && x.length <= max && x.every(ok);
const number = (x: unknown) => typeof x === "number" && Number.isFinite(x) && x >= 0;

/** What is wrong with an answer, or null. */
export function allowed(x: Answer): string | null {
  if (typeof x?.id !== "string" || !/^[\w-]{8,64}$/.test(x.id)) return "bad id";
  if (!Object.hasOwn(MODES, x.mode)) return "no such task";
  const { task } = MODES[x.mode];
  if (!list(x.clips, (c) => typeof c === "string", 2) || x.clips.length !== (task === "compare" ? 2 : 1)) return "wrong number of clips";
  if (!(VERDICTS[task] as readonly string[]).includes(x.verdict)) return "no such answer";
  if (!list(x.tags, (t) => (TAGS as readonly unknown[]).includes(t), TAGS.length)) return "no such tag";
  if (!list(x.marks, number, 50)) return "bad marks";
  if (typeof x.note !== "string" || x.note.length > 2000) return "bad note";
  if (!number(x.seconds) || !number(x.plays)) return "bad timing";
  return null;
}
