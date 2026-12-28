/** The app's own server. It holds the password and the model's key; see server/index.ts. */
import type { Example } from "./datasets.ts";
import type { Told } from "./moving.ts";
import type { Answer, Item, Mode, Named, Progress } from "./tasks.ts";

/** `by` is the name of the face that gave a reply, and `face` its last picture while it spoke. */
export type Message = { role: "user" | "assistant"; content: string; by?: string; face?: Uint8Array };

/** One token's face, as bitmap_face/express/demo.py writes it. */
export type Frame = {
  label: string;
  p: number;
  intensity: number;
  cue: string | null;
  knobs: number[];
};

export type Token = { text: string; frame: Frame };
/** `cut` when the reply hit the model service's length limit. */
export type End = { done: true; tokens: number; seconds: number; cut?: boolean };
type StreamEvent = Token | End | { error: string };

export class SignedOut extends Error {}

/** Only what the model reads: not the pictures the page keeps with it. */
const said = (messages: Message[]) => messages.map(({ role, content, by }) => ({ role, content, by }));

const post = (path: string, body: unknown = {}, signal?: AbortSignal) =>
  send(path, {
    signal,
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });

async function send(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(path, init);
  if (response.ok) return response;
  const answer = await response.json().catch(() => null);
  const message = answer?.error ?? `the server said ${response.status}`;
  throw response.status === 401 ? new SignedOut(message) : new Error(message);
}

export async function signedIn(): Promise<boolean> {
  return (await fetch("/api/session")).ok;
}

export async function signIn(password: string): Promise<void> {
  await post("/api/login", { password });
}

/**
 * Resolves once the model is loaded, which takes a while if it was asleep, with records
 * (see moving.ts) of a face to show until the first reply.
 */
export async function wake(): Promise<string> {
  return (await (await post("/api/wake")).json()).opening;
}

/**
 * The reply to a conversation from a face that moves, which goes on from `past`: frames
 * with their words, then the end of the reply, then quiet frames. `portrait` is who to be,
 * for a version that takes on a character.
 */
export async function* act(
  messages: Message[],
  version: string,
  past: string,
  portrait: string | undefined,
  signal: AbortSignal,
): AsyncGenerator<Told | End, void> {
  const response = await post("/api/chat", { messages: said(messages), version, past, portrait }, signal);
  for await (const event of jsonLines<Told | End | { error: string }>(response.body!)) {
    if ("error" in event) throw new Error(event.error);
    yield event;
  }
}

/** A character sitting quietly, from its portrait on: frames without words. */
export async function* sit(version: string, portrait: string, signal: AbortSignal): AsyncGenerator<Told, void> {
  const response = await post("/api/sit", { version, portrait }, signal);
  yield* jsonLines<Told>(response.body!);
}

/** The reply to a conversation, a token at a time, from a face that has one for each token. */
export async function* reply(messages: Message[], version: string, signal: AbortSignal): AsyncGenerator<Token, End> {
  const response = await post("/api/chat", { messages: said(messages), version }, signal);
  for await (const event of jsonLines<StreamEvent>(response.body!)) {
    if ("error" in event) throw new Error(event.error);
    if ("done" in event) return event;
    yield event;
  }
  throw new Error("the reply was cut off");
}

/** A question with its clips' frames, 128 bytes each. */
export type Loaded = Item & { frames: Uint8Array[] };

export const progress = async (): Promise<Record<Mode, Progress>> => (await send("/api/annotate/progress")).json();

/** A clip's frames, 128 bytes each. */
export const clip = async (key: string) =>
  new Uint8Array(await (await send(`/api/annotate/clip/${key}`)).arrayBuffer());

/** Performances of the same lines by every model, with their names. */
export const named = async (): Promise<Named> => (await send("/api/annotate/named")).json();

/** The next question, or null when all have been asked. `pending` are ones not answered yet. */
export async function nextItem(mode: Mode, pending: Item[]): Promise<Loaded | null> {
  const query = new URLSearchParams([["mode", mode], ...pending.map((p) => ["pending", p.clips.join(",")])]);
  const item: Item | null = await (await send(`/api/annotate/next?${query}`)).json();
  if (!item) return null;
  return { ...item, frames: await Promise.all(item.clips.map(clip)) };
}

export async function saveAnswer(answer: Answer): Promise<void> {
  await post("/api/annotate/answer", answer);
}

export async function undoAnswer(id: string): Promise<void> {
  await post("/api/annotate/undo", { id });
}

/** Examples of a dataset; none before a script has sent them. */
export const examples = async (id: string): Promise<Example[]> => (await send(`/api/datasets/${id}`)).json();

/**
 * The clips of the Intro page, 128 bytes a frame in base64, and when each word is said. None before a script has sent them.
 * They are of these very words, so new words need a new name here: a page still open has the old ones.
 */
export const intro = async (): Promise<{ clips: string[]; said: number[] } | undefined> =>
  (await (await send("/api/datasets/intro-bit")).json())[0];

export async function* jsonLines<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (rest + decoder.decode(value, { stream: true })).split("\n");
      rest = lines.pop()!;
      for (const line of lines) if (line) yield JSON.parse(line) as T;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}
