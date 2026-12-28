/**
 * Plays a face that moves, from the records bitmap_face/express/perform.py sends.
 *
 * Between replies the face goes on with its last quiet stretch, forwards and then
 * backwards, for as long as it is left alone; that costs nothing. Each message carries
 * the face's latest frames, whole, so the model continues from what is on the screen. The reply
 * takes about two seconds to arrive, so the frames sent include LEAD still to be shown.
 */
export const FPS = 15;
/** Codes, talking and mood come first in a record. Then the picture. */
const STATE = 23;
const RECORD = STATE + 128;
/** How much of the past the model looks at. */
const PAST = 120;
const LEAD = 2 * FPS;

export type Told = { frames: string; words: [text: string, at: number][] };
type Frame = { record: Uint8Array; words: string };

export const bytes = (base64: string) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

export function records(base64: string): Uint8Array[] {
  const all = bytes(base64);
  return Array.from({ length: all.length / RECORD }, (_, i) => all.subarray(i * RECORD, (i + 1) * RECORD));
}

/** A frame that is only a picture. */
export function record(picture: Uint8Array): Uint8Array {
  const whole = new Uint8Array(RECORD);
  whole.set(picture, STATE);
  return whole;
}

export class Moving {
  /** The picture on show: 128 bytes, or null before there is one. */
  picture: Uint8Array | null = null;
  /** Called with the words of each frame as it is shown. */
  onwords: (text: string) => void = () => {};

  private plan: Frame[] = [];
  private shown: Uint8Array[] = [];
  private rest: Uint8Array[] = [];
  private at = 0;
  private step = 1;
  /** What is still to come when the plan runs out: a reply, the quiet frames after it, or nothing. */
  private coming: "reply" | "quiet" | null = null;
  private finish: (() => void) | null = null;

  /** Nothing to live in yet, or a single picture. */
  get still(): boolean {
    return this.rest.length < 2;
  }

  /** A quiet stretch to live in. */
  settle(quiet: Uint8Array[]): void {
    this.rest = quiet;
    this.at = 0;
    this.step = 1;
  }

  /** Be somebody else, with nothing from before. More quiet frames may follow; `stop` when they have. */
  become(quiet: Uint8Array[]): void {
    this.plan = [];
    this.shown = [];
    this.settle(quiet);
    this.coming = "quiet";
  }

  /** The frames a reply should continue from, base64. Until it comes, only those are shown. */
  ask(): string {
    while (this.plan.length < LEAD && this.rest.length) this.plan.push({ record: this.quiet(), words: "" });
    this.coming = "reply";
    const past = [...this.shown, ...this.plan.map((f) => f.record)].slice(-PAST);
    return btoa(past.map((r) => String.fromCharCode(...r)).join(""));
  }

  /** More of the reply. */
  add({ frames, words }: Told): void {
    const more = records(frames).map((record) => ({ record, words: "" }));
    for (const [text, at] of words) more[at]!.words += text;
    this.plan.push(...more);
  }

  /** The reply has been sent whole: resolves when it has been shown. Quiet frames follow. */
  spoken(): Promise<void> {
    this.settle([]);
    this.coming = "quiet";
    return new Promise((done) => {
      if (this.plan.length) this.finish = done;
      else done();
    });
  }

  /** Quiet frames after a reply. */
  addQuiet({ frames }: Told): void {
    this.rest.push(...records(frames));
  }

  /** Nothing more is coming, or nobody is waiting for it. */
  stop(): void {
    this.coming = null;
    // A reply broken off before its quiet end leaves nothing to rest in but itself.
    if (!this.rest.length) this.settle([...this.shown, ...this.plan.map((f) => f.record)].slice(-PAST));
  }

  /** Stop in the middle of a reply: what is still to be shown never is. */
  cut(): void {
    this.plan = [];
    this.stop();
    this.finish?.();
    this.finish = null;
  }

  /** Show the next frame. */
  tick(): void {
    const next = this.plan.shift();
    const record = next?.record ?? this.idle();
    if (record) {
      this.picture = record.subarray(STATE);
      this.shown.push(record);
      if (this.shown.length > PAST) this.shown.shift();
    }
    if (next?.words) this.onwords(next.words);
    if (!this.plan.length) {
      this.finish?.();
      this.finish = null;
    }
  }

  private idle(): Uint8Array | null {
    // A reply goes on from the frames it was sent, so the face holds still for one that is late.
    if (!this.rest.length || this.coming === "reply") return null;
    if (this.coming === "quiet" && this.at >= this.rest.length) return null;
    return this.quiet();
  }

  private quiet(): Uint8Array {
    if (this.rest.length === 1) return this.rest[0]!;
    if (this.at >= this.rest.length) [this.step, this.at] = [-1, this.rest.length - 2];
    if (this.at < 0) [this.step, this.at] = [1, 1];
    const record = this.rest[this.at]!;
    this.at += this.step;
    return record;
  }
}
