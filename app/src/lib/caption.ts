/** Captions: a line cut into phrases short enough to read without looking away from a face. */

const LONGEST = 24;

/** Where each phrase begins. One ends with a sentence, at a pause once it has some length, or when full. */
export function phrases(words: string[]): number[] {
  const starts: number[] = [];
  let length = Infinity;
  words.forEach((word, i) => {
    const before = words[i - 1] ?? "";
    const pause = /[.?!]"?$/.test(before) || (/[,;:]$/.test(before) && length >= LONGEST / 2);
    if (pause || length + 1 + word.length > LONGEST) {
      starts.push(i);
      length = word.length;
    } else length += 1 + word.length;
  });
  return starts;
}

/** How long a phrase stays after its last word begins, unless the next word comes sooner. */
const LINGER = 0.3;

/**
 * The words on show at a moment, as [from, to), or null before the first phrase. A phrase is
 * shown a little early, to be read, but never before the last word of the one it replaces is said.
 */
export function phraseAt(starts: number[], said: number[], seconds: number, early = 0.25): [number, number] | null {
  const shown = (i: number) => Math.max(said[i]! - early, i ? Math.min(said[i]!, said[i - 1]! + LINGER) : 0);
  const next = starts.findIndex((i) => shown(i) > seconds);
  if (next === 0) return null;
  const at = next < 0 ? starts.length - 1 : next - 1;
  return [starts[at]!, starts[at + 1] ?? said.length];
}

/** When the last word ends, in seconds: the length `spoken_at` in bitmap_face/motion/words.py gives it. */
export const spokenBy = (words: string[], said: number[]): number =>
  (said.at(-1) ?? 0) + 0.12 + 0.045 * (words.at(-1)?.length ?? 0);

/** Long enough to read an exchange before it is played, in milliseconds. */
export const readingTime = (words?: { user: string; reply: string }): number =>
  Math.min(5000, Math.max(1200, 33 * ((words?.reply.length ?? 0) + (words?.user.length ?? 0))));
