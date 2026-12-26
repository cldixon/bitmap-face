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

/** The words on show at a moment, as [from, to), or null before the first phrase. */
export function phraseAt(starts: number[], said: number[], seconds: number, early = 0.25): [number, number] | null {
  const next = starts.findIndex((i) => said[i]! - early > seconds);
  if (next === 0) return null;
  const at = next < 0 ? starts.length - 1 : next - 1;
  return [starts[at]!, starts[at + 1] ?? said.length];
}

/** Long enough to read an exchange before it is played, in milliseconds. */
export const readingTime = (words?: { user: string; reply: string }): number =>
  Math.min(5000, Math.max(1200, 33 * ((words?.reply.length ?? 0) + (words?.user.length ?? 0))));
