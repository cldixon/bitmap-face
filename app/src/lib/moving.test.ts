import { expect, test } from "bun:test";
import { Moving } from "./moving.ts";

/** Frames whose first code and first picture byte are their number. */
const frames = (...numbers: number[]) => {
  const bytes = new Uint8Array(numbers.length * 151);
  numbers.forEach((n, i) => (bytes[i * 151] = bytes[i * 151 + 23] = n));
  return btoa(String.fromCharCode(...bytes));
};
const range = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => from + i);
const told = (...numbers: number[]) => ({ frames: frames(...numbers), words: [] as [string, number][] });
const watch = (face: Moving, n: number) =>
  range(0, n).map(() => {
    face.tick();
    return face.picture?.[0];
  });

function rested(...numbers: number[]): Moving {
  const face = new Moving();
  face.addQuiet(told(...numbers));
  return face;
}

test("left alone, it goes back and forth through its quiet stretch", () => {
  expect(watch(new Moving(), 1)).toEqual([undefined]);
  expect(watch(rested(1, 2, 3), 8)).toEqual([1, 2, 3, 2, 1, 2, 3, 2]);
  expect(watch(rested(1), 3)).toEqual([1, 1, 1]);
});

test("a reply follows the frames it was asked to go on from, however late or early", () => {
  for (const wait of [5, 40]) {
    const face = rested(...range(1, 100));
    watch(face, 3);
    const past = atob(face.ask());
    const sent = range(0, past.length / 151).map((i) => past.charCodeAt(i * 151));
    expect(sent).toEqual(range(1, 34)); // three it has shown, thirty it is about to
    const waited = watch(face, wait);
    face.add(told(200, 201));
    const seen = [1, 2, 3, ...waited, ...watch(face, 45)];
    expect(seen.filter((n, i) => n !== seen[i - 1])).toEqual([...sent, 200, 201]);
  }
});

test("no more than the model looks at is sent back", () => {
  const face = rested(...range(0, 250));
  watch(face, 240);
  expect(atob(face.ask()).length).toBe(120 * 151);
});

test("words come with their frame, and the reply ends when its last one has been shown", async () => {
  const face = rested(1, 2);
  let said = "";
  face.onwords = (text) => (said += text);
  face.ask();
  watch(face, 30);
  face.add({ frames: frames(10, 11, 12), words: [["Oh", 0], [" no.", 2]] });
  let over = false;
  const spoken = face.spoken().then(() => (over = true));
  face.addQuiet(told(20, 21));
  watch(face, 2);
  await Promise.resolve();
  expect([said, over]).toEqual(["Oh", false]);
  watch(face, 1);
  await spoken;
  expect(said).toBe("Oh no.");
  // It waits for the rest of the quiet frames, and turns back only once there are no more.
  expect(watch(face, 3)).toEqual([20, 21, 21]);
  face.addQuiet(told(22));
  face.stop();
  expect(watch(face, 3)).toEqual([22, 21, 20]);
});

test("a reply broken off leaves a face that still moves", async () => {
  const face = rested(1, 2);
  face.ask();
  face.add(told(10));
  const spoken = face.spoken();
  face.stop();
  watch(face, 31);
  await spoken;
  expect(new Set(watch(face, 60)).size).toBeGreaterThan(1);
});
