import { expect, test } from "bun:test";
import { Idle } from "./idle.ts";

const picture = (n: number) => btoa(String.fromCharCode(n, ...new Uint8Array(127)));
const pictures = [0, 1, 2, 3, 4].map(picture);
/** Two takes that both rest on picture 0. */
const quiet = { pictures, takes: [[0, 1, 2, 0, 0], [0, 3, 4, 0]] };

test("it only ever goes on as some take did", () => {
  const next = new Set(quiet.takes.flatMap((t) => t.slice(1).map((p, i) => `${t[i]}>${p}`)));
  let seed = 1;
  const face = new Idle(quiet, () => (seed = (seed * 16807) % 2147483647) / 2147483647);
  const seen = [0, ...Array.from({ length: 5000 }, () => face.tick()[0]!)];
  for (let i = 1; i < seen.length; i++) expect(next).toContain(`${seen[i - 1]}>${seen[i]}`);
  expect(new Set(seen).size).toBe(5);
});

test("a take that ends nowhere else starts over", () => {
  const face = new Idle({ pictures, takes: [[0, 1, 2]] }, () => 0.99);
  expect(Array.from({ length: 5 }, () => face.tick()[0])).toEqual([1, 2, 0, 1, 2]);
});
