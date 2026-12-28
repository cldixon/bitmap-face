import { expect, test } from "bun:test";
import { DATASETS, STAGES, lasts, pictures } from "./datasets.ts";

const frames = (n: number) => btoa("\0".repeat(128 * n));

test("every dataset can be addressed, and has a picture and its sources", () => {
  expect(new Set(DATASETS.map((d) => d.id)).size).toBe(DATASETS.length);
  for (const d of DATASETS) {
    expect(d.id).toMatch(/^[a-z0-9-]{1,40}$/); // what server/datasets.ts takes
    expect(pictures(d.icon).length).toBe(128);
    expect(d.sources.length).toBeGreaterThan(0);
  }
});

test("the list is in the order of the stages, and none is empty", () => {
  const order = DATASETS.map((d) => STAGES.findIndex((s) => s.id === d.stage));
  expect(order).toEqual(order.toSorted((a, b) => a - b));
  expect(new Set(order).size).toBe(STAGES.length);
});

test("an example lasts as long as its longest part, and stills don't move", () => {
  const stills = { show: "stills", label: "", frames: frames(9) } as const;
  expect(lasts({ title: "", source: [], made: [stills] })).toBe(0);
  const clip = { show: "clip", label: "", frames: frames(3) } as const;
  const track = { show: "track", label: "", values: [1, 2, 3, 4] } as const;
  expect(lasts({ title: "", source: [{ ...track, values: [...track.values] }], made: [clip, stills] })).toBe(4);
});
