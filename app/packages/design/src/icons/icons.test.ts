import { expect, test } from "bun:test";
import { PIXELS, path } from "./pixels.ts";

test("icons are eight pixels square", () => {
  for (const rows of Object.values(PIXELS)) {
    expect(rows).toHaveLength(8);
    for (const row of rows) expect(row).toMatch(/^[.#]{8}$/);
  }
});

test("a path has a box for each run of pixels", () => {
  expect(path(["#.##", "...."])).toBe("M0 0h1v1h-1zM2 0h2v1h-2z");
});
