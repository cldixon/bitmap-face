import { expect, test } from "bun:test";
import { CHARACTERS } from "./characters.ts";
import { bytes } from "./moving.ts";

test("every character has a name of its own and a whole picture", () => {
  for (const key of ["id", "name", "portrait"] as const) {
    expect(new Set(CHARACTERS.map((c) => c[key])).size).toBe(CHARACTERS.length);
  }
  for (const c of CHARACTERS) expect(bytes(c.portrait).length).toBe(128);
});
