import { expect, test } from "bun:test";
import { VERSIONS, models, shortName } from "./versions.ts";

test("models are named by id or old name, oldest first, and a stranger goes last", () => {
  expect(models(["stranger", "dot-2.1", "dot-1.1", "direct_main", "mixture_ahead", "words", "face-1", "words"])).toEqual([
    { made_by: "face-1", name: "Face 1 · Labels" },
    { made_by: "words", name: "Face 2 · Words" },
    { made_by: "mixture_ahead", name: "Face 3.2 · Looks ahead" },
    { made_by: "direct_main", name: "Bit 1 · Draws itself, slowly" },
    { made_by: "dot-1.1", name: "Bit 1.1 · Draws itself" },
    { made_by: "dot-2.1", name: "Bit 2.1 · Fewer glitches" },
    { made_by: "stranger", name: "stranger" },
  ]);
});

test("every version has a short name of its own to sign its replies with", () => {
  const names = VERSIONS.map(shortName);
  expect(names).toContain("Bit 1.1");
  expect(names.join()).not.toContain("·");
  expect(new Set(names).size).toBe(VERSIONS.length);
});
