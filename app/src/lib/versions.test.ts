import { expect, test } from "bun:test";
import { models } from "./versions.ts";

test("models are named by id or old name, oldest first, and a stranger goes last", () => {
  expect(models(["stranger", "direct_main", "mixture_ahead", "words", "face-1", "words"])).toEqual([
    { made_by: "face-1", name: "Face 1 · Labels" },
    { made_by: "words", name: "Face 2 · Words" },
    { made_by: "mixture_ahead", name: "Face 3.2 · Looks ahead" },
    { made_by: "direct_main", name: "Dot 1 · Draws itself, slowly" },
    { made_by: "stranger", name: "stranger" },
  ]);
});
