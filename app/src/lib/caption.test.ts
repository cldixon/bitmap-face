import { expect, test } from "bun:test";
import { phraseAt, phrases } from "./caption.ts";

const cut = (line: string) => {
  const words = line.split(" ");
  const starts = phrases(words);
  return starts.map((a, k) => words.slice(a, starts[k + 1]).join(" "));
};

test("phrases follow sentences and pauses, and stay short", () => {
  expect(cut("I'm sorry, but we usually don't do it. It is our policy.")).toEqual([
    "I'm sorry, but we", "usually don't do it.", "It is our policy.",
  ]);
  expect(cut("Well, yes, in the morning, if I can.")).toEqual(["Well, yes, in the", "morning, if I can."]);
  expect(cut("Really? No.")).toEqual(["Really?", "No."]);
  expect(cut("incomprehensibilities-and-more yes")).toEqual(["incomprehensibilities-and-more", "yes"]);
});

test("a phrase arrives just before its first word and stays until the next", () => {
  const said = [1, 1.3, 2, 2.4];
  expect(phraseAt([0, 2], said, 0.5)).toBeNull();
  expect(phraseAt([0, 2], said, 0.8)).toEqual([0, 2]);
  expect(phraseAt([0, 2], said, 1.7)).toEqual([0, 2]);
  expect(phraseAt([0, 2], said, 1.8)).toEqual([2, 4]);
  expect(phraseAt([0, 2], said, 99)).toEqual([2, 4]);
});
