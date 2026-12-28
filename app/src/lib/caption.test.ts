import { expect, test } from "bun:test";
import { phraseAt, phrases, spokenBy } from "./caption.ts";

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

test("in running speech, a phrase waits for the last word of the one before it", () => {
  const said = [1, 1.3, 1.5, 2]; // "a" is said at 1.3, and the next phrase begins 0.2 s later
  expect(phraseAt([0, 2], said, 1.3)).toEqual([0, 2]);
  expect(phraseAt([0, 2], said, 1.45)).toEqual([0, 2]);
  expect(phraseAt([0, 2], said, 1.5)).toEqual([2, 4]);
});

test("a reply is over when its last word has been said", () => {
  expect(spokenBy(["Oh", "no."], [1, 2])).toBeCloseTo(2.255);
});
