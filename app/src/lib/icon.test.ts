import { expect, test } from "bun:test";
import { CHARACTERS } from "./characters.ts";
import { outside, pack } from "./icon.ts";
import { bytes } from "./moving.ts";

const at = (x: number, y: number) => y * 32 + x;

test("around a face is clear, and inside it is paper", () => {
  const clear = outside(bytes(CHARACTERS[0]!.portrait));
  expect([clear[at(0, 0)], clear[at(31, 31)], clear[at(16, 16)]]).toEqual([1, 1, 0]);
});

test("a gap in the outline does not empty the face", () => {
  const picture = bytes(CHARACTERS[0]!.portrait);
  const before = outside(picture);
  picture.fill(0, 4, 8); // the top of the head
  expect(outside(picture, before)).toBe(before);
});

test("pixels pack into the bytes the pictures come in", () => {
  const pixels = new Uint8Array(1024);
  pixels[0] = pixels[9] = pixels[1023] = 1;
  const picture = pack(pixels);
  expect([picture.length, picture[0], picture[1], picture[127]]).toEqual([128, 128, 64, 1]);
});
