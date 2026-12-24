import { expect, test } from "bun:test";
import { WideFace, glide, idsToLatent } from "./decoder.js";

const dir = `${import.meta.dir}/../../data/wide`;
const meta = () => Bun.file(`${dir}/decoder.json`).json();
const bin = await Bun.file(`${dir}/decoder.bin`).arrayBuffer();
const fixture = await Bun.file(`${dir}/decoder_fixture.json`).json();

const hex = (bits: Uint8Array) => {
  let out = "";
  for (let i = 0; i < bits.length; i += 4) {
    out += (bits[i] * 8 + bits[i + 1] * 4 + bits[i + 2] * 2 + bits[i + 3]).toString(16).toUpperCase();
  }
  return out;
};
const apart = (a: string, b: string) => {
  let n = 0;
  for (let i = 0; i < a.length; i++) {
    for (let v = parseInt(a[i], 16) ^ parseInt(b[i], 16); v; v &= v - 1) n++;
  }
  return n;
};

for (const simd of [true, false]) {
  test(`draws Python's faces, one-byte weights and all (simd: ${simd})`, async () => {
    const face = await WideFace.create(await meta(), bin, { simd });
    expect(face.simd).toBe(simd);
    const wrong = fixture.z.map((z: number[], i: number) => apart(hex(face.decode(z)), fixture.hex[i]));
    const mean = wrong.reduce((a: number, b: number) => a + b, 0) / wrong.length;
    console.log(`  mean ${mean.toFixed(2)} pixels from Python, worst ${Math.max(...wrong)}`);
    expect(mean).toBeLessThan(4);
  });
}

test("ids become the numbers Python gives them", () => {
  fixture.ids.forEach((ids: number[], i: number) => {
    idsToLatent(ids).forEach((v, k) => expect(v).toBeCloseTo(fixture.z[i][k], 5));
  });
});

test("glide passes through every token and stays put past the ends", () => {
  const keys = [idsToLatent([0, 0]), idsToLatent([255, 0]), idsToLatent([255, 255])];
  expect(glide(keys, 1)).toEqual(keys[1]);
  expect(glide(keys, 9)).toEqual(keys[2]);
  expect(glide(keys, 0.5)[0]).toBeCloseTo(0, 6);
});
