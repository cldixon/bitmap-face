/**
 * The browser decoder is held to the Python one, pixel for pixel.
 *
 * `python -m bitmap_face.face32.export_web` writes latents and the bitmaps the
 * float32 checkpoint decodes them to; this decodes the same latents from the
 * float16 weights the browser gets, on both kernels, and compares. It needs no
 * server and no browser.
 *
 *   bun test web/face32
 */
import { describe, expect, test } from "bun:test";
import { join } from "node:path";
import { Face32, PIXELS, bitsFromHex, erf, halfToFloat32, hexRows } from "./decoder.js";
import { BLINK, BLINK_MS, FacePlayer, blinkAmount, ease, parseTimeline } from "./player.js";

const DATA = join(import.meta.dir, "..", "..", "data", "face32");
const meta = await Bun.file(join(DATA, "decoder.json")).json();
const bin = await Bun.file(join(DATA, "decoder.bin")).arrayBuffer();
const fixture = await Bun.file(join(DATA, "decoder_fixture.json")).json();

const simd = await Face32.create(meta, bin);
const plain = await Face32.create(meta, bin, { simd: false });
const kernels: [string, Face32][] = [["wasm simd", simd], ["plain js", plain]];

const wrongPixels = (bits: Uint8Array, hex: string[]) => {
  const want = bitsFromHex(hex);
  let n = 0;
  for (let i = 0; i < PIXELS; i++) if (bits[i] !== want[i]) n++;
  return n;
};

/** Mean ms per decode: the best of several batches, so a busy machine does not fail the build. */
function timeDecode(face: Face32, batches = 7, per = 100): number {
  const zs = fixture.random.map((r: any) => Float32Array.from(r.z));
  for (let i = 0; i < per; i++) face.decode(zs[i % zs.length]); // let the JIT settle
  let best = Infinity;
  for (let b = 0; b < batches; b++) {
    const t0 = performance.now();
    for (let i = 0; i < per; i++) face.decode(zs[i % zs.length]);
    best = Math.min(best, (performance.now() - t0) / per);
  }
  return best;
}

describe("decoder", () => {
  test("this engine runs the SIMD kernel, so both kernels really are under test", () => {
    expect(simd.simd).toBe(true);
    expect(plain.simd).toBe(false);
  });

  for (const [name, face] of kernels) {
    test(`${name}: all 93 keyframes match Python bit for bit`, () => {
      expect(fixture.keyframes.length).toBe(93);
      const off = fixture.keyframes
        .map((k: any) => [`${k.label}@${k.intensity}`, wrongPixels(face.decode(k.z), k.hex)])
        .filter(([, n]: [string, number]) => n > 0);
      expect(off).toEqual([]);
    });

    test(`${name}: at least 99.9% of pixels match over 200 random latents`, () => {
      expect(fixture.random.length).toBe(200);
      let wrong = 0;
      for (const r of fixture.random) wrong += wrongPixels(face.decode(r.z), r.hex);
      const share = 1 - wrong / (200 * PIXELS);
      console.log(`  ${name}: ${wrong} of ${200 * PIXELS} pixels differ (${(share * 100).toFixed(4)}% match)`);
      expect(share).toBeGreaterThanOrEqual(0.999);
    });
  }

  test("the two kernels produce identical outputs, not merely the same bits", () => {
    for (const r of [...fixture.keyframes, ...fixture.random]) {
      const a = Float32Array.from(simd.logits(r.z));
      const b = plain.logits(r.z);
      expect(a.every((v, i) => Object.is(v, b[i]))).toBe(true);
    }
  });

  test("decode takes under 2 ms a frame", () => {
    const ms = timeDecode(simd);
    console.log(`  wasm simd: ${ms.toFixed(3)} ms a frame; plain js: ${timeDecode(plain, 3, 30).toFixed(3)} ms`);
    expect(ms).toBeLessThan(2);
  }, 30_000);

  test("decoder.bin is at most 1.5 MB", () => {
    console.log(`  decoder.bin: ${bin.byteLength} bytes`);
    expect(bin.byteLength).toBeLessThanOrEqual(1_500_000);
  });

  test("a latent of the wrong kind does not take the page down", () => {
    expect(() => simd.decode(new Float32Array(16).fill(NaN))).not.toThrow();
    expect(() => simd.decode(new Float32Array(16).fill(1e30))).not.toThrow();
    expect(() => simd.decode(new Float32Array(16).fill(-1e30))).not.toThrow();
    expect(wrongPixels(simd.decode(fixture.keyframes[0].z), fixture.keyframes[0].hex)).toBe(0);
  });
});

describe("mapper, readout and mixtures", () => {
  test("knobsFor mirrors knobs_for", () => {
    for (const m of fixture.mixtures) {
      const got = simd.knobsFor(m.weights, m.intensity, m.gaze);
      for (let i = 0; i < got.length; i++) expect(Math.abs(got[i] - m.knobs[i])).toBeLessThan(1e-5);
    }
    expect(() => simd.knobsFor({ hapy: 1 })).toThrow(/unknown expression/);
    expect(() => simd.knobsFor({ happy: -1 })).toThrow(RangeError);
  });

  test("latentFor matches the Python mapper to float16 precision, and draws the same face", () => {
    let worst = 0;
    let pixels = 0;
    const a = new Uint8Array(PIXELS);
    for (const m of fixture.mapper) {
      const z = simd.latentFor(m.knobs);
      for (let i = 0; i < z.length; i++) worst = Math.max(worst, Math.abs(z[i] - m.z[i]));
      simd.decode(z, a);
      const b = simd.decode(m.z);
      for (let i = 0; i < PIXELS; i++) if (a[i] !== b[i]) pixels++;
    }
    console.log(`  mapper: worst latent difference ${worst.toExponential(2)}, ${pixels} pixels differ over ${fixture.mapper.length} faces`);
    expect(worst).toBeLessThan(0.02);
    expect(pixels / fixture.mapper.length).toBeLessThan(0.25);
  });

  test("knobsOf matches the Python readout", () => {
    for (const r of fixture.readout) {
      const k = simd.knobsOf(r.z);
      for (let i = 0; i < k.length; i++) {
        const k01 = meta.knobs.signed[i] ? (k[i] + 1) / 2 : k[i];
        expect(Math.abs(k01 - r.knobs01[i])).toBeLessThan(2e-3);
      }
    }
  });

  test("every expression has an anchor latent that decodes", () => {
    expect(simd.expressionNames.length).toBe(24);
    for (const name of simd.expressionNames) expect(simd.decode(simd.anchorLatent(name)).length).toBe(PIXELS);
  });
});

describe("small parts", () => {
  test("float16 decoding covers zero, subnormals, infinities and ordinary values", () => {
    const words = [0x0000, 0x8000, 0x3c00, 0xc000, 0x3555, 0x0001, 0x03ff, 0x7bff, 0x7c00, 0xfc00];
    const bytes = new Uint8Array(words.flatMap((w) => [w & 0xff, w >> 8]));
    const got = Array.from(halfToFloat32(bytes));
    expect(Object.is(got[0], 0)).toBe(true);
    expect(Object.is(got[1], -0)).toBe(true);
    expect(got.slice(2, 4)).toEqual([1, -2]);
    expect(got[4]).toBeCloseTo(0.333251953125, 12);
    expect(got[5]).toBe(2 ** -24);
    expect(got[6]).toBe(1023 * 2 ** -24);
    expect(got[7]).toBe(65504);
    expect(got.slice(8)).toEqual([Infinity, -Infinity]);
    expect(Number.isNaN(halfToFloat32(new Uint8Array([0x01, 0x7e]))[0])).toBe(true);
  });

  test("erf is accurate on both sides of where its two formulas meet", () => {
    const known: [number, number][] = [
      [0, 0],
      [0.1, 0.1124629160182849],
      [0.5, 0.5204998778130465],
      [1, 0.8427007929497149],
      [2, 0.9953222650189527],
      [2.4999, 0.9995928300996666],
      [2.5, 0.999593047982555],
      [3, 0.9999779095030014],
      [4, 0.9999999845827421],
    ];
    for (const [x, y] of known) {
      expect(Math.abs(erf(x) - y)).toBeLessThan(1e-13);
      expect(Math.abs(erf(-x) + y)).toBeLessThan(1e-13);
    }
  });

  test("hex rows round-trip and use the repo's form", () => {
    const bits = simd.decode(fixture.keyframes[10].z);
    const rows = hexRows(bits);
    expect(rows).toEqual(fixture.keyframes[10].hex);
    expect(Array.from(bitsFromHex(rows))).toEqual(Array.from(bits));
  });
});

const names = simd.expressionNames;

describe("timeline", () => {
  test("rows parse to mixtures, with defaults, comments and gaze", () => {
    const rows = parseTimeline(
      "# a comment\nhappy, 0.5, 2\n\nthinking:2 + worried:1, 0.8, 1.5  # trailing\nsad\nsmug, , 3, -0.5, 0.25\n",
      names,
    );
    expect(rows).toEqual([
      { weights: { happy: 1 }, intensity: 0.5, duration: 2000, gaze: null, line: 2 },
      { weights: { thinking: 2, worried: 1 }, intensity: 0.8, duration: 1500, gaze: null, line: 4 },
      { weights: { sad: 1 }, intensity: 1, duration: 1000, gaze: null, line: 5 },
      { weights: { smug: 1 }, intensity: 1, duration: 3000, gaze: [-0.5, 0.25], line: 6 },
    ]);
  });

  test("mistakes are refused with the line they are on", () => {
    expect(() => parseTimeline("happy, 1, 1\nhapy, 1, 1", names)).toThrow(/line 2: unknown expression "hapy"/);
    expect(() => parseTimeline("happy, 2, 1", names)).toThrow(/line 1: intensity/);
    expect(() => parseTimeline("happy, 1, 0", names)).toThrow(/line 1: seconds/);
    expect(() => parseTimeline("happy, 1, x", names)).toThrow(/line 1: seconds/);
    expect(() => parseTimeline("happy:-1, 1, 1", names)).toThrow(/line 1: bad weight/);
    expect(() => parseTimeline("happy, 1, 1, 0.5", names)).toThrow(/line 1: expected/);
  });
});

describe("player", () => {
  const still = () => new FacePlayer(simd, { blink: false, idle: false });
  /** A small seeded generator, so runs with self-motion repeat. */
  const seeded = (seed: number) => () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const drawn = (knobs: Float32Array) => Array.from(simd.decode(simd.latentFor(knobs)));

  test("easing and the blink curve start and end at rest", () => {
    expect([ease(-1), ease(0), ease(0.5), ease(1), ease(2)]).toEqual([0, 0, 0.5, 1, 1]);
    expect(blinkAmount(0)).toBe(0);
    expect(blinkAmount(BLINK.close + 1)).toBe(1);
    expect(blinkAmount(BLINK_MS)).toBe(0);
  });

  test("starts neutral, and settles on exactly the face the mixture names", () => {
    const p = still();
    expect(Array.from(p.frame(0))).toEqual(drawn(simd.knobsFor({})));
    p.setExpression({ happy: 2, surprised: 1 }, 0.8, { duration: 300 });
    p.frame(150);
    const want = simd.knobsFor({ happy: 2, surprised: 1 }, 0.8);
    // Half way in time is half way in knob space: a true half-strength face.
    for (let i = 0; i < want.length; i++) {
      expect(p.knobs[i]).toBeCloseTo((simd.neutral[i] + want[i]) / 2, 5);
    }
    expect(Array.from(p.frame(300))).toEqual(drawn(want));
    expect(p.changed).toBe(true);
    p.frame(316);
    expect(p.changed).toBe(false);
  });

  test("a new target mid-transition starts from where the face is, without a jump", () => {
    const p = still();
    p.frame(0);
    p.setExpression({ angry: 1 }, 1, { duration: 400 });
    p.frame(200);
    const before = Float32Array.from(p.knobs);
    p.setExpression({ happy: 1 }, 1, { duration: 400 });
    p.frame(200);
    expect(Array.from(p.knobs)).toEqual(Array.from(before));
  });

  test("a blink shuts open eyes and then leaves the face exactly as it was", () => {
    const p = new FacePlayer(simd, { blink: true, idle: false, random: seeded(1) });
    p.setExpression({ happy: 1 }, 1, { duration: 0 });
    const open = Array.from(p.frame(1000));
    const [l, r] = ["eye_open_l", "eye_open_r"].map((n) => simd.knobNames.indexOf(n));
    p.blinkNow();
    const shut = Array.from(p.frame(1000 + BLINK.close + 10));
    expect(p.knobs[l]).toBe(0);
    expect(p.knobs[r]).toBe(0);
    expect(shut).not.toEqual(open);
    expect(Array.from(p.frame(1000 + BLINK_MS + 1))).toEqual(open);
  });

  test("eyes that are already shut do not blink", () => {
    const p = new FacePlayer(simd, { blink: true, idle: false, random: seeded(1) });
    p.setExpression({ laughing: 1 }, 1, { duration: 0 });
    const before = Array.from(p.frame(1000));
    p.blinkNow();
    expect(Array.from(p.frame(1000 + BLINK.close + 10))).toEqual(before);
  });

  test("blinks arrive on their own every few seconds", () => {
    const p = new FacePlayer(simd, { blink: true, idle: false, random: seeded(4) });
    const l = simd.knobNames.indexOf("eye_open_l");
    let blinks = 0;
    let wasShut = false;
    for (let t = 0; t < 60_000; t += 16) {
      p.frame(t);
      const isShut = p.knobs[l] < 0.1;
      if (isShut && !wasShut) blinks++;
      wasShut = isShut;
    }
    expect(blinks).toBeGreaterThanOrEqual(8);
    expect(blinks).toBeLessThanOrEqual(30);
  });

  test("idle glances move the eyes, come back, and leave a given gaze alone", () => {
    const gx = simd.knobNames.indexOf("gaze_x");
    const p = new FacePlayer(simd, { blink: false, idle: true, random: seeded(7) });
    const seen = new Set<number>();
    for (let t = 0; t < 30_000; t += 16) {
      p.frame(t);
      seen.add(Math.round(p.knobs[gx] * 100));
    }
    expect(seen.size).toBeGreaterThan(5);
    expect(seen.has(0)).toBe(true);
    expect(Math.max(...seen)).toBeLessThanOrEqual(45);

    const held = new FacePlayer(simd, { blink: false, idle: true, random: seeded(7) });
    held.setExpression({ thinking: 1 }, 1, { gaze: [0.5, -0.5], duration: 0 });
    for (let t = 0; t < 10_000; t += 16) {
      held.frame(t);
      expect(held.knobs[gx]).toBe(0.5);
    }
  });

  test("a latent target is shown exactly, and still blinks", () => {
    const sent = Float32Array.from(fixture.keyframes[4].z); // happy at full intensity
    const p = new FacePlayer(simd, { blink: true, idle: false, random: seeded(2) });
    p.frame(0);
    p.setLatent(sent, { duration: 200 });
    const rest = Array.from(p.frame(1000));
    expect(Array.from(p.latent)).toEqual(Array.from(sent));
    expect(wrongPixels(Uint8Array.from(rest), fixture.keyframes[4].hex)).toBe(0);
    p.blinkNow();
    const shut = Array.from(p.frame(1000 + BLINK.close + 10));
    expect(shut).not.toEqual(rest);
    expect(Array.from(p.frame(1000 + BLINK_MS + 1))).toEqual(rest);
  });

  test("a timeline plays its rows for their durations, then stops or loops", () => {
    const rows = parseTimeline("happy, 1, 1\nsad, 0.5, 0.5\nneutral, 0, 0.25", names);
    const p = still();
    const entered: number[] = [];
    let ended = 0;
    p.onrow = (_row, i) => entered.push(i);
    p.onend = () => ended++;
    p.frame(0);
    p.play(rows);
    expect(entered).toEqual([0]);
    expect(Array.from(p.frame(999))).toEqual(drawn(simd.knobsFor({ happy: 1 }, 1)));
    p.frame(1001);
    expect(entered).toEqual([0, 1]);
    expect(Array.from(p.frame(1499))).toEqual(drawn(simd.knobsFor({ sad: 1 }, 0.5)));
    p.frame(1600);
    expect(entered).toEqual([0, 1, 2]);
    expect(p.playing).toBe(true);
    p.frame(1751);
    expect(p.playing).toBe(false);
    expect(ended).toBe(1);

    const looping = still();
    const seen: number[] = [];
    looping.onrow = (_row, i) => seen.push(i);
    looping.frame(0);
    looping.play(rows, { loop: true });
    looping.frame(4000); // one late frame crosses several rows and lands in the right one
    expect(looping.playing).toBe(true);
    expect(seen).toEqual([0, 1, 2, 0, 1, 2, 0]);
  });
});
