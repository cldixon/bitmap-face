/**
 * The committed tracks (python -m bitmap_face.express.demo) against the browser runtime.
 *
 * track.html hands each token's knobs to FacePlayer.setKnobs. This does the
 * same without a browser and checks the two things the page relies on: the
 * player settles on the face those knobs name, and the latent Python wrote for
 * the frame is the one the JS mapper makes of the same knobs.
 *
 *   bun test web/face32
 */
import { expect, test } from "bun:test";
import { join } from "node:path";
import { Face32, PIXELS } from "./decoder.js";
import { FacePlayer } from "./player.js";

const DATA = join(import.meta.dir, "..", "..", "data", "face32");
const TRACKS = join(import.meta.dir, "tracks");
const face = await Face32.create(
  await Bun.file(join(DATA, "decoder.json")).json(),
  await Bun.file(join(DATA, "decoder.bin")).arrayBuffer(),
);
const names: string[] = await Bun.file(join(TRACKS, "index.json")).json();

test("there is at least one committed track", () => {
  expect(names.length).toBeGreaterThan(0);
});

for (const name of names) {
  const track = await Bun.file(join(TRACKS, `${name}.json`)).json();

  test(`${name}: one frame per token, knobs the decoder accepts`, () => {
    expect(track.kind).toBe("face32-track");
    expect(track.frames.length).toBe(track.tokens.length);
    for (const f of track.frames) {
      expect(f.knobs.length).toBe(face.knobCount);
      expect(f.latent.length).toBe(face.latentSize);
      const clipped = face.clipKnobs(Float32Array.from(f.knobs));
      for (let i = 0; i < clipped.length; i++) expect(Math.abs(clipped[i] - f.knobs[i])).toBeLessThan(1e-4);
    }
    const end = track.tokens[track.tokens.length - 1].end;
    expect(end).toBeLessThanOrEqual(track.text.length);
  });

  test(`${name}: Python's latents are the JS mapper's, and draw the same faces`, () => {
    let worst = 0;
    let pixels = 0;
    for (const f of track.frames) {
      const z = face.latentFor(Float32Array.from(f.knobs));
      for (let i = 0; i < z.length; i++) worst = Math.max(worst, Math.abs(z[i] - f.latent[i]));
      const mine = Uint8Array.from(face.decode(z));
      const theirs = face.decode(Float32Array.from(f.latent));
      for (let i = 0; i < PIXELS; i++) if (mine[i] !== theirs[i]) pixels++;
    }
    console.log(`  ${name}: worst latent difference ${worst.toExponential(2)}, ${pixels} pixels differ over ${track.frames.length} frames`);
    expect(worst).toBeLessThan(5e-3); // float16 mapper weights, 4-decimal JSON
    expect(pixels).toBeLessThanOrEqual(track.frames.length); // under a pixel a frame
  });

  test(`${name}: played a token at a time, the player lands on each token's face`, () => {
    const player = new FacePlayer(face, { idle: false, blink: false });
    const ms = track.ms_per_token ?? 220;
    let now = 0;
    player.frame(now);
    for (const f of track.frames) {
      player.setKnobs(f.knobs, { duration: ms, holdGaze: true });
      let bits = player.frame(now);
      for (let step = 0; step < 20; step++) bits = player.frame((now += ms / 10));
      const want = face.decode(face.latentFor(Float32Array.from(f.knobs)));
      let wrong = 0;
      for (let i = 0; i < PIXELS; i++) if (bits[i] !== want[i]) wrong++;
      expect(wrong).toBe(0);
    }
  });
}
