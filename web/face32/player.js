/**
 * The player: everything about a live face that is not the model's business.
 *
 * Whatever drives the face says only what it should express -- a mixture and an
 * intensity, or 16 numbers -- and says it rarely, perhaps once a token. The
 * player turns that into something that looks alive at 60 frames a second:
 *
 *   easing   targets are approached over a few hundred milliseconds, along a
 *            straight line in knob space (where "half way there" is a real
 *            half-intensity face) rather than in the latent (where it is not)
 *   blinks   every few seconds, sometimes twice, never on eyes already shut
 *   idle     small glances, so a face holding one expression is not a still
 *
 * None of this is learned, and none of it should be: a model that had to emit
 * its own blinks would spend capacity on a clock.
 *
 * A target given as a latent keeps its exact pixels. The readout guesses the
 * knobs behind it; blinks and glances are applied to that guess; and whatever
 * the guess got wrong is carried along as a residual in latent space, so with
 * no overlay active the face shown is precisely the latent that was sent.
 *
 * The clock is always passed in (milliseconds), so the same code runs under
 * requestAnimationFrame and, deterministically, under test.
 */
import { PIXELS, SIZE } from "./decoder.js";

/** Smoothstep: starts and ends at rest. */
export function ease(t) {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return t * t * (3 - 2 * t);
}

/** How shut the eyes are, 0..1, at `ms` into a blink: quick down, a beat, slower up. */
export const BLINK = { close: 70, hold: 40, open: 110 };
export const BLINK_MS = BLINK.close + BLINK.hold + BLINK.open;
export function blinkAmount(ms) {
  if (ms <= 0 || ms >= BLINK_MS) return 0;
  if (ms < BLINK.close) return ease(ms / BLINK.close);
  if (ms < BLINK.close + BLINK.hold) return 1;
  return 1 - ease((ms - BLINK.close - BLINK.hold) / BLINK.open);
}

/** Eyes below this are drawn shut already, and a shut eye does not blink. */
const EYES_OPEN = 0.35;

/**
 * Parse a typed timeline: one row a line,
 *
 *     expression, intensity, seconds[, gaze x, gaze y]
 *
 * `expression` is a name or a mixture -- `happy`, `happy + surprised`,
 * `thinking:2 + worried:1`. Intensity defaults to 1 and seconds to 1. Blank
 * lines and anything after `#` are ignored. Throws an Error naming the line on
 * anything it cannot read.
 */
export function parseTimeline(text, names) {
  const known = new Set(names);
  const rows = [];
  text.split("\n").forEach((raw, index) => {
    const line = raw.replace(/#.*/, "").trim();
    if (!line) return;
    const fail = (why) => {
      throw new Error(`line ${index + 1}: ${why}`);
    };
    const cells = line.split(",").map((c) => c.trim());
    if (cells.length > 5 || cells.length === 4) fail("expected: expression, intensity, seconds[, gaze x, gaze y]");
    const weights = {};
    for (const part of cells[0].split("+")) {
      const [name, w = "1"] = part.split(":").map((s) => s.trim());
      if (!known.has(name)) fail(`unknown expression "${name}"`);
      const value = Number(w);
      if (w === "" || !Number.isFinite(value) || value < 0) fail(`bad weight "${w}" for ${name}`);
      weights[name] = (weights[name] ?? 0) + value;
    }
    const number = (cell, fallback, what, lo, hi) => {
      if (cell === undefined || cell === "") return fallback;
      const v = Number(cell);
      if (!Number.isFinite(v) || v < lo || v > hi) fail(`${what} must be ${lo}..${hi}, got "${cell}"`);
      return v;
    };
    const intensity = number(cells[1], 1, "intensity", 0, 1.25);
    const seconds = number(cells[2], 1, "seconds", 0.05, 600);
    const gaze = cells.length === 5
      ? [number(cells[3], 0, "gaze x", -1, 1), number(cells[4], 0, "gaze y", -1, 1)]
      : null;
    rows.push({ weights, intensity, duration: seconds * 1000, gaze, line: index + 1 });
  });
  return rows;
}

export class FacePlayer {
  /**
   * @param face  a Face32 from decoder.js
   * @param opts  transition  default ms to ease into a new target (280)
   *              blink, idle  turn the two kinds of self-motion on or off
   *              random       a () => 0..1 source, for reproducible tests
   */
  constructor(face, { transition = 280, blink = true, idle = true, random = Math.random } = {}) {
    this.face = face;
    this.transition = transition;
    this.blink = blink;
    this.idle = idle;
    this.random = random;

    const K = face.knobCount;
    const L = face.latentSize;
    const ix = (n) => face.knobNames.indexOf(n);
    this._ix = {
      openL: ix("eye_open_l"),
      openR: ix("eye_open_r"),
      curve: ix("closed_curve"),
      gazeX: ix("gaze_x"),
      gazeY: ix("gaze_y"),
    };

    // The face is always knobs plus a latent residual; a transition eases both.
    this._k0 = Float32Array.from(face.neutral);
    this._k1 = Float32Array.from(face.neutral);
    this._r0 = new Float32Array(L);
    this._r1 = new Float32Array(L);
    this._start = 0;
    this._span = 0;
    this._gazeHeld = false; // the target fixed the gaze, so idle glances stay out of it

    this._k = new Float32Array(K); // scratch: knobs this frame
    this._z = new Float32Array(L); // scratch: residual this frame
    this._m = new Float32Array(L); // scratch: mapper output
    this._sent = null; // the latent target, when the target was a latent
    this.latent = new Float32Array(L); // what was last drawn: the wire format
    this.knobs = new Float32Array(K); // the knobs behind it, overlays included
    this.bits = new Uint8Array(PIXELS);
    this.changed = false; // did the last frame() change any pixel
    this._drawn = false;

    this.now = 0;
    this._blinkAt = null; // start time of the blink in progress or next due
    this._glance = { x0: 0, y0: 0, x1: 0, y1: 0, start: 0, next: null };
    this._rows = null;
    this._row = -1;
    this._rowEnd = 0;
    this._loop = false;
    this.playing = false;
    this.onrow = null; // (row, index) when a timeline row starts
    this.onend = null; // when a timeline finishes without looping
  }

  // -- targets ---------------------------------------------------------------

  /** Ease to a mixture: weights as { name: weight }, intensity 0..1(.25), optional gaze [x, y]. */
  setExpression(weights, intensity = 1, { gaze = null, duration = this.transition } = {}) {
    const k = this.face.knobsFor(weights, intensity, gaze);
    this._retarget(k, null, duration, gaze !== null);
  }

  /** Ease to a raw knob vector (26 numbers in their natural ranges). */
  setKnobs(knobs, { duration = this.transition, holdGaze = false } = {}) {
    this._retarget(this.face.clipKnobs(Float32Array.from(knobs)), null, duration, holdGaze);
  }

  /**
   * Ease to a latent -- what arrives when a server does the mixing. Once the
   * transition is over and no blink or glance is active, the face drawn is
   * exactly decode(z).
   */
  setLatent(z, { duration = this.transition } = {}) {
    const face = this.face;
    const k = face.clipKnobs(face.knobsOf(z));
    const base = face.latentFor(k, this._m);
    const r = new Float32Array(face.latentSize);
    for (let i = 0; i < r.length; i++) r[i] = z[i] - base[i];
    this._retarget(k, r, duration, false);
    this._sent = Float32Array.from(z);
  }

  _retarget(k, r, duration, holdGaze) {
    const t = this._progress(this.now);
    for (let i = 0; i < this._k0.length; i++) this._k0[i] += (this._k1[i] - this._k0[i]) * t;
    for (let i = 0; i < this._r0.length; i++) this._r0[i] += (this._r1[i] - this._r0[i]) * t;
    this._k1.set(k);
    if (r) this._r1.set(r);
    else this._r1.fill(0);
    this._sent = null;
    this._start = this.now;
    this._span = Math.max(0, duration);
    this._gazeHeld = holdGaze;
  }

  _progress(now) {
    return this._span > 0 ? ease((now - this._start) / this._span) : 1;
  }

  // -- timeline ----------------------------------------------------------------

  /** Play rows from parseTimeline (or built by hand). Each row is held for its duration. */
  play(rows, { loop = false } = {}) {
    if (!rows.length) return;
    this._rows = rows;
    this._loop = loop;
    this.playing = true;
    this._enter(0, this.now);
  }

  stop() {
    this.playing = false;
    this._rows = null;
  }

  _enter(index, at) {
    const row = this._rows[index];
    this._row = index;
    this._rowEnd = at + row.duration;
    const saved = this.now;
    this.now = at; // a row starts when the last one ended, not when a frame noticed
    this.setExpression(row.weights, row.intensity, {
      gaze: row.gaze ?? null,
      duration: Math.min(row.transition ?? this.transition, row.duration),
    });
    this.now = saved;
    this.onrow?.(row, index);
  }

  _advance(now) {
    while (this.playing && now >= this._rowEnd) {
      let next = this._row + 1;
      if (next >= this._rows.length) {
        if (!this._loop) {
          this.stop();
          this.onend?.();
          return;
        }
        next = 0;
      }
      this._enter(next, this._rowEnd);
    }
  }

  // -- self-motion ---------------------------------------------------------------

  _between(lo, hi) {
    return lo + (hi - lo) * this.random();
  }

  /** Force a blink now (it still will not show on eyes that are shut). */
  blinkNow() {
    this._blinkAt = this.now;
  }

  _blink(now) {
    if (!this.blink) {
      this._blinkAt = null;
      return 0;
    }
    if (this._blinkAt === null) this._blinkAt = now + this._between(1500, 4500);
    if (now >= this._blinkAt + BLINK_MS) {
      // Now and then two in a row, the way people do.
      this._blinkAt = this.random() < 0.15 ? now + 90 : now + this._between(2500, 6500);
    }
    return blinkAmount(now - this._blinkAt);
  }

  _glanceAt(now, out) {
    const g = this._glance;
    if (!this.idle) {
      g.next = null;
      g.x0 = g.y0 = g.x1 = g.y1 = 0;
      out[0] = out[1] = 0;
      return;
    }
    if (g.next === null) g.next = now + this._between(800, 2500);
    const t = ease((now - g.start) / 160);
    if (now >= g.next) {
      g.x0 += (g.x1 - g.x0) * t;
      g.y0 += (g.y1 - g.y0) * t;
      // Mostly back to centre: a face that looks away should usually look back.
      const away = this.random() < 0.55;
      g.x1 = away ? this._between(-0.45, 0.45) : 0;
      g.y1 = away ? this._between(-0.3, 0.3) : 0;
      g.start = now;
      g.next = now + this._between(900, 3200);
      out[0] = g.x0;
      out[1] = g.y0;
      return;
    }
    out[0] = g.x0 + (g.x1 - g.x0) * t;
    out[1] = g.y0 + (g.y1 - g.y0) * t;
  }

  // -- a frame ---------------------------------------------------------------------

  /**
   * Advance to `now` (ms) and return the face as 1,024 bytes of 0/1. The array
   * is reused; `changed` says whether any pixel differs from the previous frame.
   */
  frame(now) {
    this.now = now;
    this._advance(now);

    const face = this.face;
    const ix = this._ix;
    const k = this._k;
    const t = this._progress(now);
    for (let i = 0; i < k.length; i++) k[i] = this._k0[i] + (this._k1[i] - this._k0[i]) * t;

    const shut = this._blink(now);
    const eyesOpen = k[ix.openL] > EYES_OPEN || k[ix.openR] > EYES_OPEN;
    const glance = [0, 0];
    this._glanceAt(now, glance);

    let overlaid = false;
    if (!this._gazeHeld && (glance[0] !== 0 || glance[1] !== 0)) {
      k[ix.gazeX] += glance[0];
      k[ix.gazeY] += glance[1];
      overlaid = true;
    }

    // z = mapper(knobs with overlays) + residual. For a latent target the
    // residual is (sent latent - mapper(its knobs)), so this is the sent latent
    // moved by exactly what the overlays change.
    for (let i = 0; i < this._r0.length; i++) {
      this._z[i] = this._r0[i] + (this._r1[i] - this._r0[i]) * t;
    }
    const z = this.latent;

    if (shut > 0 && eyesOpen) {
      overlaid = true;
      // Only a face with both eyes open gets the blink's own lid line; a wink keeps its arc.
      if (k[ix.openL] > EYES_OPEN && k[ix.openR] > EYES_OPEN) {
        k[ix.curve] += (-0.2 - k[ix.curve]) * shut;
      }
      k[ix.openL] *= 1 - shut;
      k[ix.openR] *= 1 - shut;
    }
    face.clipKnobs(k);
    this.knobs.set(k);

    // At rest on a latent target, show that latent itself rather than its
    // reconstruction from knobs + residual, which can differ in the last bit.
    const exact = this._sent !== null && t >= 1 && !overlaid;
    const mapped = exact ? this._sent : face.latentFor(k, this._m);
    let moved = !this._drawn;
    for (let i = 0; i < z.length; i++) {
      const v = exact ? mapped[i] : Math.fround(mapped[i] + this._z[i]);
      if (v !== z[i]) moved = true;
      z[i] = v;
    }

    this.changed = false;
    if (moved) {
      const fresh = face.decode(z);
      for (let i = 0; i < PIXELS; i++) {
        if (fresh[i] !== this.bits[i]) {
          this.bits.set(fresh);
          this.changed = true;
          break;
        }
      }
      if (!this._drawn) this.changed = true;
      this._drawn = true;
    }
    return this.bits;
  }
}

/**
 * Run a player on a canvas with requestAnimationFrame. The canvas is sized so
 * that each face pixel covers a whole number of device pixels, whatever the
 * display's pixel ratio: `scale` is the size asked for in CSS pixels per face
 * pixel, and the nearest size that divides evenly is what is used.
 *
 * Returns a function that stops it.
 */
export function mount(player, canvas, { scale = 8, on = "#000", off = "#fff", onframe = /** @type {((player: FacePlayer, now: number) => void) | null} */ (null) } = {}) {
  const ctx = canvas.getContext("2d");
  const small = document.createElement("canvas");
  small.width = small.height = SIZE;
  const sctx = small.getContext("2d");
  const image = sctx.createImageData(SIZE, SIZE);
  // Any CSS colour -> [r, g, b], by letting a scratch canvas parse it.
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const rgb = (css) => {
    probe.fillStyle = css;
    probe.fillRect(0, 0, 1, 1);
    return probe.getImageData(0, 0, 1, 1).data;
  };
  let ink = rgb(on);
  let paper = rgb(off);
  let ratio = 0;

  const fit = () => {
    ratio = window.devicePixelRatio || 1;
    const device = Math.max(1, Math.round(scale * ratio)); // device pixels per face pixel
    canvas.width = canvas.height = SIZE * device;
    canvas.style.width = canvas.style.height = `${(SIZE * device) / ratio}px`;
    ctx.imageSmoothingEnabled = false;
  };

  const paint = (bits) => {
    const d = image.data;
    for (let i = 0; i < PIXELS; i++) {
      const c = bits[i] ? ink : paper;
      d[4 * i] = c[0];
      d[4 * i + 1] = c[1];
      d[4 * i + 2] = c[2];
      d[4 * i + 3] = 255;
    }
    sctx.putImageData(image, 0, 0);
    ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  };

  let handle = 0;
  let stopped = false;
  let repaint = true;
  const tick = (now) => {
    if (stopped) return;
    if ((window.devicePixelRatio || 1) !== ratio) {
      fit();
      repaint = true;
    }
    const bits = player.frame(now);
    if (player.changed || repaint) paint(bits);
    repaint = false;
    onframe?.(player, now);
    handle = requestAnimationFrame(tick);
  };
  handle = requestAnimationFrame(tick);

  return {
    stop() {
      stopped = true;
      cancelAnimationFrame(handle);
    },
    /** Change the colours (CSS colour strings) and repaint. */
    colours(nextOn, nextOff) {
      ink = rgb(nextOn);
      paper = rgb(nextOff);
      repaint = true;
    },
  };
}
