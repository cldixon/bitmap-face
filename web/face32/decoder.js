/**
 * The face decoder, in the browser: 16 numbers in, 32 x 32 bits out.
 *
 * No dependencies and no build step. `bitmap_face/face32/export_web.py` writes
 * the two files this reads:
 *
 *   decoder.json   layout of the weights, the knobs->latent mapper, the
 *                  latent->knobs readout, and every named expression
 *   decoder.bin    the decoder's weights as float16
 *
 * The path a face takes is the one in bitmap_face/face32/targets.py, mirrored
 * here on purpose (as web/bitmap.js mirrors bitmap.py):
 *
 *   weights, intensity --knobsFor--> 26 knobs --latentFor--> 16 numbers --decode--> bits
 *
 * The latent is the wire format. A server can run the first two steps and send
 * 16 numbers a frame, or send a mixture and let this do all three.
 *
 * Two implementations of the arithmetic live here. The WebAssembly SIMD kernel
 * (kernel.wat) is used when the engine has it; the plain-JS loops below are the
 * fallback and the reference. They perform the same float32 operations in the
 * same order -- that is what every Math.fround is for -- so they produce
 * identical bits, and a face never depends on which one drew it.
 */
import { KERNEL_WASM } from "./kernel.wasm.js";

export const SIZE = 32;
export const PIXELS = SIZE * SIZE;

const fround = Math.fround;

// -- float16 and base64 ------------------------------------------------------

/** Little-endian float16 bytes -> Float32Array. */
export function halfToFloat32(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const n = u8.length >> 1;
  const out = new Float32Array(n);
  const bits = new Uint32Array(out.buffer);
  for (let i = 0; i < n; i++) {
    const h = u8[2 * i] | (u8[2 * i + 1] << 8);
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    let man = h & 0x3ff;
    if (exp === 0) {
      if (man === 0) {
        bits[i] = sign;
      } else {
        // Subnormal: shift the mantissa up until its leading bit is the implicit one.
        let e = -1;
        do {
          e++;
          man <<= 1;
        } while ((man & 0x400) === 0);
        bits[i] = sign | ((112 - e) << 23) | ((man & 0x3ff) << 13);
      }
    } else if (exp === 31) {
      bits[i] = sign | 0x7f800000 | (man << 13);
    } else {
      bits[i] = sign | ((exp + 112) << 23) | (man << 13);
    }
  }
  return out;
}

function base64Bytes(s) {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// -- GELU ----------------------------------------------------------------------

/** erf to about 1e-15: the series near zero, the continued fraction for erfc beyond. */
export function erf(x) {
  const a = Math.abs(x);
  if (a < 2.5) {
    let term = a;
    let sum = a;
    for (let n = 1; n < 80; n++) {
      term *= -(a * a) / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return Math.sign(x) * 1.1283791670955126 * sum;
  }
  let f = 0;
  for (let k = 60; k >= 1; k--) f = (k / 2) / (a + f);
  const erfc = Math.exp(-a * a) / ((a + f) * 1.772453850905516);
  return Math.sign(x) * (1 - erfc);
}

const LUT_LO = -8;
const LUT_SCALE = 1024;
// One entry past each end of [-8, 8]: float32 rounding can carry x just under 8 to index 16384.
const LUT_LEN = 16 * LUT_SCALE + 2;

function geluTable() {
  const t = new Float32Array(LUT_LEN);
  for (let i = 0; i < LUT_LEN; i++) {
    const x = LUT_LO + i / LUT_SCALE;
    t[i] = 0.5 * x * (1 + erf(x * Math.SQRT1_2));
  }
  return t;
}

// -- the four routines, in plain JS ---------------------------------------------
// Offsets here are float32 indices into M; kernel.wat takes the same arguments
// as byte offsets.

/** out[0..m) += sum over i < n of x[i] * w[i*m .. i*m+m) */
function affine(M, x, n, w, out, m) {
  for (let i = 0; i < n; i++) {
    const xv = M[x + i];
    const wp = w + i * m;
    for (let o = 0; o < m; o++) M[out + o] = fround(M[out + o] + fround(xv * M[wp + o]));
  }
}

/** Transposed convolution, kernel 4, stride 2, padding 1: h x h x ic -> 2h x 2h x oc. */
function up(M, inp, h, ic, w, b, out, oc) {
  const h2 = 2 * h;
  const tap = ic * oc;
  let op = out;
  for (let oy = 0; oy < h2; oy++) {
    for (let ox = 0; ox < h2; ox++) {
      for (let j = 0; j < oc; j++) M[op + j] = M[b + j];
      for (let ky = 0; ky < 4; ky++) {
        const ty = oy + 1 - ky;
        if (ty & 1) continue;
        const iy = ty >> 1;
        if (iy < 0 || iy >= h) continue;
        for (let kx = 0; kx < 4; kx++) {
          const tx = ox + 1 - kx;
          if (tx & 1) continue;
          const ix = tx >> 1;
          if (ix < 0 || ix >= h) continue;
          affine(M, inp + (iy * h + ix) * ic, ic, w + (ky * 4 + kx) * tap, op, oc);
        }
      }
      op += oc;
    }
  }
}

/** 3 x 3 convolution, padding 1, one output channel: h x h x ic -> h x h. */
function conv3(M, inp, h, ic, w, bias, out) {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < h; x++) {
      // Four running sums, one per SIMD lane, so the order of additions matches kernel.wat.
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      for (let ky = 0; ky < 3; ky++) {
        const sy = y + ky - 1;
        if (sy < 0 || sy >= h) continue;
        for (let kx = 0; kx < 3; kx++) {
          const sx = x + kx - 1;
          if (sx < 0 || sx >= h) continue;
          const ip = inp + (sy * h + sx) * ic;
          const wp = w + (ky * 3 + kx) * ic;
          for (let j = 0; j < ic; j += 4) {
            s0 = fround(s0 + fround(M[ip + j] * M[wp + j]));
            s1 = fround(s1 + fround(M[ip + j + 1] * M[wp + j + 1]));
            s2 = fround(s2 + fround(M[ip + j + 2] * M[wp + j + 2]));
            s3 = fround(s3 + fround(M[ip + j + 3] * M[wp + j + 3]));
          }
        }
      }
      M[out + y * h + x] = fround(bias + fround(fround(s0 + s1) + fround(s2 + s3)));
    }
  }
}

/** GELU in place, from the table. */
function gelu(M, p, n, lut) {
  for (let k = p; k < p + n; k++) {
    const x = M[k];
    if (x >= 8) continue;
    if (x <= -8) {
      M[k] = 0;
      continue;
    }
    const t = fround(fround(x + 8) * 1024);
    const i = t | 0;
    const a = M[lut + i];
    M[k] = fround(a + fround(fround(t - i) * fround(M[lut + i + 1] - a)));
  }
}

function jsKernel(M) {
  return {
    simd: false,
    affine: (x, n, w, out, m) => affine(M, x >> 2, n, w >> 2, out >> 2, m),
    up: (inp, h, ic, w, b, out, oc) => up(M, inp >> 2, h, ic, w >> 2, b >> 2, out >> 2, oc),
    conv3: (inp, h, ic, w, bias, out) => conv3(M, inp >> 2, h, ic, w >> 2, bias, out >> 2),
    gelu: (p, n, lut) => gelu(M, p >> 2, n, lut >> 2),
  };
}

async function wasmKernel(memory) {
  const { instance } = await WebAssembly.instantiate(base64Bytes(KERNEL_WASM), {
    env: { memory },
  });
  return { simd: true, ...instance.exports };
}

// -- the model -------------------------------------------------------------------

/** A stack of linear layers with GELU between them, small enough not to need the kernel. */
class Dense {
  constructor(layers, lut) {
    this.layers = layers.map((l) => ({
      n: l.in,
      m: l.out,
      w: halfToFloat32(base64Bytes(l.w)),
      b: halfToFloat32(base64Bytes(l.b)),
      out: new Float32Array(l.out),
    }));
    this.lut = lut;
  }

  /** x: array-like of layer-0 inputs. Returns the last layer's buffer (reused between calls). */
  run(x) {
    let cur = x;
    const last = this.layers.length - 1;
    for (let k = 0; k <= last; k++) {
      const { n, m, w, b, out } = this.layers[k];
      out.set(b);
      for (let i = 0; i < n; i++) {
        const xv = cur[i];
        const wp = i * m;
        for (let o = 0; o < m; o++) out[o] += xv * w[wp + o];
      }
      if (k < last) {
        const lut = this.lut;
        for (let o = 0; o < m; o++) {
          const v = out[o];
          if (v >= 8) continue;
          if (v <= -8) {
            out[o] = 0;
            continue;
          }
          const t = (v + 8) * 1024;
          const i = t | 0;
          out[o] = lut[i] + (t - i) * (lut[i + 1] - lut[i]);
        }
      }
      cur = out;
    }
    return cur;
  }
}

export class Face32 {
  /**
   * @param meta  the parsed decoder.json
   * @param bin   decoder.bin as an ArrayBuffer or Uint8Array
   * @param opts  { simd: false } forces the plain-JS loops
   */
  static async create(meta, bin, opts = {}) {
    const face = new Face32(meta, bin);
    await face._init(opts);
    return face;
  }

  /** Fetch decoder.json and decoder.bin from a directory URL and build the decoder. */
  static async load(base, opts = {}) {
    const dir = base.endsWith("/") ? base : `${base}/`;
    const meta = await (await fetch(`${dir}decoder.json`)).json();
    const bin = await (await fetch(`${dir}${meta.decoder.file}`)).arrayBuffer();
    return Face32.create(meta, bin, opts);
  }

  constructor(meta, bin) {
    if (meta.version !== 1) throw new Error(`decoder.json version ${meta.version} is not supported`);
    if (meta.size !== SIZE) throw new Error(`expected ${SIZE} x ${SIZE} faces, got ${meta.size}`);
    this.meta = meta;
    this.latentSize = meta.latent;
    this.knobNames = meta.knobs.names;
    this.knobCount = this.knobNames.length;
    this.signed = meta.knobs.signed;
    this.neutral = Float32Array.from(meta.knobs.neutral);
    this.expressions = meta.expressions;
    this.expressionNames = Object.keys(meta.expressions);
    this._weights = halfToFloat32(bin);
    const expected = meta.decoder.tensors.reduce((s, t) => s + t.length, 0);
    if (this._weights.length !== expected) {
      throw new Error(`decoder.bin holds ${this._weights.length} values, decoder.json describes ${expected}`);
    }
    this._lutTable = geluTable();
    this._mapper = new Dense(meta.mapper.layers, this._lutTable);
    this._readout = new Dense([meta.readout], this._lutTable);
    this._octaves = meta.mapper.octaves;
    this._steps = Boolean(meta.mapper.steps);
    this._knobs01 = new Float32Array(this.knobCount * (1 + (this._steps ? 1 : 0) + 2 * this._octaves));
    if (meta.mapper.layers[0].in !== this._knobs01.length) {
      throw new Error("decoder.json: the mapper's first layer does not fit its input");
    }
    this._bits = new Uint8Array(PIXELS);
  }

  async _init({ simd = true } = {}) {
    const { layers, tensors } = this.meta.decoder;
    // One block of float32: weights, the GELU table, then one buffer per layer's output.
    const sizes = layers.map((l) => (l.op === "linear" ? l.out : l.op === "up" ? 4 * l.size * l.size * l.out : l.size * l.size));
    const floats = this._weights.length + LUT_LEN + this.latentSize + sizes.reduce((a, b) => a + b, 0);
    const pages = Math.ceil((floats * 4 + 64) / 65536);

    let memory = null;
    let kernel = null;
    if (simd && typeof WebAssembly !== "undefined") {
      try {
        memory = new WebAssembly.Memory({ initial: pages });
        kernel = await wasmKernel(memory);
      } catch {
        // No SIMD (or no WebAssembly): the plain loops give the same answer, more slowly.
        memory = null;
      }
    }
    const M = new Float32Array(memory ? memory.buffer : new ArrayBuffer(pages * 65536));
    this._M = M;
    this._kernel = kernel ?? jsKernel(M);
    this.simd = this._kernel.simd;

    M.set(this._weights, 0);
    const at = Object.fromEntries(tensors.map((t) => [t.name, t.offset]));
    let p = this._weights.length;
    this._lut = p * 4;
    M.set(this._lutTable, p);
    p += LUT_LEN;
    this._z = p;
    p += this.latentSize;
    this._plan = layers.map((l, k) => {
      const step = { ...l, wp: at[l.w] * 4, bp: at[l.b] * 4, bi: at[l.b], outp: p * 4, n: sizes[k] };
      p += sizes[k];
      return step;
    });
    this._weights = null; // now lives in M
    const last = this._plan[this._plan.length - 1];
    this._logits = M.subarray(last.outp >> 2, (last.outp >> 2) + PIXELS);
  }

  /**
   * Latent -> the decoder's raw outputs, one per pixel, row 0 first. A pixel is
   * on where its value is above 0. The returned array is a view that the next
   * call overwrites.
   */
  logits(z) {
    const M = this._M;
    const K = this._kernel;
    for (let i = 0; i < this.latentSize; i++) M[this._z + i] = z[i];
    let inp = this._z * 4;
    for (const l of this._plan) {
      if (l.op === "linear") {
        M.copyWithin(l.outp >> 2, l.bi, l.bi + l.out);
        K.affine(inp, l.in, l.wp, l.outp, l.out);
        K.gelu(l.outp, l.n, this._lut);
      } else if (l.op === "up") {
        K.up(inp, l.size, l.in, l.wp, l.bp, l.outp, l.out);
        K.gelu(l.outp, l.n, this._lut);
      } else {
        K.conv3(inp, l.size, l.in, l.wp, M[l.bi], l.outp);
      }
      inp = l.outp;
    }
    return this._logits;
  }

  /**
   * Latent -> 1,024 bytes of 0/1, row 0 first. Pass `out` to keep the result;
   * otherwise the returned array is reused by the next call.
   */
  decode(z, out = this._bits) {
    const lg = this.logits(z);
    for (let i = 0; i < PIXELS; i++) out[i] = lg[i] > 0 ? 1 : 0;
    return out;
  }

  /**
   * Blend named expressions in knob space: the mirror of `knobs_for` in
   * targets.py. Only the proportions of `weights` matter; `intensity` is how far
   * from neutral toward the blend; `gaze` is [x, y] in -1..1 and overrides the
   * expression's own.
   */
  knobsFor(weights, intensity = 1, gaze = null, out = new Float32Array(this.knobCount)) {
    const n = this.knobCount;
    const blend = new Float64Array(n);
    let total = 0;
    for (const [name, raw] of Object.entries(weights)) {
      const w = Number(raw);
      if (!Number.isFinite(w) || w < 0) throw new RangeError(`weight for "${name}" must be a finite number >= 0`);
      if (w === 0) continue;
      const e = this.expressions[name];
      if (!e) throw new RangeError(`unknown expression "${name}"`);
      for (let i = 0; i < n; i++) blend[i] += w * e.knobs[i];
      total += w;
    }
    for (let i = 0; i < n; i++) {
      const base = this.neutral[i];
      const target = total > 0 ? blend[i] / total : base;
      out[i] = base + (target - base) * intensity;
    }
    if (gaze) {
      out[this.knobNames.indexOf("gaze_x")] = gaze[0];
      out[this.knobNames.indexOf("gaze_y")] = gaze[1];
    }
    return this.clipKnobs(out);
  }

  /** Clip a knob vector to its ranges, in place: -1..1 for signed knobs, 0..1 for the rest. */
  clipKnobs(knobs) {
    for (let i = 0; i < this.knobCount; i++) {
      const lo = this.signed[i] ? -1 : 0;
      knobs[i] = knobs[i] < lo ? lo : knobs[i] > 1 ? 1 : knobs[i];
    }
    return knobs;
  }

  /** 26 knobs -> 16-number latent, through the mapper (the mirror of Mapper in targets.py). */
  latentFor(knobs, out = new Float32Array(this.latentSize)) {
    // The mapper's input: each knob in 0..1, whether it is past 0.5 (the line the
    // renderer's switches flip at), then sin and cos of it at each octave.
    const x = this._knobs01;
    const n = this.knobCount;
    const first = this._steps ? 2 : 1;
    for (let i = 0; i < n; i++) {
      const lo = this.signed[i] ? -1 : 0;
      const v = knobs[i] < lo ? lo : knobs[i] > 1 ? 1 : knobs[i];
      const u = Math.fround(this.signed[i] ? (v + 1) / 2 : v);
      x[i] = u;
      if (this._steps) x[n + i] = u >= 0.5 ? 1 : 0;
      for (let k = 0; k < this._octaves; k++) {
        const a = u * Math.PI * 2 ** k;
        x[(first + 2 * k) * n + i] = Math.sin(a);
        x[(first + 2 * k + 1) * n + i] = Math.cos(a);
      }
    }
    out.set(this._mapper.run(x));
    return out;
  }

  /**
   * 16-number latent -> roughly the knobs behind it. This is the autoencoder's
   * linear readout: good enough to tell whether the eyes are open or where they
   * point, not good enough to redraw the face from.
   */
  knobsOf(z, out = new Float32Array(this.knobCount)) {
    const y = this._readout.run(z);
    for (let i = 0; i < this.knobCount; i++) {
      const s = 1 / (1 + Math.exp(-y[i]));
      out[i] = this.signed[i] ? 2 * s - 1 : s;
    }
    return out;
  }

  /** The encoder's latent for a named expression at full intensity. */
  anchorLatent(name) {
    const e = this.expressions[name];
    if (!e) throw new RangeError(`unknown expression "${name}"`);
    return Float32Array.from(e.latent);
  }
}

// -- bits <-> the hex rows the rest of the repo writes faces in -----------------

/** 1,024 bytes of 0/1 -> 32 strings of eight hex digits, leftmost pixel the high bit. */
export function hexRows(bits) {
  const rows = [];
  for (let y = 0; y < SIZE; y++) {
    let v = 0;
    for (let x = 0; x < SIZE; x++) v = v * 2 + bits[y * SIZE + x];
    rows.push(v.toString(16).toUpperCase().padStart(8, "0"));
  }
  return rows;
}

/** The inverse of hexRows. */
export function bitsFromHex(rows, out = new Uint8Array(PIXELS)) {
  for (let y = 0; y < SIZE; y++) {
    const v = parseInt(rows[y], 16);
    for (let x = 0; x < SIZE; x++) out[y * SIZE + x] = Math.floor(v / 2 ** (SIZE - 1 - x)) % 2;
  }
  return out;
}
