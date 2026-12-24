/**
 * The wide face decoder, in the browser: fifteen ids in 0..255 -> 32 x 32 bits.
 *
 * Mirrors `Decoder` in bitmap_face/wide/model.py, and reads the two files that
 * bitmap_face/wide/export_web.py writes. In order:
 *
 *   ids      --idsToLatent-->  60 numbers in -1..1
 *   numbers  --unpack------->  a description of the face, group by group
 *   description  --sheets--->  eleven small drawings, each with its own transparency
 *                --place---->  where each one goes
 *                           ->  laid down in order
 *
 * The numbers between two faces' ids are faces too. `glide` moves through them,
 * which is how a few tokens a second become smooth motion.
 *
 * The matrix products use the SIMD kernel of the face32 decoder where the engine
 * has it, and plain loops where it does not.
 */
import { erf } from "../face32/decoder.js";
import { KERNEL_WASM } from "../face32/kernel.wasm.js";

export const SIZE = 32;
export const PIXELS = SIZE * SIZE;

/** One face's ids -> ids.length * dims numbers in -1..1. */
export function idsToLatent(ids, { levels = 4, dims = 4 } = {}, out = new Float32Array(ids.length * dims)) {
  for (let c = 0; c < ids.length; c++) {
    let v = ids[c];
    for (let d = 0; d < dims; d++) {
      out[c * dims + d] = ((v % levels) / (levels - 1)) * 2 - 1;
      v = Math.floor(v / levels);
    }
  }
  return out;
}

/** The numbers at position `at` (in tokens, fractional) along a list of latents. */
export function glide(keys, at, out = new Float32Array(keys[0].length)) {
  const last = keys.length - 1;
  const p = Math.min(Math.max(at, 0), last);
  const k = Math.min(Math.floor(p), Math.max(last - 1, 0));
  const a = keys[k];
  const b = keys[Math.min(k + 1, last)];
  for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * (p - k);
  return out;
}

const LUT_LO = -8;
const LUT_SCALE = 1024;
const LUT_LEN = 16 * LUT_SCALE + 2;

function* linears(nets) {
  for (const net of nets) {
    for (const l of net) {
      if (l.op === "linear") yield l;
      if (l.op === "residual") yield* [l.up, l.down];
    }
  }
}

export class WideFace {
  /** @param meta parsed decoder.json  @param bin decoder.bin as an ArrayBuffer */
  static async create(meta, bin, { simd = true } = {}) {
    const face = new WideFace();
    face.meta = meta;
    face.codes = meta.groups.length;
    face.latentSize = face.codes * meta.dims;
    const nets = [...meta.unpack.nets, meta.place, ...meta.layers.map((l) => l.net)];
    const all = [...linears(nets)];
    const widest = Math.max(...all.map((l) => Math.max(l.in, l.out)));
    const floats = LUT_LEN + 3 * widest + all.reduce((s, l) => s + l.in * l.out, 0) + 20 * (all.length + 4);
    const pages = Math.ceil((floats * 4) / 65536) + 1;

    let kernel = null;
    let buffer = null;
    if (simd && typeof WebAssembly !== "undefined") {
      try {
        const memory = new WebAssembly.Memory({ initial: pages });
        const bytes = Uint8Array.from(atob(KERNEL_WASM), (c) => c.charCodeAt(0));
        kernel = (await WebAssembly.instantiate(bytes, { env: { memory } })).instance.exports;
        buffer = memory.buffer;
      } catch {
        kernel = null; // no SIMD: the loops below give the same face, more slowly
      }
    }
    face._load(new Float32Array(buffer ?? new ArrayBuffer(pages * 65536)), bin, all, widest, kernel);
    return face;
  }

  _load(M, bin, all, widest, kernel) {
    this._M = M;
    this._kernel = kernel;
    this.simd = kernel !== null;
    this._bin = bin;
    let p = 0;
    const take = (n) => {
      const at = p;
      p += ((n + 3) & ~3) + 16; // the kernel works in blocks of 16 and may run past the end
      return at;
    };
    this._lut = take(LUT_LEN);
    for (let i = 0; i < LUT_LEN; i++) {
      const x = LUT_LO + i / LUT_SCALE;
      M[this._lut + i] = 0.5 * x * (1 + erf(x * Math.SQRT1_2));
    }
    this._in = take(widest);
    this._mid = take(widest);
    this._out = take(widest);
    for (const l of all) {
      const q = new Int8Array(bin, l.w, l.in * l.out);
      const scale = new Float32Array(bin, l.scale, l.out);
      l.at = take(l.in * l.out);
      for (let i = 0, k = 0; i < l.in; i++) for (let o = 0; o < l.out; o++, k++) M[l.at + k] = q[k] * scale[o];
      l.bias = new Float32Array(bin, l.b, l.out);
    }
    const { unpack, layers, knobs, choices } = this.meta;
    this._loose = new Float32Array(unpack.back.length);
    this._about = new Float32Array(knobs + choices.reduce((a, b) => a + b, 0));
    this._places = new Float32Array(layers.reduce((s, l) => s + l.rows + l.cols, 0));
    this._canvas = new Float32Array(PIXELS);
    this._bits = new Uint8Array(PIXELS);
  }

  _affine(x, l, out) {
    const M = this._M;
    M.set(l.bias, out);
    if (this._kernel) {
      this._kernel.affine(x * 4, l.in, l.at * 4, out * 4, l.out);
      return;
    }
    for (let i = 0; i < l.in; i++) {
      const v = M[x + i];
      const w = l.at + i * l.out;
      for (let o = 0; o < l.out; o++) M[out + o] += v * M[w + o];
    }
  }

  _gelu(p, n) {
    if (this._kernel) {
      this._kernel.gelu(p * 4, n, this._lut * 4);
      return;
    }
    const M = this._M;
    for (let k = p; k < p + n; k++) {
      const x = M[k];
      if (x >= 8) continue;
      if (x <= -8) {
        M[k] = 0;
        continue;
      }
      const t = (x - LUT_LO) * LUT_SCALE;
      const i = t | 0;
      M[k] = M[this._lut + i] + (t - i) * (M[this._lut + i + 1] - M[this._lut + i]);
    }
  }

  _norm(from, l, to) {
    const M = this._M;
    const n = l.size;
    const w = new Float32Array(this._bin, l.w, n);
    const b = new Float32Array(this._bin, l.b, n);
    let mean = 0;
    for (let i = 0; i < n; i++) mean += M[from + i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (M[from + i] - mean) ** 2;
    const s = 1 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) M[to + i] = (M[from + i] - mean) * s * w[i] + b[i];
  }

  /** Run a network on the numbers already at `_in`; the answer is left at the returned offset. */
  _run(net) {
    const M = this._M;
    let x = this._in;
    let spare = this._out;
    for (const l of net) {
      if (l.op === "residual") {
        this._norm(x, l.norm, spare);
        this._affine(spare, l.up, this._mid);
        this._gelu(this._mid, l.up.out);
        this._affine(this._mid, l.down, spare);
        for (let i = 0; i < l.down.out; i++) M[x + i] += M[spare + i];
        continue;
      }
      if (l.op === "norm") this._norm(x, l, spare);
      else this._affine(x, l, spare);
      [x, spare] = [spare, x];
    }
    return x;
  }

  _describe(z) {
    const { unpack, knobs, choices } = this.meta;
    const M = this._M;
    let from = 0;
    let to = 0;
    for (const net of unpack.nets) {
      const n = net[0].in;
      for (let i = 0; i < n; i++) M[this._in + i] = z[from + i];
      from += n;
      const x = this._run(net);
      const m = net[net.length - 1].out;
      this._loose.set(M.subarray(x, x + m), to);
      to += m;
    }
    const about = this._about;
    unpack.back.forEach((k, i) => {
      about[i] = this._loose[k];
    });
    let at = knobs;
    for (const n of choices) {
      softmax(about, at, n);
      at += n;
    }
    return about;
  }

  /** Latent -> 1,024 bytes of 0/1, row 0 first. Pass `out` to keep the result. */
  decode(z, out = this._bits) {
    const { place, layers, paper } = this.meta;
    const M = this._M;
    const about = this._describe(z);
    for (let i = 0; i < about.length; i++) M[this._in + i] = about[i];
    const pl = this._run(place);
    this._places.set(M.subarray(pl, pl + this._places.length));
    const canvas = this._canvas.fill(paper);
    let at = 0;
    for (const l of layers) {
      l.heard.forEach((k, i) => {
        M[this._in + i] = about[k];
      });
      const sheet = this._run(l.net);
      softmax(this._places, at, l.rows);
      softmax(this._places, at + l.rows, l.cols);
      this._lay(canvas, sheet, l, at);
      at += l.rows + l.cols;
    }
    for (let i = 0; i < PIXELS; i++) out[i] = canvas[i] > 0 ? 1 : 0;
    return out;
  }

  /** Slide one sheet to its place and lay it over the canvas. */
  _lay(canvas, sheet, l, at) {
    const M = this._M;
    const { height: h, width: w, spill, rows, cols } = l;
    const area = h * w;
    // Slide along x first: canvas column c shows sheet column s with the weight of spot c - s + spill.
    const ink = new Float32Array(h * SIZE);
    const cover = new Float32Array(h * SIZE);
    for (let y = 0; y < h; y++) {
      for (let s = 0; s < w; s++) {
        const a = 1 / (1 + Math.exp(-M[sheet + area + y * w + s]));
        const k = a * M[sheet + y * w + s];
        for (let p = 0; p < cols; p++) {
          const c = p + s - spill;
          const v = this._places[at + rows + p];
          if (v < 1e-6 || c < 0 || c >= SIZE) continue;
          ink[y * SIZE + c] += v * k;
          cover[y * SIZE + c] += v * a;
        }
      }
    }
    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        let k = 0;
        let a = 0;
        for (let p = 0; p < rows; p++) {
          const y = r - p + spill;
          const v = this._places[at + p];
          if (v < 1e-6 || y < 0 || y >= h) continue;
          k += v * ink[y * SIZE + c];
          a += v * cover[y * SIZE + c];
        }
        canvas[r * SIZE + c] = canvas[r * SIZE + c] * (1 - a) + k;
      }
    }
  }

  /** One face's ids -> bits. */
  draw(ids, out) {
    return this.decode(idsToLatent(ids, this.meta), out);
  }
}

function softmax(a, at, n) {
  let top = -Infinity;
  for (let i = at; i < at + n; i++) top = Math.max(top, a[i]);
  let sum = 0;
  for (let i = at; i < at + n; i++) sum += a[i] = Math.exp(a[i] - top);
  for (let i = at; i < at + n; i++) a[i] /= sum;
}
