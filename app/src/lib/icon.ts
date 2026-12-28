/**
 * The face in the browser's tab, which is the picture on the page. Chrome 159 and
 * Firefox 162 show only the first frame of a GIF there, so the page changes the icon itself.
 */
const SIZE = 32;
/** Calmer than the face on the page, and less for the browser to do. */
const APART_MS = 120;
/** More pixels than a face uncovers by moving. */
const LEAK = 120;

/**
 * Where the paper is outside the drawing: what white can be reached from the edge. Left clear, the
 * face is a white disc on a dark tab bar. A model's drawing can have a stray gap in its outline, which lets
 * the inside be reached too: `before` is kept if there is suddenly much more to clear than in it.
 */
export function outside(picture: Uint8Array, before?: Uint8Array): Uint8Array {
  const ink = (p: number) => (picture[p >> 3]! >> (7 - (p & 7))) & 1;
  const found = new Uint8Array(SIZE * SIZE);
  const next: number[] = [];
  const reach = (x: number, y: number) => {
    const p = y * SIZE + x;
    if (x < 0 || y < 0 || x >= SIZE || y >= SIZE || found[p] || ink(p)) return;
    found[p] = 1;
    next.push(p);
  };
  for (let i = 0; i < SIZE; i++) {
    reach(i, 0);
    reach(i, SIZE - 1);
    reach(0, i);
    reach(SIZE - 1, i);
  }
  for (let p = next.pop(); p !== undefined; p = next.pop()) {
    const [x, y] = [p % SIZE, p >> 5];
    reach(x - 1, y);
    reach(x + 1, y);
    reach(x, y - 1);
    reach(x, y + 1);
  }
  const area = (mask: Uint8Array) => mask.reduce((a, b) => a + b, 0);
  return before && area(found) > area(before) + LEAK ? before : found;
}

/** 1,024 pixels, 1 is ink, as the 128 bytes the other pictures are. */
export function pack(pixels: ArrayLike<number>): Uint8Array {
  const picture = new Uint8Array(pixels.length >> 3);
  for (let p = 0; p < pixels.length; p++) if (pixels[p]) picture[p >> 3]! |= 128 >> (p & 7);
  return picture;
}

const reduced = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)");
let context: CanvasRenderingContext2D | undefined;
let shown = "";
let mood: unknown;
let last = -Infinity;
let from: Uint8Array | undefined;
let clear: Uint8Array | undefined;

/**
 * Call it as often as the page draws: it keeps its own pace. `scene` is anything that stays the same
 * while the face only moves. With reduced motion, only the first picture of a scene is shown.
 */
export function showIcon(picture: Uint8Array, scene: unknown): void {
  const now = performance.now();
  if (scene === mood && (picture === from || reduced?.matches || now - last < APART_MS)) return;
  if (scene !== mood) clear = undefined;
  mood = scene;
  from = picture;
  last = now;
  context ??= Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE }).getContext("2d")!;
  clear = outside(picture, clear);
  const image = context.createImageData(SIZE, SIZE);
  for (let p = 0; p < SIZE * SIZE; p++) {
    const ink = (picture[p >> 3]! >> (7 - (p & 7))) & 1;
    image.data.fill(ink ? 0 : 255, p * 4, p * 4 + 3);
    image.data[p * 4 + 3] = clear[p] && !ink ? 0 : 255;
  }
  context.putImageData(image, 0, 0);
  const url = context.canvas.toDataURL();
  if (url === shown) return;
  shown = url;
  document.querySelector<HTMLLinkElement>('link[rel="icon"]')!.href = url;
}

/** No face on the page now. The next one shown counts as a new scene. */
export function restIcon(): void {
  mood = from = undefined;
  shown = "";
  document.querySelector<HTMLLinkElement>('link[rel="icon"]')!.href = "/icon.png";
}
