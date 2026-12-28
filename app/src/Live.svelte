<script lang="ts">
  import { followLive } from "./lib/icon";
  import { FPS, type Moving } from "./lib/moving";

  /** Plays `moving`, or shows the picture `still` (128 bytes) instead while there is one. */
  let { moving, still }: { moving: Moving; still?: Uint8Array } = $props();
  let canvas: HTMLCanvasElement;

  $effect(() => {
    const context = canvas.getContext("2d")!;
    const image = context.createImageData(32, 32);
    const dark = matchMedia("(prefers-color-scheme: dark)");
    let drawn: Uint8Array | null = null;
    let last = performance.now();
    function advance(now: number) {
      const due = Math.floor(((now - last) * FPS) / 1000);
      if (due > 0) {
        last += (due * 1000) / FPS;
        for (let i = 0; i < Math.min(due, 300 * FPS); i++) moving.tick();
      }
      const picture = still ?? moving.picture;
      if (picture && picture !== drawn) paint((drawn = picture));
      // One that is only a picture leaves the tab to lib/idle.ts.
      followLive(still ? null : picture, moving);
    }
    let frame = requestAnimationFrame(function play(now) {
      advance(now);
      frame = requestAnimationFrame(play);
    });

    // A hidden page gets no animation frames, but its tab still shows the face. Browsers let it have about
    // one look a second.
    const hidden = setInterval(() => document.hidden && advance(performance.now()), 1000);

    /** Ink and paper, as the rest of the page has them. */
    function paint(picture: Uint8Array) {
      const [ink, paper] = dark.matches ? [255, 0] : [0, 255];
      for (let p = 0; p < 1024; p++) {
        const on = (picture[p >> 3]! >> (7 - (p & 7))) & 1;
        image.data.fill(on ? ink! : paper!, p * 4, p * 4 + 3);
        image.data[p * 4 + 3] = 255;
      }
      context.putImageData(image, 0, 0);
    }
    const recolour = () => drawn && paint(drawn);
    dark.addEventListener("change", recolour);
    return () => {
      dark.removeEventListener("change", recolour);
      cancelAnimationFrame(frame);
      clearInterval(hidden);
      followLive(null);
    };
  });
</script>

<canvas bind:this={canvas} width="32" height="32"></canvas>

<style>
  canvas {
    display: block;
    width: var(--face);
    image-rendering: pixelated;
  }
</style>
