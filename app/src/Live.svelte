<script lang="ts">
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
    let frame = requestAnimationFrame(function play(now) {
      // A hidden page gets no animation frames, so on return it catches up.
      const due = Math.floor(((now - last) * FPS) / 1000);
      if (due > 0) {
        last += (due * 1000) / FPS;
        for (let i = 0; i < Math.min(due, 300 * FPS); i++) moving.tick();
      }
      const picture = still ?? moving.picture;
      if (picture && picture !== drawn) paint((drawn = picture));
      frame = requestAnimationFrame(play);
    });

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
    };
  });
</script>

<canvas bind:this={canvas} width="32" height="32"></canvas>

<style>
  canvas {
    display: block;
    width: 224px;
    image-rendering: pixelated;
  }
  @media (min-width: 600px) {
    canvas {
      width: 320px;
    }
  }
</style>
