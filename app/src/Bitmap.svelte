<script lang="ts">
  /** One frame of a clip, always black on white: a face inverted by dark mode may read differently. */
  let { frames, at }: { frames: Uint8Array; at: number } = $props();
  let canvas: HTMLCanvasElement;

  $effect(() => {
    const context = canvas.getContext("2d")!;
    const image = context.createImageData(32, 32);
    const start = Math.min(at, frames.length / 128 - 1) * 128;
    for (let p = 0; p < 1024; p++) {
      const ink = (frames[start + (p >> 3)]! >> (7 - (p & 7))) & 1;
      image.data.fill(ink ? 0 : 255, p * 4, p * 4 + 3);
      image.data[p * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  });
</script>

<canvas bind:this={canvas} width="32" height="32"></canvas>

<style>
  canvas {
    display: block;
    width: 100%;
    image-rendering: pixelated;
  }
</style>
