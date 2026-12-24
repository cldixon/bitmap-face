<script lang="ts">
  import type { FacePlayer } from "../../web/face32/player.js";
  import { mount } from "../../web/face32/player.js";

  let { player }: { player: FacePlayer } = $props();
  let canvas: HTMLCanvasElement;

  $effect(() => {
    const colour = (name: string) =>
      getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const view = mount(player, canvas, {
      scale: window.innerWidth < 600 ? 7 : 10,
      on: colour("--ink"),
      off: colour("--paper"),
    });
    const dark = matchMedia("(prefers-color-scheme: dark)");
    const recolour = () => view.colours(colour("--ink"), colour("--paper"));
    dark.addEventListener("change", recolour);
    return () => {
      dark.removeEventListener("change", recolour);
      view.stop();
    };
  });
</script>

<canvas bind:this={canvas}></canvas>

<style>
  canvas {
    display: block;
    image-rendering: pixelated;
  }
</style>
