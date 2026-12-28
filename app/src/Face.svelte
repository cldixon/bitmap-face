<script lang="ts">
  import type { FacePlayer } from "../../web/face32/player.js";
  import { mount } from "../../web/face32/player.js";
  import { followLive, pack } from "./lib/icon";

  let { player }: { player: FacePlayer } = $props();
  let canvas: HTMLCanvasElement;

  $effect(() => {
    const colour = (name: string) =>
      getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    let picture: Uint8Array | undefined;
    const view = mount(player, canvas, {
      scale: 1, // the style below sizes it
      on: colour("--ink"),
      off: colour("--paper"),
      onframe: () => {
        if (!picture || player.changed) picture = pack(player.bits);
        followLive(picture, player);
      },
    });
    const dark = matchMedia("(prefers-color-scheme: dark)");
    const recolour = () => view.colours(colour("--ink"), colour("--paper"));
    dark.addEventListener("change", recolour);
    return () => {
      dark.removeEventListener("change", recolour);
      view.stop();
      followLive(null);
    };
  });
</script>

<canvas bind:this={canvas}></canvas>

<style>
  canvas {
    display: block;
    /* Over the size the player sets. */
    width: var(--face) !important;
    height: var(--face) !important;
    image-rendering: pixelated;
  }
</style>
