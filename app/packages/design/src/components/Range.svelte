<script lang="ts">
  /** A place in something that plays, to drag along. */
  import type { HTMLInputAttributes } from "svelte/elements";
  import { cn } from "$design/utils.js";

  let { value = $bindable(0), max, class: className, ...rest }: HTMLInputAttributes & { value?: number; max: number } = $props();
</script>

<input
  type="range"
  min="0"
  {max}
  bind:value
  class={cn("h-11 min-w-0 cursor-pointer", className)}
  style:--done="{(100 * value) / Math.max(1, max)}%"
  {...rest}
/>

<style>
  input {
    appearance: none;
    background: none;
  }
  input::-webkit-slider-runnable-track {
    height: 12px;
    border: 2px solid var(--color-ink);
    background: linear-gradient(to right, var(--color-ink) var(--done), var(--color-paper) 0);
  }
  input::-moz-range-track {
    box-sizing: border-box;
    height: 12px;
    border: 2px solid var(--color-ink);
    background: linear-gradient(to right, var(--color-ink) var(--done), var(--color-paper) 0);
  }
  input::-webkit-slider-thumb {
    appearance: none;
    width: 10px;
    height: 24px;
    margin-top: -8px;
    background: var(--color-ink);
  }
  input::-moz-range-thumb {
    width: 10px;
    height: 24px;
    border: 0;
    border-radius: 0;
    background: var(--color-ink);
  }
</style>
