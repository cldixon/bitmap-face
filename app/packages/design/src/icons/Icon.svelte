<script lang="ts">
  import { type IconName, PIXELS, path } from "./pixels";

  /** For the eye only: whatever it is in has to say in words what it does. */
  let { name, size = 16 }: { name: IconName; /** A multiple of 8, or its pixels are uneven. */ size?: number } = $props();
</script>

<svg aria-hidden="true" width={size} height={size} viewBox="0 0 8 8" shape-rendering="crispEdges" fill="currentColor">
  <path d={path(PIXELS[name])} />
</svg>
