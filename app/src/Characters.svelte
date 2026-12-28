<script lang="ts">
  import { ToggleGroup, ToggleGroupItem } from "@expressing-machines/design";
  import Bitmap from "./Bitmap.svelte";
  import { CHARACTERS, type Character } from "./lib/characters";
  import { bytes } from "./lib/moving";

  /** Portraits to pick who the face is. */
  let {
    picked,
    onpick,
    disabled,
  }: { picked: Character; onpick: (who: Character) => void; disabled: boolean } = $props();
</script>

<!-- One row to swipe along on a phone, where the height is the keyboard's. -->
<ToggleGroup
  type="single"
  aria-label="Character"
  {disabled}
  class="max-w-full shrink-0 gap-1 overflow-x-auto lg:grid lg:grid-cols-8 lg:gap-1.5 lg:overflow-visible"
  bind:value={() => picked.id, (id) => id && onpick(CHARACTERS.find((c) => c.id === id)!)}
>
  {#each CHARACTERS as who (who.id)}
    <ToggleGroupItem value={who.id} title={who.name} aria-label={who.name} class="p-1.5">
      <span class="w-8 md:w-16 lg:w-8 xl:w-16 dark:invert"><Bitmap frames={bytes(who.portrait)} at={0} /></span>
    </ToggleGroupItem>
  {/each}
</ToggleGroup>
