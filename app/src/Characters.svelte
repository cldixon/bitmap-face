<script lang="ts">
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

<div role="group" aria-label="Character">
  {#each CHARACTERS as who (who.id)}
    <button
      type="button"
      title={who.name}
      aria-label={who.name}
      aria-pressed={who.id === picked.id}
      onclick={() => onpick(who)}
      {disabled}
    >
      <Bitmap frames={bytes(who.portrait)} at={0} />
    </button>
  {/each}
</div>

<style>
  /* One row to swipe along on a phone, where the height is the keyboard's. */
  div {
    display: flex;
    gap: 4px;
    flex-shrink: 0;
    max-width: 100%;
    overflow-x: auto;
    margin-bottom: 0.75rem;
  }
  button {
    flex: 0 0 auto;
    width: 46px;
    padding: 4px;
    border: 3px solid transparent;
  }
  button[aria-pressed="true"] {
    border-color: var(--ink);
  }
  button:active:enabled {
    background: none;
  }
  button:focus-visible {
    outline-offset: -2px;
  }
  @media (prefers-color-scheme: dark) {
    button :global(canvas) {
      filter: invert(1);
    }
  }
  @media (min-width: 800px) {
    div {
      display: grid;
      grid-template-columns: repeat(8, auto);
      align-self: center;
      overflow: visible;
      margin-bottom: 1.5rem;
    }
  }
</style>
