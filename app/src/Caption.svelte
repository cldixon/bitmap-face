<script lang="ts">
  /**
   * The words of a performance, short enough at a time to be read in one glance with the
   * face, and whose they are: a clip begins while the other person is still talking.
   */
  import { phraseAt, phrases, spokenBy } from "./lib/caption";
  import type { Words } from "./lib/tasks";

  type Props = {
    words: Words;
    /** Since the first frame. */
    seconds: number;
    /** Show the whole exchange, to be read before it is played. */
    whole: boolean;
    /** It will not play by itself. */
    still: boolean;
    onclick: () => void;
  };
  let { words, seconds, whole, still, onclick }: Props = $props();

  const reply = $derived(words.reply.split(" "));
  const starts = $derived(phrases(reply));
  const phrase = $derived(phraseAt(starts, words.said, seconds));
  /** A clip goes on for a moment after the reply, with the face at rest. */
  const over = $derived(seconds > spokenBy(reply, words.said));
</script>

<button
  class="grid min-h-25 touch-manipulation content-start text-center font-label text-label"
  {onclick}
  aria-label="Play from the start"
>
  <!-- Always there, so that the words keep one height while they play. -->
  <span class={["col-start-1 row-start-1 grid gap-1", { invisible: !whole }]}>
    <span class="text-quiet">Other person: {words.user}</span>
    <span>Face: {words.reply}</span>
    {#if still}<span class="text-link underline underline-offset-4">Tap to play</span>{/if}
  </span>
  {#if !whole}
    <span class="col-start-1 row-start-1">
      <span class="block text-note text-quiet">{!phrase ? "Listening" : over ? "Finished" : "Speaking"}</span>
      {#if phrase}
        <span class="block text-speech">
          {#each reply.slice(...phrase) as word, i}<span class={{ "text-quiet": seconds < words.said[phrase[0] + i]! }}>{word}</span>{" "}{/each}
        </span>
      {:else}
        <span class="block">Other person: {words.user}</span>
      {/if}
    </span>
  {/if}
</button>
