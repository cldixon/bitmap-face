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

<button class="caption" {onclick} aria-label="Play from the start">
  <!-- Always there, so that the words keep one height while they play. -->
  <span class={["whole", { hidden: !whole }]}>
    <span><b>Other person:</b> {words.user}</span>
    <span class="reply"><b>Face:</b> {words.reply}</span>
    {#if still}<span>Tap to play</span>{/if}
  </span>
  {#if !whole && phrase}
    <span>
      <b class="now">{over ? "Finished" : "Speaking"}</b>
      <span class="phrase">
        {#each reply.slice(...phrase) as word, i}<span class={{ said: seconds >= words.said[phrase[0] + i]! }}>{word}</span>{" "}{/each}
      </span>
    </span>
  {:else if !whole}
    <span><b class="now">Listening</b> <span class="other">Other person: {words.user}</span></span>
  {/if}
</button>

<style>
  button {
    touch-action: manipulation;
  }
  .caption {
    display: grid;
    align-items: start;
    min-height: 4.5rem;
    padding: 0.25rem 0;
    border: 0;
    font-size: 0.8rem;
    line-height: 1.3;
    text-align: center;
  }
  .caption > * {
    grid-area: 1 / 1;
  }
  .whole {
    display: grid;
    gap: 0.25rem;
  }
  .hidden {
    visibility: hidden;
  }
  .caption:active:enabled {
    background: none;
    color: inherit;
  }
  .now,
  .phrase,
  .other {
    display: block;
  }
  .reply {
    font-size: 0.9rem;
  }
  .phrase {
    font-size: 1.35rem;
    font-weight: bold;
    line-height: 1.4;
  }
  .phrase span:not(.said) {
    opacity: 0.45;
  }
</style>
