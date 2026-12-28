<script lang="ts">
  /** What this is, for somebody who has not seen it before. */
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import { intro } from "./lib/api";
  import { CHARACTERS } from "./lib/characters";
  import { FPS, bytes } from "./lib/moving";

  /** What the faces are saying in the clips, which were drawn for these very words. */
  const WORDS =
    "Hi! I'm a Bit. Nobody animates me. A neural network draws every one of my pixels, fifteen times a second, while I talk. Nice to meet you!".split(" ");
  /** The plain face, then the others, in the order of the clips. */
  const CAST = ["round-face", "round-glasses", "curly-hair", "robot", "grandparent"].map(
    (id) => CHARACTERS.find((c) => c.id === id)!,
  );
  /** Stillness between two showings. */
  const REST = 1.3 * FPS;

  /** Portraits, until the clips are here or if there are none. */
  let clips = $state.raw(CAST.map((c) => bytes(c.portrait)));
  let said = $state.raw<number[]>([]);
  let frame = $state(0);
  let playing = $state(false);

  onMount(() => {
    intro().then(
      (found) => {
        if (!found) return;
        clips = found.clips.map(bytes);
        said = found.said;
        playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
      },
      () => {}, // the page reads as well with faces that keep still
    );
    let clock = 0;
    let last = performance.now();
    let request = requestAnimationFrame(function tick(now) {
      request = requestAnimationFrame(tick);
      const passed = now - last;
      last = now;
      if (!playing) return;
      // A hidden page gets no animation frames: go on from where it was.
      clock += Math.min((passed / 1000) * FPS, FPS);
      const length = clips[0]!.length / 128;
      if (clock >= length + REST) clock = 0;
      frame = Math.min(Math.floor(clock), length - 1);
    });
    return () => cancelAnimationFrame(request);
  });
</script>

<main>
  <h1>Expressing Machines</h1>

  <div class="face" role="img" aria-label="A small black and white face, talking"><Bitmap frames={clips[0]!} at={frame} /></div>
  <p class="words">
    {#each WORDS as word, i}<span class={{ unsaid: playing && frame / FPS < said[i]! }}>{word}</span>{" "}{/each}
  </p>
  {#if said.length}
    <button onclick={() => (playing = !playing)}>{playing ? "Pause" : "Play"}</button>
  {/if}

  <p>
    A face says a lot that words leave out. This project asks whether a model can learn to do that with very little: 32 by
    32 pixels, each one black or white.
  </p>
  <p>
    When you chat, a language model writes the reply. A second network follows along and draws a face to go with it, pixel
    by pixel. No one tells it when to smile, blink or look away. It learned that from recordings of people in conversation,
    redrawn as small faces like these.
  </p>

  <div class="cast" role="img" aria-label="Four other characters, saying the same words">
    {#each clips.slice(1) as frames}<Bitmap {frames} at={frame} />{/each}
  </div>
  <p>
    It can take on a character too. Here are four more, each drawn from a single starting picture and saying the same words as
    the face above.
  </p>
  <p>It is still an experiment. Expect a stray pixel now and then, or a look that doesn't fit the words.</p>

  <a class="start" href="#chat">Start a chat</a>
  <p class="small">After a quiet spell, the first reply takes about half a minute.</p>

  <dl>
    <div><dt><a href="#annotate">Annotate</a></dt><dd>Judge short performances. Your answers are saved.</dd></div>
    <div><dt><a href="#compare">Compare</a></dt><dd>See the versions of the face side by side.</dd></div>
    <div><dt><a href="#datasets">Datasets</a></dt><dd>Look at what the faces learn from.</dd></div>
  </dl>

  <p class="small">
    An independent project, inspired by Susan Kare's icons for the early Macintosh. The faces on this page were drawn earlier
    by our model Bit 2.1, for words we wrote.
  </p>
</main>

<style>
  main {
    display: flex;
    flex-direction: column;
    align-items: center;
    max-width: 38rem;
    margin: 0 auto;
    padding: 1.5rem 1rem max(3rem, env(safe-area-inset-bottom));
  }
  h1 {
    margin: 0 0 1.5rem;
    font-size: clamp(1.25rem, 6vw, 1.75rem);
    line-height: 1.2;
    text-align: center;
  }
  p {
    align-self: stretch;
    margin: 0 0 1.25rem;
  }
  .face {
    /* In whole pixels of the face. */
    width: 224px;
  }
  .words {
    max-width: 30rem;
    align-self: center;
    margin: 1rem 0;
    text-align: center;
  }
  .unsaid {
    opacity: 0.6;
  }
  button {
    width: 6rem;
    margin-bottom: 2rem;
  }
  .cast {
    display: grid;
    grid-template-columns: repeat(4, 64px);
    gap: clamp(0.25rem, 3vw, 1rem);
    margin: 0.75rem 0 1.25rem;
  }
  .start {
    margin: 0.5rem 0 0.75rem;
    padding: 0.75rem 1.5rem;
    background: var(--ink);
    color: var(--paper);
    text-decoration: none;
  }
  .small {
    font-size: 0.8rem;
    text-align: center;
  }
  dl {
    align-self: stretch;
    margin: 1rem 0 2rem;
    border-top: 1px solid var(--ink);
  }
  dl div {
    display: flex;
    gap: 1rem;
    padding: 0.6rem 0;
    border-bottom: 1px solid var(--ink);
  }
  dt {
    flex: 0 0 6rem;
  }
  dt a {
    color: inherit;
  }
  dd {
    margin: 0;
  }
  @media (min-width: 600px) {
    .face {
      width: 256px;
    }
    .cast {
      grid-template-columns: repeat(4, 96px);
      gap: 1.5rem;
    }
  }
  @media (prefers-color-scheme: dark) {
    main :global(canvas) {
      filter: invert(1);
    }
  }
</style>
