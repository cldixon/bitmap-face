<script lang="ts">
  /** One example of a dataset: the source beside what is made of it, both on one clock. */
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import { FPS, type Example, type Part, lasts, pictures } from "./lib/datasets";

  let { example }: { example: Example } = $props();

  const length = $derived(lasts(example));
  let frame = $state(0);
  let playing = $state(false);
  let card: HTMLElement;

  onMount(() => {
    if (!length) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    // Plays by itself while it is on the screen, until it is paused by hand.
    let seen = false;
    let started = false;
    const watch = new IntersectionObserver(
      ([entry]) => {
        seen = entry!.isIntersecting;
        if (seen && !started && !still) started = playing = true;
      },
      { threshold: 0.35 },
    );
    watch.observe(card);
    let clock = 0;
    let last = performance.now();
    let request = requestAnimationFrame(function tick(now) {
      request = requestAnimationFrame(tick);
      const passed = now - last;
      last = now;
      if (!playing || !seen) return;
      clock += (passed / 1000) * FPS;
      if (clock < 1) return;
      frame = (frame + Math.floor(clock)) % length;
      clock %= 1;
    });
    return () => {
      watch.disconnect();
      cancelAnimationFrame(request);
    };
  });

  const line = (values: number[]) => values.map((v, i) => `${i ? "L" : "M"}${i} ${100 - v}`).join("");
</script>

{#snippet parts(list: Part[])}
  {#each list as part}
    <div class={["part", part.show]}>
      {#if part.label}<h4>{part.label}</h4>{/if}
      {#if part.show === "clip"}
        <div class="face"><Bitmap frames={pictures(part.frames)} at={frame} /></div>
      {:else if part.show === "stills"}
        <div class="faces">
          {#each { length: pictures(part.frames).length / 128 }, i}<div class="face"><Bitmap frames={pictures(part.frames)} at={i} /></div>{/each}
        </div>
      {:else if part.show === "track"}
        <svg viewBox="0 0 {part.values.length - 1} 100" preserveAspectRatio="none" aria-hidden="true">
          {#if part.middle}<line class="none" x1="0" x2={part.values.length - 1} y1="50" y2="50" />{/if}
          <path d={line(part.values)} />
          <line x1={frame} x2={frame} y1="0" y2="100" />
        </svg>
      {:else if part.show === "words"}
        <p>
          {#each part.words as [word, at]}<span class={{ said: frame / FPS >= at }}>{word}</span>{" "}{:else}(nothing here){/each}
        </p>
      {:else if part.show === "facts"}
        <dl>
          {#each part.rows as [name, value]}<div><dt>{name}</dt><dd>{value}</dd></div>{/each}
        </dl>
      {:else if part.show === "code"}
        <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
        <pre tabindex="0">{part.text}</pre>
      {:else}
        <p>{part.text}</p>
      {/if}
    </div>
  {/each}
{/snippet}

<article bind:this={card}>
  <header>
    <h3>{example.title}</h3>
    {#if length}
      <input
        type="range"
        min="0"
        max={length - 1}
        bind:value={frame}
        oninput={() => (playing = false)}
        aria-label="Moment in {example.title}"
        aria-valuetext="{(frame / FPS).toFixed(1)} seconds"
      />
      <button onclick={() => (playing = !playing)}>{playing ? "Pause" : "Play"}</button>
    {/if}
  </header>
  <div class="sides">
    <section>
      <h4 class="side">Source</h4>
      <div class="parts">{@render parts(example.source)}</div>
    </section>
    <section>
      <h4 class="side">Converted</h4>
      <div class="parts">{@render parts(example.made)}</div>
    </section>
  </div>
</article>

<style>
  article {
    margin-top: 0.75rem;
    border: 1px solid var(--ink);
  }
  header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    min-height: 2.75rem;
    padding-left: 0.75rem;
    border-bottom: 1px solid var(--ink);
  }
  h3,
  h4 {
    margin: 0;
    font-size: inherit;
  }
  h3 {
    flex: 1;
    padding: 0.4rem 0;
    line-height: 1.3;
  }
  h4 {
    font-weight: normal;
  }
  .side {
    margin-bottom: 0.5rem;
    font-weight: bold;
  }
  button {
    align-self: stretch;
    width: 5.5rem;
    border-width: 0 0 0 1px;
  }
  input {
    flex: 0 1 12rem;
    padding: 0;
    accent-color: var(--ink);
  }
  .sides {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  section {
    min-width: 0;
    padding: 0.75rem;
  }
  section + section {
    border-left: 1px solid var(--ink);
  }
  /* Clips stand side by side, and everything else takes the whole width. */
  .parts {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(7rem, 1fr));
    gap: 0.75rem;
  }
  .part {
    grid-column: 1 / -1;
    min-width: 0;
  }
  .part.clip {
    grid-column: auto;
  }
  .clip {
    display: flex;
    flex-direction: column;
    justify-content: end;
    max-width: 16rem;
  }
  .face {
    border: 1px solid var(--ink);
    background: #fff;
  }
  .faces {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(4rem, 1fr));
    gap: 4px;
    margin-top: 0.25rem;
  }
  svg {
    display: block;
    width: 100%;
    height: 2.25rem;
    border-bottom: 1px solid var(--ink);
  }
  path,
  line {
    fill: none;
    stroke: var(--ink);
    stroke-width: 1.5;
    vector-effect: non-scaling-stroke;
  }
  .none {
    stroke-width: 1;
    stroke-dasharray: 2 4;
  }
  svg line:last-child {
    stroke: var(--user);
    stroke-width: 2;
  }
  p {
    margin: 0;
  }
  .words span:not(.said) {
    opacity: 0.6;
  }
  dl {
    margin: 0;
  }
  dl div {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
  }
  dd {
    margin: 0;
    font-weight: bold;
    text-align: right;
  }
  pre {
    max-height: 16rem;
    margin: 0.25rem 0 0;
    overflow: auto;
    font: inherit;
    font-size: 0.75rem;
    white-space: pre;
  }
  @media (max-width: 36rem) {
    header {
      flex-wrap: wrap;
      padding-top: 0;
    }
    h3 {
      flex-basis: 100%;
      padding-bottom: 0;
    }
    input {
      flex: 1;
    }
    button {
      min-height: 2.75rem;
      border-top-width: 1px;
    }
    .sides {
      grid-template-columns: 1fr;
    }
    section + section {
      border-top: 1px solid var(--ink);
      border-left: 0;
    }
  }
</style>
