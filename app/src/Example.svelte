<script lang="ts">
  /** One example of a dataset: the source beside what is made of it, both on one clock. */
  import { onMount } from "svelte";
  import { Button, Range } from "@expressing-machines/design";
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
  <!-- Clips stand side by side, and everything else takes the whole width. -->
  <div class="grid grid-cols-[repeat(auto-fit,minmax(112px,1fr))] gap-4">
    {#each list as part}
      <div class={["min-w-0", part.show === "clip" ? "flex max-w-48 flex-col justify-end" : "col-span-full"]}>
        {#if part.label}<h4 class="mb-1 font-label text-tag leading-5.5 text-quiet">{part.label}</h4>{/if}
        {#if part.show === "clip"}
          <Bitmap frames={pictures(part.frames)} at={frame} />
        {:else if part.show === "stills"}
          <div class="grid grid-cols-[repeat(auto-fill,64px)] gap-2">
            {#each { length: pictures(part.frames).length / 128 }, i}<Bitmap frames={pictures(part.frames)} at={i} />{/each}
          </div>
        {:else if part.show === "track"}
          <svg viewBox="0 0 {part.values.length - 1} 100" preserveAspectRatio="none" aria-hidden="true" class="dots-b h-10 w-full">
            {#if part.middle}<line class="none" x1="0" x2={part.values.length - 1} y1="50" y2="50" />{/if}
            <path d={line(part.values)} />
            <line class="now" x1={frame} x2={frame} y1="0" y2="100" />
          </svg>
        {:else if part.show === "words"}
          <p class="font-label text-label">
            {#each part.words as [word, at]}<span class={{ "text-quiet": frame / FPS < at }}>{word}</span>{" "}{:else}<span class="text-quiet">(nothing here)</span>{/each}
          </p>
        {:else if part.show === "facts"}
          <dl class="font-label text-note">
            {#each part.rows as [name, value]}<div class="flex justify-between gap-4"><dt>{name}</dt><dd class="text-right">{value}</dd></div>{/each}
          </dl>
        {:else if part.show === "code"}
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <pre tabindex="0" class="max-h-64 overflow-auto font-label text-tag leading-5.5">{part.text}</pre>
        {:else}
          <p class="leading-7.5">{part.text}</p>
        {/if}
      </div>
    {/each}
  </div>
{/snippet}

<article bind:this={card} class="line">
  <header class="dots-b flex flex-wrap items-center gap-x-5 pl-4 md:pl-5">
    <h3 class="basis-full py-2 font-label text-label md:flex-1 md:basis-0">{example.title}</h3>
    {#if length}
      <Range
        class="flex-1 md:max-w-50"
        max={length - 1}
        bind:value={frame}
        oninput={() => (playing = false)}
        aria-label="Moment in {example.title}"
        aria-valuetext="{(frame / FPS).toFixed(1)} seconds"
      />
      <Button class="w-30 px-0" onclick={() => (playing = !playing)}>{playing ? "Pause" : "Play"}</Button>
    {/if}
  </header>
  <div class="grid md:grid-cols-2">
    <section class="min-w-0 p-4 md:p-5">
      <h4 class="mb-2 font-label text-label">Source</h4>
      {@render parts(example.source)}
    </section>
    <section class="dots-t min-w-0 p-4 md:dots-l md:border-t-0 md:p-5">
      <h4 class="mb-2 font-label text-label">Converted</h4>
      {@render parts(example.made)}
    </section>
  </div>
</article>

<style>
  path,
  line {
    fill: none;
    stroke: var(--color-ink);
    stroke-width: 2;
    vector-effect: non-scaling-stroke;
  }
  .none {
    stroke-width: 1;
    stroke-dasharray: 2 4;
  }
  .now {
    stroke: var(--color-link);
  }
</style>
