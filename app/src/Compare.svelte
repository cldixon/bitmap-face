<script lang="ts">
  /** The models by name, side by side on one line at a time. Nothing here is recorded. */
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import Caption from "./Caption.svelte";
  import { SignedOut, clip, named } from "./lib/api";
  import { readingTime } from "./lib/caption";
  import type { Named } from "./lib/tasks";
  import { models } from "./lib/versions";

  /** Stillness between two showings. */
  const REST_S = 1.3;
  const KEY = "compare-models";
  /** A face's name, and the space around it, in pixels. */
  const LABEL = 20;
  const GAP = 8;
  /** With more than fit the screen at this size, the page scrolls. */
  const SMALLEST = 72;

  let { onsignedout }: { onsignedout: () => void } = $props();

  let found = $state.raw<Named>();
  let error = $state("");
  let picked = $state.raw<string[]>([]);
  let at = $state(0);
  /** Frames by clip key, as they arrive. */
  let loaded = $state.raw<Record<string, Uint8Array>>({});
  const asked = new Set<string>();

  let frame = $state(0);
  let reading = $state(true);
  let paused = $state(false);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const room = $state({ width: 0, height: 0 });
  /** Milliseconds into the reading or the playing. */
  let clock = 0;

  const all = $derived(models(found?.lines.flatMap((l) => Object.keys(l.clips)) ?? []));
  const chosen = $derived(all.filter((m) => picked.includes(m.made_by)));
  /** Those that every chosen model has acted, if there are any. */
  const lines = $derived.by(() => {
    const every = found?.lines.filter((l) => chosen.every((m) => l.clips[m.made_by])) ?? [];
    return every.length ? every : (found?.lines ?? []);
  });
  const line = $derived(lines[Math.min(at, lines.length - 1)]);
  const faces = $derived(chosen.map((m) => ({ ...m, key: line?.clips[m.made_by] })));
  const ready = $derived(faces.every((f) => !f.key || loaded[f.key]));
  const length = $derived(Math.max(1, ...faces.map((f) => (f.key ? (loaded[f.key]?.length ?? 0) / 128 : 0))));
  const columns = $derived(faces.length > 1 ? 2 : 1);
  const rows = $derived(Math.ceil(faces.length / columns));
  const size = $derived(
    Math.floor(Math.max(SMALLEST, Math.min((room.width - GAP * (columns - 1)) / columns, (room.height - GAP * (rows - 1)) / rows - LABEL, 384))),
  );

  const short = (name: string) => name.split(" · ")[0];

  function fail(e: unknown) {
    if (e instanceof SignedOut) onsignedout();
    else error = (e as Error).message;
  }

  async function load() {
    error = "";
    try {
      found = await named();
    } catch (e) {
      return fail(e);
    }
    const saved = (localStorage.getItem(KEY) ?? "").split(",").filter((m) => all.some((x) => x.made_by === m));
    // The newest of the chat's faces to begin with.
    picked = saved.length ? saved : all.slice(-1).map((m) => m.made_by);
  }

  // The clips on show, and those of the line after, so that Next does not wait.
  $effect(() => {
    for (const l of [line, lines[at + 1]]) {
      for (const { made_by } of chosen) {
        const key = l?.clips[made_by];
        if (!key || asked.has(key)) continue;
        asked.add(key);
        clip(key).then(
          (frames) => (loaded = { ...loaded, [key]: frames }),
          (e) => {
            asked.delete(key);
            fail(e);
          },
        );
      }
    }
  });

  function toggle(made_by: string) {
    const now = line;
    picked = picked.includes(made_by) ? picked.filter((m) => m !== made_by) : [...picked, made_by];
    localStorage.setItem(KEY, picked.join());
    // The same line, wherever it is among the ones these models have in common.
    at = Math.max(0, lines.indexOf(now!));
    error = "";
  }

  function go(by: number) {
    if (!lines.length) return;
    at = (at + by + lines.length) % lines.length;
    clock = 0;
    frame = 0;
    reading = true;
    paused = false;
    error = "";
  }

  function play() {
    clock = 0;
    frame = 0;
    reading = false;
    paused = false;
  }

  function pause() {
    if (reading) play();
    else paused = !paused;
  }

  function key(event: KeyboardEvent) {
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "ArrowLeft") go(-1);
    else if (event.key === "ArrowRight") go(1);
    else if (event.key === " " && !(event.target instanceof HTMLButtonElement)) pause();
    else return;
    event.preventDefault();
  }

  onMount(() => {
    load();
    let last = performance.now();
    let request = requestAnimationFrame(function tick(now) {
      request = requestAnimationFrame(tick);
      const passed = now - last;
      last = now;
      if (!line || !faces.length || !ready || paused || (reading && still)) return;
      clock += passed;
      if (reading) {
        if (clock > readingTime(line.words)) play();
      } else if (clock / 1000 > length / line.fps + REST_S) play();
      else frame = Math.min(length - 1, Math.floor((clock / 1000) * line.fps));
    });
    return () => cancelAnimationFrame(request);
  });
</script>

<svelte:window onkeydown={key} />

<main>
  {#if found && !line}
    <p>Nothing to compare yet. Lines appear here once their blind pairs are judged.</p>
  {:else if line}
    <div class="models" role="group" aria-label="Models to show">
      {#each all as { made_by, name }}
        <button aria-pressed={picked.includes(made_by)} title={name} onclick={() => toggle(made_by)}>{short(name)}</button>
      {/each}
    </div>

    <div class="stage" style:min-height="{Math.max(144, rows * (SMALLEST + LABEL + GAP))}px" bind:clientWidth={room.width} bind:clientHeight={room.height}>
      <div class="faces" style:grid-template-columns="repeat({columns}, {size}px)" style:gap="{GAP}px">
        {#each faces as { made_by, name, key } (made_by)}
          <figure>
            <div class="face" style:height="{size}px">
              {#if key && loaded[key]}<Bitmap frames={loaded[key]} at={frame} />
              {:else if !key}<span>has not acted this line</span>{/if}
            </div>
            <figcaption style:height="{LABEL}px">{size < 170 ? short(name) : name}</figcaption>
          </figure>
        {:else}
          <p>Pick a model above.</p>
        {/each}
      </div>
    </div>

    <Caption words={line.words} seconds={frame / line.fps} whole={reading} {still} onclick={play} />
    <div class="time" aria-hidden="true"><i style:width="{(100 * (frame + 1)) / length}%"></i><em style:left="{(100 * line.words.said[0]! * line.fps) / length}%"></em></div>
    <p class="about">
      Line {Math.min(at, lines.length - 1) + 1} of {lines.length}{#if line.feeling}, written to sound {line.feeling}{/if}
    </p>
    <div class="row">
      <button onclick={() => go(-1)}>Previous</button>
      <button onclick={pause}>{reading || paused ? "Play" : "Pause"}</button>
      <button onclick={() => go(1)}>Next</button>
    </div>
  {:else if !error}<p>Loading…</p>{/if}
  {#if error}
    <p class="error" role="alert">{error}</p>
    <button onclick={load}>Try again</button>
  {/if}
</main>
<!-- Below the screen's edge: the faces need the room more. -->
{#if found?.waiting}
  <p class="about waiting">
    {found.waiting} blind {found.waiting === 1 ? "pair is" : "pairs are"} still to judge in
    <a href="#annotate">Test the models</a>. Their lines, and any model only they have, join this page after that.
  </p>
{/if}

<style>
  main {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    max-width: 50rem;
    /* One screen, whatever its size: the faces take what the rest leaves. */
    min-height: calc(100svh - var(--nav));
    margin: 0 auto;
    padding: 0.25rem 0.75rem max(0.5rem, env(safe-area-inset-bottom));
  }
  p {
    margin: 0;
    overflow-wrap: anywhere;
  }
  button {
    min-height: 2.75rem;
    touch-action: manipulation;
  }
  .models {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.3rem;
  }
  .models button {
    flex: 0 1 auto;
    min-height: 2.5rem;
    padding: 0.25rem 0.4rem;
    font-size: 0.75rem;
  }
  .models [aria-pressed="true"] {
    background: var(--ink);
    color: var(--paper);
  }
  .stage {
    flex: 1 1 0;
  }
  .faces {
    display: grid;
    justify-content: center;
  }
  figure {
    margin: 0;
    min-width: 0;
  }
  .face {
    display: grid;
    border: 1px solid var(--ink);
    background: #fff;
    color: #000;
    font-size: 0.75rem;
    text-align: center;
    overflow: hidden;
  }
  .face span {
    align-self: center;
  }
  figcaption {
    overflow: hidden;
    font-size: 0.72rem;
    line-height: 20px;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .time {
    position: relative;
    height: 6px;
    border: 1px solid var(--ink);
  }
  .time i {
    display: block;
    height: 100%;
    background: var(--ink);
  }
  /* Where the reply begins. */
  .time em {
    position: absolute;
    top: -4px;
    width: 2px;
    height: 12px;
    background: var(--ink);
    outline: 1px solid var(--paper);
  }
  .about {
    font-size: 0.75rem;
    text-align: center;
  }
  .waiting {
    max-width: 50rem;
    margin: 0 auto;
    padding: 0.5rem 0.75rem 1rem;
  }
  .about a {
    color: inherit;
  }
  .row {
    display: flex;
    gap: 0.5rem;
  }
  .row button {
    flex: 1;
    padding: 0.5rem 0.25rem;
  }
  .error {
    font-weight: bold;
  }
</style>
