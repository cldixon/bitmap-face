<script lang="ts">
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import { type Loaded, SignedOut, nextItem, progress, saveAnswer, undoAnswer } from "./lib/api";
  import { phraseAt, phrases } from "./lib/caption";
  import { MODES, type Answer, type Mode, type Progress, TAGS, VERDICTS } from "./lib/tasks";

  /** Stillness between two showings. */
  const REST_S = 1.3;

  let { onsignedout }: { onsignedout: () => void } = $props();

  let totals = $state.raw<Record<Mode, Progress>>();
  let mode = $state<Mode>();
  let item = $state.raw<Loaded | null>();
  let upcoming: Promise<Loaded | null> | undefined;
  let history = $state.raw<{ id: string; item: Loaded }[]>([]);
  let error = $state("");
  let saving = $state(false);

  // The answer being made.
  let tags = $state<string[]>([]);
  let marks = $state<number[]>([]);
  let note = $state("");
  let noting = $state(false);
  let answerId = "";

  // Playback. Both faces share one clock. First the whole exchange is shown to be read, faces still.
  let frame = $state(0);
  let reading = $state(false);
  /** The face being watched alone, for one showing. */
  let solo = $state<number | null>(null);
  /** What the rest of the page leaves for the faces, in pixels. */
  const room = $state({ width: 0, height: 0 });
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let started = 0;
  let shown = 0;
  let plays = 1;

  const choices = $derived(
    totals ? (Object.keys(MODES) as Mode[]).map((id) => ({ id, ...MODES[id], ...totals![id] })) : [],
  );
  const task = $derived(mode && MODES[mode].task);
  const faceSize = $derived(
    Math.floor(Math.min(task === "compare" && solo === null ? room.width / 2 - 4 : room.width, room.height, 384)),
  );
  const length = $derived(item ? Math.max(...item.frames.map((f) => f.length / 128)) : 0);
  const words = $derived(item?.words?.reply.split(" ") ?? []);
  const starts = $derived(phrases(words));
  const phrase = $derived(item?.words ? phraseAt(starts, item.words.said, frame / item.fps) : null);
  const readingMs = $derived(Math.min(5000, Math.max(1200, 33 * (words.join(" ").length + (item?.words?.user.length ?? 0)))));

  function fail(e: unknown) {
    if (e instanceof SignedOut) onsignedout();
    else error = (e as Error).message;
  }

  async function menu() {
    mode = undefined;
    item = undefined;
    upcoming = undefined;
    history = [];
    error = "";
    try {
      totals = await progress();
    } catch (e) {
      fail(e);
    }
  }

  function show(next: Loaded | null) {
    item = next;
    tags = [];
    marks = [];
    note = "";
    noting = false;
    answerId = crypto.randomUUID();
    shown = performance.now();
    plays = 1;
    started = shown;
    frame = 0;
    solo = null;
    reading = still || !!next?.words;
  }

  /** Fetches the question after this one while this one is being looked at. */
  function lookAhead() {
    upcoming = mode && item ? nextItem(mode, [item]) : undefined;
    upcoming?.catch(() => {}); // it is asked for again when it is needed
  }

  async function begin(chosen: Mode) {
    mode = chosen;
    error = "";
    try {
      const first = await nextItem(chosen, []);
      if (mode !== chosen) return;
      show(first);
      lookAhead();
    } catch (e) {
      fail(e);
    }
  }

  async function answer(verdict: string) {
    if (!item || !mode || saving) return;
    saving = true;
    error = "";
    const now = item;
    const sent: Answer = {
      id: answerId,
      mode,
      clips: now.clips,
      verdict,
      tags: $state.snapshot(tags),
      marks: $state.snapshot(marks),
      note: note.trim(),
      seconds: Math.round((performance.now() - shown) / 100) / 10,
      plays,
    };
    try {
      await saveAnswer(sent);
    } catch (e) {
      if (!(e instanceof SignedOut)) e = new Error(`Not saved: ${(e as Error).message}. Tap your answer again.`);
      fail(e);
      saving = false;
      return;
    }
    history = [...history, { id: sent.id, item: now }];
    if (totals) totals = { ...totals, [mode]: { ...totals[mode], answers: totals[mode].answers + 1 } };
    try {
      const ahead = await upcoming?.catch(() => undefined);
      if (mode !== sent.mode) return;
      show(ahead === undefined ? await nextItem(sent.mode, []) : ahead);
      lookAhead();
    } catch (e) {
      // Saved, but there is nothing to show next. Its own question must not be answered twice.
      item = undefined;
      fail(e);
    } finally {
      saving = false;
    }
  }

  async function undo() {
    const last = history.at(-1);
    if (!last || !mode || saving) return;
    saving = true;
    error = "";
    try {
      await undoAnswer(last.id);
      history = history.slice(0, -1);
      if (totals) totals = { ...totals, [mode]: { ...totals[mode], answers: totals[mode].answers - 1 } };
      show(last.item);
      lookAhead();
    } catch (e) {
      fail(e);
    } finally {
      saving = false;
    }
  }

  function play(alone: number | null = null) {
    if (!reading) plays++;
    reading = false;
    solo = alone;
    started = performance.now();
    frame = 0;
  }

  function mark() {
    if (item) marks = [...marks, Math.round((frame / item.fps) * 10) / 10];
  }

  function toggle(tag: string) {
    tags = tags.includes(tag) ? tags.filter((t) => t !== tag) : [...tags, tag];
  }

  function key(event: KeyboardEvent) {
    if (!item || !task || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target instanceof HTMLInputElement) return;
    const arrows = { ArrowLeft: "first", ArrowRight: "second", ArrowUp: "both", ArrowDown: "neither" };
    const verdict =
      (task === "compare" && arrows[event.key as keyof typeof arrows]) || VERDICTS[task][Number(event.key) - 1];
    if (verdict) answer(verdict);
    else if (event.key === " ") play();
    else if (event.key === "u") undo();
    else if (event.key === "m" && task === "rate") mark();
    else return;
    event.preventDefault();
  }

  onMount(() => {
    menu();
    let request = requestAnimationFrame(function tick(now) {
      request = requestAnimationFrame(tick);
      if (!item) return;
      const elapsed = Math.max(0, now - started);
      if (reading) {
        if (!still && elapsed > readingMs) play();
      } else if (elapsed / 1000 > length / item.fps + REST_S) play();
      else frame = Math.min(length - 1, Math.floor((elapsed / 1000) * item.fps));
    });
    return () => cancelAnimationFrame(request);
  });
</script>

<svelte:window onkeydown={key} />

{#snippet noteButton()}
  <button aria-expanded={noting} onclick={() => (noting = !noting)}>Note</button>
{/snippet}

<main>
  {#if !mode}
    {#if totals}
      <ul>
        {#each choices as { id, title, about, task, answers, covered, of }}
          <li>
            <button onclick={() => begin(id)} disabled={!of}>
              <strong>{title}</strong>
              <span>{about}</span>
              <span>
                {#if !of}Nothing to show yet{:else}{answers} answered. {covered} of {of}
                  {task === "compare" ? "lines" : "faces"} seen.{/if}
              </span>
            </button>
          </li>
        {/each}
      </ul>
    {:else if !error}<p>Loading…</p>{/if}
  {:else}
    <header>
      <button onclick={menu}>All tasks</button>
      <span>{MODES[mode].title}{#if totals}: {totals[mode].answers}{/if}</span>
      <button onclick={undo} disabled={!history.length || saving}>Undo</button>
    </header>

    {#if item}
      {#if !item.words}<p class="ask">What does this face seem to feel?</p>{/if}

      <div class={["stage", { two: task === "compare" }]} bind:clientWidth={room.width} bind:clientHeight={room.height}>
        {#each item.frames as frames, i}
          {#if solo === null || solo === i}
            <button
              class={["face", { alone: solo === i, last: i === 1 }]}
              style:width="{faceSize}px"
              aria-label={task !== "compare" ? "Play again" : solo === i ? "Play both" : `Play the ${i ? "right" : "left"} face alone`}
              onclick={() => play(task === "compare" && solo === null ? i : null)}
            >
              <Bitmap {frames} at={frame} />
            </button>
          {/if}
        {/each}
      </div>

      {#if item.words}
        <button class="caption" onclick={() => play(solo)} aria-label="Play from the start">
          <!-- Always there, so that the words keep one height while they play. -->
          <span class={["whole", { hidden: !reading }]}>
            <span class="user">{item.words.user}</span>
            <strong>{item.words.reply}</strong>
            {#if still}<span>Tap to play</span>{/if}
          </span>
          {#if !reading && phrase}
            <span class="phrase">
              {#each words.slice(...phrase) as word, i}<span
                  class={{ said: frame >= item.words.said[phrase[0] + i]! * item.fps }}>{word}</span>{" "}{/each}
            </span>
          {:else if !reading}
            <span class="user">{item.words.user}</span>
          {/if}
        </button>
      {/if}

      <div class="time" aria-hidden="true">
        <i style:width="{(100 * (frame + 1)) / length}%"></i>
        {#each marks as at}<b style:left="{(100 * at * item.fps) / length}%"></b>{/each}
      </div>

      {#if task === "compare"}
        <div class="row">
          <button class="big" disabled={saving} onclick={() => answer("first")}>Left</button>
          <button class="big" disabled={saving} onclick={() => answer("second")}>Right</button>
        </div>
        <div class="row">
          <button disabled={saving} onclick={() => answer("both")}>Both good</button>
          <button disabled={saving} onclick={() => answer("neither")}>Neither</button>
          {@render noteButton()}
        </div>
      {:else if task === "rate"}
        <div class="chips" role="group" aria-label="What is off, if anything">
          {#each TAGS as tag}
            <button aria-pressed={tags.includes(tag)} onclick={() => toggle(tag)}>{tag}</button>
          {/each}
          <button onclick={mark}>off right now{#if marks.length}{" "}({marks.length}){/if}</button>
          {@render noteButton()}
        </div>
        <div class="row">
          {#each VERDICTS.rate as verdict}
            <button class="big" disabled={saving} onclick={() => answer(verdict)}>{verdict}</button>
          {/each}
        </div>
      {:else}
        <div class="grid">
          {#each VERDICTS.name as verdict}
            <button disabled={saving} onclick={() => answer(verdict)}>{verdict}</button>
          {/each}
          {@render noteButton()}
        </div>
      {/if}

      {#if noting}
        <input aria-label="Note" placeholder="Saved with your answer" maxlength="2000" bind:value={note} />
      {/if}
    {:else if item === null}
      <p>You have answered everything here. Thank you!</p>
    {:else if error}
      <button onclick={() => begin(mode!)}>Try again</button>
    {:else}
      <p>Loading…</p>
    {/if}
  {/if}
  {#if error}<p class="error" role="alert">{error}</p>{/if}
</main>

<style>
  main {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    max-width: 40rem;
    /* One screen, whatever the phone: the faces take what the rest leaves. */
    min-height: min(calc(100svh - var(--nav)), 52rem);
    margin: 0 auto;
    padding: 0.5rem 0.75rem max(0.75rem, env(safe-area-inset-bottom));
  }
  p {
    margin: 0;
    overflow-wrap: anywhere;
  }
  button {
    min-height: 2.75rem;
    touch-action: manipulation;
  }
  ul {
    display: grid;
    gap: 0.75rem;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  li button {
    display: grid;
    gap: 0.25rem;
    width: 100%;
    padding: 0.75rem;
    text-align: left;
  }
  li span {
    font-size: 0.8rem;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
  }
  .ask {
    font-weight: bold;
    text-align: center;
  }
  .stage {
    /* From nothing, not from the faces, which are sized to fit it. */
    flex: 1 1 0;
    display: flex;
    align-items: end;
    justify-content: center;
    gap: 0.5rem;
    min-height: 9rem;
  }
  .stage.two {
    justify-content: space-evenly;
  }
  .face {
    min-height: 0;
    padding: 0;
    background: #fff;
  }
  /* Alone it grows upwards on its own side; the words below stay where they are. */
  .two .alone {
    margin-right: auto;
  }
  .two .alone.last {
    margin: 0 0 0 auto;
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
  .user::before {
    content: "> ";
  }
  .phrase {
    font-size: 1.35rem;
    font-weight: bold;
    line-height: 1.4;
  }
  .phrase span:not(.said) {
    opacity: 0.45;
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
  .time b {
    position: absolute;
    top: -5px;
    width: 3px;
    height: 14px;
    background: var(--ink);
    outline: 1px solid var(--paper);
  }
  .row {
    display: flex;
    gap: 0.5rem;
  }
  .row button {
    flex: 1;
    padding: 0.5rem 0.25rem;
  }
  .row .big {
    min-height: 3.5rem;
    font-weight: bold;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
  .chips button {
    min-height: 2.25rem;
    padding: 0.25rem 0.6rem;
    font-size: 0.85rem;
  }
  .chips [aria-pressed="true"] {
    background: var(--ink);
    color: var(--paper);
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.5rem;
  }
  .grid :global(button:last-child) {
    grid-column: 1 / -1;
  }
  .grid button {
    padding: 0.5rem 0.1rem;
    font-size: 0.85rem;
  }
  .error {
    font-weight: bold;
  }
</style>
