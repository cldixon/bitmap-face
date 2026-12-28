<script lang="ts">
  import { Button, Input } from "@expressing-machines/design";
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import Caption from "./Caption.svelte";
  import { type Loaded, SignedOut, nextItem, progress, saveAnswer, undoAnswer } from "./lib/api";
  import { readingTime } from "./lib/caption";
  import { CHARACTERS } from "./lib/characters";
  import { DATASETS } from "./lib/datasets";
  import { bytes } from "./lib/moving";
  import { MODES, type Answer, type Mode, type Progress, TAGS, VERDICTS } from "./lib/tasks";

  /** Stillness between two showings. */
  const REST_S = 1.3;

  /** Beside each task, a face. */
  const portrait = (id: string) => bytes(CHARACTERS.find((c) => c.id === id)!.portrait);
  const FACES: Record<Mode, Uint8Array> = {
    takes: portrait("round-face"),
    compare: portrait("round-glasses"),
    rate: portrait("curly-hair"),
    name: bytes(DATASETS.find((d) => d.id === "moods")!.icon),
    test: portrait("robot"),
  };

  /** `locked` before the password: the tasks can be seen, and nothing is asked of the server. `above` is the header's height. */
  let { locked, onsignedout, above }: { locked: boolean; onsignedout: () => void; above: number } = $props();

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
  const room = $state({ width: 0, height: 0, gap: 0 });
  let stage = $state<HTMLElement>();
  $effect(() => {
    if (stage && room.width) room.gap = parseFloat(getComputedStyle(stage).columnGap) || 0;
  });
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let started = 0;
  let shown = 0;
  let plays = 1;

  const choices = $derived(
    (Object.keys(MODES) as Mode[]).map((id) => ({ id, ...MODES[id], done: totals?.[id] })),
  );
  const task = $derived(mode && MODES[mode].task);
  const faceSize = $derived(
    // In whole pixels of the face.
    32 * Math.max(3, Math.floor(Math.min(task === "compare" && solo === null ? (room.width - room.gap) / 2 : room.width, room.height, 384) / 32)),
  );
  const length = $derived(item ? Math.max(...item.frames.map((f) => f.length / 128)) : 0);
  const readingMs = $derived(readingTime(item?.words));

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

  const capital = (text: string) => text[0]!.toUpperCase() + text.slice(1);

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
    if (locked) return;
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

{#snippet noteButton(size: "default" | "small", more = "")}
  <Button variant="outline" {size} class={["px-3", more]} aria-pressed={noting} aria-label="Add a note" onclick={() => (noting = !noting)}>
    <span class="hidden md:inline">Add a note</span><span class="md:hidden">Note</span>
  </Button>
{/snippet}

{#if !mode}
  <main class="mx-auto flex max-w-wide flex-col gap-8 px-5 pt-6 pb-18 md:pt-10">
    <div class="flex max-w-160 flex-col gap-4">
      <h1 class="pixel-title">Judge some performances</h1>
      <p>Pick a kind of question. Each one is short, you can stop at any time, and your answers are saved.</p>
    </div>
    <ul class="dots-t">
      {#each choices as { id, title, about, task, done }}
        <li class="dots-b">
          <button
            class="group flex w-full touch-manipulation items-start gap-4 py-3 text-left disabled:cursor-default md:items-center md:gap-5"
            onclick={() => begin(id)}
            disabled={!done?.of}
          >
            <span class={["w-16 shrink-0", { "opacity-40": done && !done.of }]}><Bitmap frames={FACES[id]} at={0} /></span>
            <span class="flex min-w-0 flex-1 flex-col md:flex-row md:items-center md:gap-5">
              <span class="flex-1">
                <span class="font-label text-label text-link underline underline-offset-4 group-hover:group-enabled:bg-link group-hover:group-enabled:text-paper">{title}</span>
                <span class="block leading-7.5">{about}</span>
              </span>
              <span class="flex flex-wrap gap-x-3 font-label text-note text-quiet md:flex-col md:items-end">
                {#if done?.of}
                  <span>{done.answers} answered</span>
                  <span>{done.covered} of {done.of} {task === "compare" ? "lines" : "faces"} seen</span>
                {:else if done}
                  <span>Nothing to show yet</span>
                {/if}
              </span>
            </span>
          </button>
        </li>
      {/each}
    </ul>
    {#if error}<p class="font-label text-note" role="alert">{error}</p>{/if}
  </main>
{:else}
  <!-- One screen, whatever the phone: the faces take what the rest leaves. -->
  <main
    class="mx-auto flex max-w-186 flex-col gap-3 px-4.25 pt-1 pb-[max(16px,env(safe-area-inset-bottom))] md:gap-4 md:px-5"
    style:min-height="min(calc(100svh - {above}px), 860px)"
  >
    <header class="grid grid-cols-[auto_1fr_auto] items-center gap-2">
      <Button variant="link" size="inline" class="text-note" onclick={menu}>All tasks</Button>
      <h1 class="truncate text-center font-label text-note md:pixel-title">{MODES[mode].title}</h1>
      <Button variant="link" size="inline" class="text-note" onclick={undo} disabled={!history.length || saving}>Undo</Button>
    </header>

    {#if item}
      {#if !item.words}<p class="text-center font-label text-speech">What does this face seem to feel?</p>{/if}

      <!-- From nothing, not from the faces, which are sized to fit it. Alone, a face grows upwards on its own side. -->
      <div
        class={["grid min-h-32 flex-[1_1_0] items-end justify-items-center gap-3 md:gap-16", { "grid-cols-2": task === "compare" }]}
        bind:this={stage}
        bind:clientWidth={room.width}
        bind:clientHeight={room.height}
      >
        {#each item.frames as frames, i}
          {#if solo === null || solo === i}
            <button
              class={["max-w-full touch-manipulation", solo === i && ["col-span-2", i ? "justify-self-end" : "justify-self-start"]]}
              style:width="{faceSize}px"
              aria-label={task !== "compare" ? "Play again" : solo === i ? "Play both" : `Play the ${i ? "right" : "left"} face alone`}
              onclick={() => play(task === "compare" && solo === null ? i : null)}
            >
              <Bitmap {frames} at={frame} />
            </button>
          {/if}
        {/each}
      </div>

      {#if task === "compare"}
        <div class="grid grid-cols-2 gap-3 md:gap-16">
          <Button disabled={saving} onclick={() => answer("first")}>Left</Button>
          <Button disabled={saving} onclick={() => answer("second")}>Right</Button>
        </div>
      {/if}

      {#if item.words}
        <Caption words={item.words} seconds={frame / item.fps} whole={reading} {still} onclick={() => play(solo)} />
      {/if}

      <div class="line relative h-3 shrink-0" aria-hidden="true">
        <div class="h-full bg-ink" style:width="{(100 * (frame + 1)) / length}%"></div>
        <!-- Where the reply begins, and the moments that looked off. -->
        {#if item.words}<i class="absolute -top-1.5 h-5 w-0.5 bg-ink outline outline-paper" style:left="{(100 * item.words.said[0]! * item.fps) / length}%"></i>{/if}
        {#each marks as at}<b class="absolute -top-1.5 h-5 w-1 bg-link outline outline-paper" style:left="{(100 * at * item.fps) / length}%"></b>{/each}
      </div>

      {#if task === "compare"}
        <div class="flex justify-center gap-2.5 md:gap-3">
          <Button variant="outline" class="flex-1 px-2 md:flex-none md:px-5.5" disabled={saving} onclick={() => answer("both")}>Both good</Button>
          <Button variant="outline" class="flex-1 px-2 md:flex-none md:px-5.5" disabled={saving} onclick={() => answer("neither")}>Neither</Button>
          {@render noteButton("default", "flex-1 md:flex-none md:px-5.5")}
        </div>
      {:else if task === "rate"}
        <div class="flex flex-wrap justify-center gap-2 md:gap-2.5" role="group" aria-label="What is off, if anything">
          {#each TAGS as tag}
            <Button variant="outline" size="small" aria-pressed={tags.includes(tag)} onclick={() => toggle(tag)}>{capital(tag)}</Button>
          {/each}
          <Button variant="outline" size="small" onclick={mark}>Off right now{#if marks.length}{" "}({marks.length}){/if}</Button>
          {@render noteButton("small")}
        </div>
        <div class="grid grid-cols-3 gap-2.5 md:gap-3">
          {#each VERDICTS.rate as verdict}
            <Button disabled={saving} onclick={() => answer(verdict)}>{capital(verdict)}</Button>
          {/each}
        </div>
      {:else}
        <div class="mx-auto grid w-full max-w-156 grid-cols-3 gap-2 md:gap-3">
          {#each VERDICTS.name as verdict}
            <Button variant="outline" class="px-0 text-note md:text-label" disabled={saving} onclick={() => answer(verdict)}>{capital(verdict)}</Button>
          {/each}
          {@render noteButton("default", "col-start-2")}
        </div>
      {/if}

      {#if noting}
        <Input aria-label="Note" placeholder="Saved with your answer" maxlength={2000} bind:value={note} />
      {/if}
      {#if totals}<p class="hidden text-center font-label text-note text-quiet md:block">{totals[mode].answers} answered</p>{/if}
    {:else if item === null}
      <p class="pt-10 text-center">You have answered everything here. Thank you!</p>
    {:else if error}
      <Button variant="outline" class="self-center" onclick={() => begin(mode!)}>Try again</Button>
    {:else}
      <p class="pt-10 text-center font-label text-label text-quiet">Loading…</p>
    {/if}
    {#if error}<p class="text-center font-label text-note" role="alert">{error}</p>{/if}
  </main>
{/if}
