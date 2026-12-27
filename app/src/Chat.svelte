<script lang="ts">
  import { onMount, tick } from "svelte";
  import type { FacePlayer } from "../../web/face32/player.js";
  import Characters from "./Characters.svelte";
  import Face from "./Face.svelte";
  import Live from "./Live.svelte";
  import { type End, type Message, SignedOut, act, reply, sit, wake } from "./lib/api";
  import { ASLEEP } from "./lib/asleep";
  import { type Character, rememberCharacter, rememberedCharacter } from "./lib/characters";
  import { loadPlayer } from "./lib/face";
  import { Moving, bytes, record, records } from "./lib/moving";
  import { VERSIONS, remember, remembered, shortName } from "./lib/versions";

  /** For a face with one expression a token. Slower than the model writes, so each token's face can be seen. */
  const MS_PER_TOKEN = 180;
  /** The model is let go two minutes after its last request (modal_serve.py). */
  const AWAKE_MS = 110_000;
  /** Shorter than any phone's keyboard, in CSS pixels. */
  const KEYBOARD = 150;
  /** How much of the conversation the model is sent. Odd, so it starts with the user. */
  const REMEMBERED = 21;

  let { messages = $bindable(), onsignedout }: { messages: Message[]; onsignedout: () => void } = $props();

  let version = $state.raw(remembered());
  /** Two ways to have a face: knobs the page draws itself, or pictures sent as they are played. */
  let player = $state.raw<FacePlayer>();
  const moving = new Moving();
  /** Who a version that takes on a character is. */
  let character = $state.raw(rememberedCharacter());
  /** The other versions' own face at rest, once the model has sent it. */
  let opening: Uint8Array[] = [];
  moving.onwords = (text) => {
    if (writing === null) return;
    writing += text;
    follow();
  };
  /** Ends the stream of the last reply, or of a new character, whose quiet frames may still be arriving. */
  let stream: AbortController | undefined;

  let draft = $state("");
  let writing = $state<string | null>(null);
  let model = $state<"asleep" | "waking" | "awake">("asleep");
  let feeling = $state("");
  let error = $state("");
  let log: HTMLElement;
  let height = $state("100dvh");

  const status = $derived.by(() => {
    if (error) return error;
    if (model === "waking") return "waking up, about 30 seconds…";
    if (writing === "") return "thinking…";
    return feeling || (model === "asleep" ? "asleep" : "awake");
  });

  let lastSeen = 0;
  let waking: Promise<void> | null = null;
  let dozing: ReturnType<typeof setTimeout> | undefined;

  function look(expression: string, intensity = 1) {
    player?.setExpression({ [expression]: 1 }, intensity, { duration: 600 });
  }

  function seen() {
    model = "awake";
    lastSeen = Date.now();
    clearTimeout(dozing);
    dozing = setTimeout(() => {
      if (writing !== null) return;
      model = "asleep";
      feeling = "";
      look("sleepy");
    }, AWAKE_MS);
  }

  /** Called on the first keystroke, so the model loads while the message is typed. */
  function ensureAwake(): Promise<void> {
    if (model === "awake" && Date.now() - lastSeen < AWAKE_MS) return Promise.resolve();
    model = "waking";
    waking ??= wake()
      .then((face) => {
        opening = records(face);
        seen();
        if (moving.still) appear();
        look(writing === null ? "neutral" : "thinking");
      })
      .catch((e) => {
        model = "asleep";
        throw e;
      })
      .finally(() => (waking = null));
    return waking;
  }

  /** Put the face of the version and the character on the page, as if it had always been there. */
  function appear() {
    stream?.abort();
    moving.become(version.portrait ? [record(bytes(character.portrait))] : opening);
    // The picture is enough if it is about to answer, or there is no model to draw more yet.
    if (!version.portrait || writing !== null || model !== "awake") return moving.stop();
    stream = new AbortController();
    const { signal } = stream;
    calmDown(sit(version.id, character.portrait, signal), signal);
    seen();
  }

  function fail(e: unknown) {
    if (e instanceof SignedOut) onsignedout();
    else error = (e as Error).message;
  }

  function typed() {
    error = "";
    ensureAwake().catch(fail);
  }

  async function follow() {
    await tick();
    log.scrollTop = log.scrollHeight;
  }

  /** A reply from a face with one expression a token. */
  async function express(): Promise<End> {
    look("thinking", 0.7);
    let next = 0;
    const tokens = reply(messages.slice(-REMEMBERED), version.id);
    let step = await tokens.next();
    for (; !step.done; step = await tokens.next()) {
      const { text, frame } = step.value;
      await new Promise((done) => setTimeout(done, next - performance.now()));
      next = performance.now() + MS_PER_TOKEN;
      writing += text;
      player?.setKnobs(frame.knobs, { duration: MS_PER_TOKEN, holdGaze: true });
      feeling = `${frame.label} ${Math.round(frame.p * 100)}%, intensity ${Math.round(frame.intensity * 100)}%`;
      follow();
    }
    return step.value;
  }

  /** A reply from a face that moves. It is over when the last word has been shown. */
  async function perform(): Promise<End> {
    stream?.abort();
    stream = new AbortController();
    moving.stop();
    const { signal } = stream;
    const portrait = version.portrait ? character.portrait : undefined;
    const events = act(messages.slice(-REMEMBERED), version.id, moving.ask(), portrait, signal);
    try {
      for (let step = await events.next(); !step.done; step = await events.next()) {
        if ("frames" in step.value) {
          moving.add(step.value);
          continue;
        }
        const spoken = moving.spoken();
        calmDown(events, signal);
        await spoken;
        return step.value;
      }
      throw new Error("the reply was cut off");
    } catch (e) {
      moving.stop();
      throw e;
    }
  }

  /** The face at rest, after a reply or as somebody new, which nobody waits for. */
  async function calmDown(events: ReturnType<typeof act | typeof sit>, signal: AbortSignal) {
    try {
      for await (const event of events) if ("frames" in event) moving.addQuiet(event);
    } catch {
      // Then it rests in what has come.
    }
    if (!signal.aborted) moving.stop();
  }

  async function send(event: SubmitEvent) {
    event.preventDefault();
    const said = draft.trim();
    if (!said || writing !== null) return;
    draft = "";
    error = "";
    feeling = "";
    messages.push({ role: "user", content: said });
    writing = "";
    follow();
    try {
      await ensureAwake();
      const end = await (version.kind === "moving" ? perform() : express());
      if (!writing.trim()) throw new Error("the model said nothing");
      messages.push({ role: "assistant", content: writing, by: shortName(version) });
      if (end.cut) feeling = "stopped at the length limit; say “go on” for more";
      seen();
    } catch (e) {
      // Put the message back, so the next one still follows a reply and nothing is retyped.
      messages.pop();
      draft ||= said;
      feeling = "";
      look(model === "asleep" ? "sleepy" : "neutral");
      fail(e);
    } finally {
      writing = null;
    }
  }

  function pick(id: string) {
    const before = version;
    version = VERSIONS.find((v) => v.id === id)!;
    remember(version);
    error = "";
    feeling = "";
    // The others go on from each other's face, but nobody goes on from a character's.
    if (before.portrait || version.portrait) appear();
  }

  function become(who: Character) {
    character = who;
    rememberCharacter(who);
    error = "";
    feeling = "";
    appear();
  }

  function clear() {
    messages = [];
    error = "";
    feeling = "";
    look(model === "awake" ? "neutral" : "sleepy");
  }

  onMount(() => {
    loadPlayer().then((p) => {
      player = p;
      look("sleepy");
    }, fail);

    // iOS lays its keyboard over the page. Shrinking to what is left keeps the face in view.
    const viewport = window.visualViewport;
    const root = document.documentElement;
    const touch = matchMedia("(pointer: coarse)");
    let width = 0;
    let tallest = 0;
    const measure = () => {
      if (width !== window.innerWidth) [width, tallest] = [window.innerWidth, 0];
      // Zooming in is not a smaller page.
      const left = viewport!.height * viewport!.scale;
      tallest = Math.max(tallest, window.innerHeight, left);
      // Browser bars come and go too, but none is this tall.
      root.classList.toggle("typing", touch.matches && tallest - left > KEYBOARD);
      return left;
    };
    const fit = () => {
      height = `${measure()}px`;
      if (viewport!.scale === 1) window.scrollTo(0, 0);
      follow();
    };
    if (viewport) measure();
    viewport?.addEventListener("resize", fit);
    return () => {
      viewport?.removeEventListener("resize", fit);
      root.classList.remove("typing");
      stream?.abort();
      clearTimeout(dozing);
    };
  });
</script>

{#snippet said(role: Message["role"], name: string, text: string)}
  <p class={role}><b>{name} &gt;</b> {text}</p>
{/snippet}

<main style:height="calc({height} - var(--nav))">
  <section class="stage">
    <div class="face" role="img" aria-label="The model's face">
      {#if version.kind === "moving"}
        <Live {moving} still={model === "awake" ? undefined : version.portrait ? bytes(character.portrait) : ASLEEP} />
      {:else if player}
        <Face {player} />
      {/if}
    </div>
    <p class={["status", { error }]} role="status">{status}</p>

    <div class="pickers">
      <select
        aria-label="Version of the face"
        value={version.id}
        onchange={(e) => pick(e.currentTarget.value)}
        disabled={writing !== null}
      >
        {#each VERSIONS.toReversed() as v}
          <option value={v.id}>{v.name}</option>
        {/each}
      </select>
      {#if version.portrait}
        <Characters picked={character} onpick={become} disabled={writing !== null} />
      {/if}
    </div>
  </section>

  <section class="chat">
    <div class="log" bind:this={log} role="log" aria-label="Conversation">
      {#each messages as { role, content, by }}
        {@render said(role, by ?? "User", content)}
      {/each}
      {#if writing !== null}{@render said("assistant", shortName(version), writing)}{/if}
    </div>

    <form onsubmit={send}>
      <input
        aria-label="Your message"
        placeholder="Say something"
        autocomplete="off"
        enterkeyhint="send"
        maxlength="2000"
        bind:value={draft}
        oninput={typed}
      />
      <button disabled={writing !== null || !draft.trim()}>Send</button>
      <button type="button" onclick={clear} disabled={writing !== null || !messages.length}>
        Clear
      </button>
    </form>
  </section>
</main>

<style>
  main {
    display: flex;
    flex-direction: column;
    max-width: 40rem;
    margin: 0 auto;
    padding: 0.5rem 1rem max(1rem, env(safe-area-inset-bottom));
  }
  section {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
  }
  .chat {
    flex: 1;
  }
  .face {
    /* Smaller on a short phone, in whole pixels of the face. */
    --face: clamp(128px, round(down, 32svh, 32px), 224px);
    display: grid;
    place-items: center;
    min-height: var(--face);
  }
  @media (min-width: 600px) {
    .face {
      --face: 320px;
    }
  }
  .status {
    margin: 0.5rem 0;
    text-align: center;
    font-size: 0.8rem;
  }
  .pickers {
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
  }
  .error {
    font-weight: bold;
  }
  select {
    flex-shrink: 0;
    align-self: center;
    max-width: 100%;
    margin-bottom: 0.75rem;
  }
  .log {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
  }
  .log p {
    margin: 0 0 0.75rem;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .user {
    color: var(--user);
  }
  form {
    display: flex;
    gap: 0.5rem;
    padding-top: 0.75rem;
  }
  /* One above the other: what does not fit is taken from the chat, which scrolls. */
  @media (max-width: 799.98px) {
    .stage {
      position: relative;
      flex: none;
    }
    /* With the keyboard up, only the face, its status beside it, and the chat. */
    :global(.typing) main {
      padding-bottom: 0.5rem;
    }
    :global(.typing) .face {
      --face: 128px;
      margin-bottom: 0.5rem;
    }
    :global(.typing) .status {
      position: absolute;
      top: 0;
      right: 0;
      width: calc(50% - 4.5rem);
      text-align: right;
    }
  }
  :global(.typing) .pickers {
    display: none;
  }
  /* Room for two halves: the chat on the left, and the face beside it. */
  @media (min-width: 800px) {
    main {
      flex-direction: row-reverse;
      max-width: 100rem;
      padding-inline: 0;
    }
    section {
      flex: 1;
      padding-inline: 1.5rem;
    }
    .chat {
      border-right: 1px solid var(--ink);
    }
    .face {
      /* As large as fits, in whole pixels of the face. */
      --face: round(down, min(100cqw, 100cqh, 512px), 32px);
      flex: 1;
      min-height: 0;
      container-type: size;
    }
  }
</style>
