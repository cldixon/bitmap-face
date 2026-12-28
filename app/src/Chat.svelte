<script lang="ts">
  import {
    Bubble,
    BubbleContent,
    Button,
    Icon,
    Message as Row,
    MessageAvatar,
    MessageContent,
    MessageHeader,
    MessageScroller,
    NativeSelect,
    NativeSelectOption,
    Textarea,
  } from "@expressing-machines/design";
  import { onMount, tick } from "svelte";
  import type { FacePlayer } from "../../web/face32/player.js";
  import Bitmap from "./Bitmap.svelte";
  import Characters from "./Characters.svelte";
  import Face from "./Face.svelte";
  import Live from "./Live.svelte";
  import { type End, type Message, SignedOut, act, reply, sit, wake } from "./lib/api";
  import { ASLEEP } from "./lib/asleep";
  import { type Character, rememberCharacter, rememberedCharacter } from "./lib/characters";
  import { loadPlayer } from "./lib/face";
  import { pack } from "./lib/icon";
  import { Moving, bytes, record, records } from "./lib/moving";
  import { STARTERS } from "./lib/starters";
  import { VERSIONS, remember, remembered, shortName } from "./lib/versions";

  /** For a face with one expression a token. Slower than the model writes, so each token's face can be seen. */
  const MS_PER_TOKEN = 180;
  /** The model is let go two minutes after its last request (modal_serve.py). */
  const AWAKE_MS = 110_000;
  /** Shorter than any phone's keyboard, in CSS pixels. */
  const KEYBOARD = 150;
  /** How much of the conversation the model is sent. Odd, so it starts with the user. */
  const REMEMBERED = 21;

  /** `above` is the height of what is over the chat, in pixels. */
  let {
    messages = $bindable(),
    onsignedout,
    above,
  }: { messages: Message[]; onsignedout: () => void; above: number } = $props();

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
    now = moving.picture ?? now;
  };
  /** Ends the stream of the last reply, or of a new character, whose quiet frames may still be arriving. */
  let stream: AbortController | undefined;

  let draft = $state("");
  let box = $state<HTMLTextAreaElement | null>(null);
  let writing = $state<string | null>(null);
  /** The face as it said the last words, which goes beside them. */
  let now = $state.raw<Uint8Array>();
  /** Ends the reply being written. */
  let turn: AbortController | undefined;
  let model = $state<"asleep" | "waking" | "awake">("asleep");
  let feeling = $state("");
  let error = $state("");
  /** What scrolls. It follows what is written for as long as it is at its end. */
  let log = $state<HTMLElement | null>(null);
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

  /** What comes of `work`, unless the reply is stopped first. */
  function unlessStopped<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
    return new Promise((done, failed) => {
      signal.addEventListener("abort", () => failed(signal.reason), { once: true });
      work.then(done, failed);
    });
  }

  /** A reply from a face with one expression a token. */
  async function express(signal: AbortSignal): Promise<End> {
    look("thinking", 0.7);
    let next = 0;
    const tokens = reply(messages.slice(-REMEMBERED), version.id, signal);
    let step = await tokens.next();
    for (; !step.done; step = await tokens.next()) {
      const { text, frame } = step.value;
      await new Promise((done) => setTimeout(done, next - performance.now()));
      next = performance.now() + MS_PER_TOKEN;
      signal.throwIfAborted();
      writing += text;
      player?.setKnobs(frame.knobs, { duration: MS_PER_TOKEN, holdGaze: true });
      feeling = `${frame.label} ${Math.round(frame.p * 100)}%, intensity ${Math.round(frame.intensity * 100)}%`;
      now = player ? pack(player.bits) : now;
    }
    return step.value;
  }

  /** A reply from a face that moves. It is over when the last word has been shown. */
  async function perform(reply: AbortController): Promise<End> {
    stream?.abort();
    stream = reply;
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
      if (!signal.aborted) moving.stop();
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

  function stop() {
    turn?.abort();
    moving.cut();
  }

  /** Enter sends, and with Shift it starts a new line. Not while it is choosing a word of Japanese, say. */
  function pressed(event: KeyboardEvent) {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    send();
  }

  function send(event?: SubmitEvent) {
    event?.preventDefault();
    const said = draft.trim();
    if (!said || writing !== null) return;
    draft = "";
    say(said);
  }

  /** One press sends it. The box takes the focus, because the button that had it goes away. */
  function start(line: string) {
    if (writing !== null) return;
    // On a phone that would bring the keyboard up, over the face.
    if (!matchMedia("(pointer: coarse)").matches) box?.focus();
    say(line);
  }

  async function say(said: string) {
    error = "";
    feeling = "";
    messages.push({ role: "user", content: said });
    writing = "";
    now = undefined;
    const reply = (turn = new AbortController());
    const { signal } = reply;
    // Wherever the reader was in the conversation, it goes on at its end.
    tick().then(() => log?.scrollTo(0, log.scrollHeight));
    const keep = () => messages.push({ role: "assistant", content: writing!, by: shortName(version), face: now });
    try {
      await unlessStopped(ensureAwake(), signal);
      const end = await unlessStopped(version.kind === "moving" ? perform(reply) : express(signal), signal);
      if (!writing.trim()) throw new Error("the model said nothing");
      keep();
      if (end.cut) feeling = "stopped at the length limit; say “go on” for more";
      seen();
    } catch (e) {
      if (signal.aborted && writing.trim()) {
        keep();
        feeling = "stopped";
        look("neutral");
        return;
      }
      // Put the message back, so the next one still follows a reply and nothing is retyped.
      messages.pop();
      draft ||= said;
      feeling = "";
      look(model === "asleep" ? "sleepy" : "neutral");
      if (!signal.aborted) fail(e);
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
    };
    if (viewport) measure();
    viewport?.addEventListener("resize", fit);
    return () => {
      viewport?.removeEventListener("resize", fit);
      root.classList.remove("typing");
      turn?.abort();
      stream?.abort();
      clearTimeout(dozing);
    };
  });
</script>

{#snippet spoken(by: string, text: string, face?: Uint8Array)}
  <Row>
    <MessageAvatar>{#if face}<Bitmap frames={face} at={0} />{/if}</MessageAvatar>
    <MessageContent>
      <!-- Every Bit goes by Bit. Which one it was is in the tooltip. -->
      <MessageHeader title={by}>{by.replace(/^Bit .*/, "Bit")}</MessageHeader>
      <p>{text || "…"}</p>
    </MessageContent>
  </Row>
{/snippet}

<main
  class="flex flex-col lg:flex-row-reverse"
  style:height="calc({height} - {above}px)"
>
  <section
    aria-label="The face"
    class="stage relative flex shrink-0 flex-col items-center justify-center gap-3 px-3 pb-3 lg:dots-l lg:min-h-0 lg:flex-1 lg:gap-5 lg:px-5 lg:pt-6 lg:pb-7"
  >
    <div class="face grid place-items-center" role="img" aria-label="The model's face">
      {#if version.kind === "moving"}
        <Live {moving} still={model === "awake" ? undefined : version.portrait ? bytes(character.portrait) : ASLEEP} />
      {:else if player}
        <Face {player} />
      {/if}
    </div>
    <p class={["status text-center font-label text-note", error ? "text-ink" : "text-quiet"]} role="status">{status}</p>

    <div class="pickers flex max-w-full shrink-0 flex-col items-center gap-3 lg:gap-5">
      {#if version.portrait}
        <Characters picked={character} onpick={become} disabled={writing !== null} />
      {/if}
      <label class="flex max-w-full items-center gap-3 font-label text-nav">
        Version
        <NativeSelect value={version.id} onchange={(e) => pick(e.currentTarget.value)} disabled={writing !== null}>
          {#each VERSIONS.toReversed() as v}
            <NativeSelectOption value={v.id}>{v.name}</NativeSelectOption>
          {/each}
        </NativeSelect>
      </label>
    </div>
  </section>

  <section aria-label="Conversation" class="chat flex min-h-0 min-w-0 flex-1 flex-col gap-3 pb-[max(12px,env(safe-area-inset-bottom))] lg:gap-6 lg:pb-7">
    <MessageScroller.Provider autoScroll>
      <MessageScroller.Root class="flex-1">
        <MessageScroller.Viewport bind:ref={log} class="px-4.25 lg:px-8">
          <MessageScroller.Content aria-label="Conversation" class="pt-3 pb-1 lg:pt-6">
            {#each messages as { role, content, by, face }}
              <MessageScroller.Item>
                {#if role === "user"}
                  <Bubble class="ml-auto"><BubbleContent><span class="sr-only">You said: </span>{content}</BubbleContent></Bubble>
                {:else}
                  {@render spoken(by ?? "Bit", content, face)}
                {/if}
              </MessageScroller.Item>
            {/each}
            {#if writing !== null}
              <MessageScroller.Item>{@render spoken(shortName(version), writing, now)}</MessageScroller.Item>
            {:else if messages.length}
              <Button variant="action" size="inline" class="self-start text-note" onclick={clear}>Start over</Button>
            {:else if !draft}
              <ul aria-label="Things to say" class="starters mt-auto flex flex-col items-start gap-2">
                {#each STARTERS as line}
                  <li>
                    <Button variant="outline" size="small" class="shrink text-left whitespace-normal" onclick={() => start(line)}>
                      <!-- On a phone, two rows of each, so that all three are in view. All of it is sent. -->
                      <span class="max-lg:line-clamp-2">{line}</span>
                    </Button>
                  </li>
                {/each}
              </ul>
            {/if}
          </MessageScroller.Content>
        </MessageScroller.Viewport>
        <MessageScroller.Button aria-label="Go to the newest message" />
      </MessageScroller.Root>
    </MessageScroller.Provider>

    <form onsubmit={send} class="flex items-end gap-2.5 px-4.25 lg:px-8">
      <Textarea
        aria-label="Your message"
        placeholder="Say something"
        autocomplete="off"
        enterkeyhint="send"
        maxlength={2000}
        class="max-h-39 flex-1"
        bind:ref={box}
        bind:value={draft}
        oninput={typed}
        onkeydown={pressed}
      />
      {#if writing === null}
        <Button type="submit" class="w-24 px-0" disabled={!draft.trim()}>Send</Button>
      {:else}
        <Button variant="outline" class="w-24 px-0" onclick={stop}><Icon name="square" />Stop</Button>
      {/if}
    </form>
  </section>
</main>

<style>
  .face {
    /* Smaller on a short phone, in whole pixels of the face. */
    --face: clamp(96px, round(down, 24svh, 32px), 192px);
    min-height: var(--face);
  }
  /* One above the other: with the keyboard up, only the face, its status beside it, and the chat. */
  @media (max-width: 1023.98px) {
    :global(.typing) .stage {
      padding-top: 0.5rem;
    }
    :global(.typing) .face {
      --face: 96px;
    }
    :global(.typing) .status {
      position: absolute;
      top: 0.5rem;
      right: 1rem;
      width: calc(50% - 4.5rem);
      text-align: right;
    }
  }
  :global(.typing) :is(.pickers, .starters) {
    display: none;
  }
  /* Room for two halves: the chat on the left, and the face beside it. */
  @media (min-width: 1024px) {
    .stage .face {
      /* As large as fits, in whole pixels of the face. */
      --face: round(down, min(100cqw, 100cqh, 384px), 32px);
      align-self: stretch;
      flex: 0 1 384px;
      min-height: 0;
      container-type: size;
    }
  }
</style>
