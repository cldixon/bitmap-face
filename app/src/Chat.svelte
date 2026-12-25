<script lang="ts">
  import { onMount, tick } from "svelte";
  import type { FacePlayer } from "../../web/face32/player.js";
  import Face from "./Face.svelte";
  import { type Message, SignedOut, reply, wake } from "./lib/api";
  import { loadPlayer } from "./lib/face";

  /** Slower than the model writes, so each token's face can be seen. */
  const MS_PER_TOKEN = 180;
  /** The model is let go two minutes after its last request (modal_serve.py). */
  const AWAKE_MS = 110_000;
  /** How much of the conversation the model is sent. Odd, so it starts with the user. */
  const REMEMBERED = 21;

  let { messages = $bindable(), onsignedout }: { messages: Message[]; onsignedout: () => void } = $props();

  let player = $state.raw<FacePlayer>();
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
      .then(() => {
        seen();
        look(writing === null ? "neutral" : "thinking");
      })
      .catch((e) => {
        model = "asleep";
        throw e;
      })
      .finally(() => (waking = null));
    return waking;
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
      look("thinking", 0.7);
      let next = 0;
      const tokens = reply(messages.slice(-REMEMBERED));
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
      if (!writing.trim()) throw new Error("the model said nothing");
      messages.push({ role: "assistant", content: writing });
      if (step.value.cut) feeling = "stopped at the length limit; say “go on” for more";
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
    const fit = () => {
      height = `${viewport!.height}px`;
      window.scrollTo(0, 0);
    };
    viewport?.addEventListener("resize", fit);
    return () => {
      viewport?.removeEventListener("resize", fit);
      clearTimeout(dozing);
    };
  });
</script>

<main style:height="calc({height} - var(--nav))">
  <div class="face" role="img" aria-label="The model's face">
    {#if player}<Face {player} />{/if}
  </div>
  <p class={["status", { error }]} role="status">{status}</p>

  <div class="log" bind:this={log} role="log" aria-label="Conversation">
    {#each messages as message}
      <p class={message.role}>{message.content}</p>
    {/each}
    {#if writing}<p class="assistant">{writing}</p>{/if}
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
</main>

<style>
  main {
    display: flex;
    flex-direction: column;
    max-width: 40rem;
    margin: 0 auto;
    padding: 0.5rem 1rem max(1rem, env(safe-area-inset-bottom));
  }
  .face {
    display: grid;
    place-items: center;
    min-height: 224px;
  }
  @media (min-width: 600px) {
    .face {
      min-height: 320px;
    }
  }
  .status {
    margin: 0.5rem 0;
    text-align: center;
    font-size: 0.8rem;
  }
  .error {
    font-weight: bold;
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
  .user::before {
    content: "> ";
  }
  form {
    display: flex;
    gap: 0.5rem;
    padding-top: 0.75rem;
  }
</style>
