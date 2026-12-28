<script lang="ts">
  /** What this is, for somebody who has not seen it before. */
  import { Button, Icon, SiteFooter, ToggleGroup, ToggleGroupItem } from "@expressing-machines/design";
  import { onMount } from "svelte";
  import Bitmap from "./Bitmap.svelte";
  import Heads from "./Heads.svelte";
  import { intro } from "./lib/api";
  import { CHARACTERS } from "./lib/characters";
  import { FPS, bytes } from "./lib/moving";

  let { pages }: { pages: { name: string; href: string }[] } = $props();

  /** What the faces are saying in the clips, which were drawn for these very words. */
  const WORDS =
    "Hi! I'm Bit. Nobody animates me. A neural network draws every one of my pixels, fifteen times a second, while I talk. Nice to meet you!".split(" ");
  /** The plain face, then the others, in the order of the clips. */
  const CAST = [
    { id: "round-face", name: "Bit" },
    { id: "round-glasses", name: "Glasses" },
    { id: "curly-hair", name: "Curly" },
    { id: "robot", name: "Robot" },
    { id: "grandparent", name: "Grandparent" },
  ];
  const LOOK = [
    { name: "Annotations", href: "#annotations", about: "Judge short performances. Your answers are saved." },
    { name: "Datasets", href: "#datasets", about: "Look at what the faces learn from." },
  ];
  /** Stillness between two showings. */
  const REST = 1.3 * FPS;

  /** Portraits, until the clips are here or if there are none. */
  let clips = $state.raw(CAST.map(({ id }) => bytes(CHARACTERS.find((c) => c.id === id)!.portrait)));
  let said = $state.raw<number[]>([]);
  /** Who is at the top. */
  let star = $state(0);
  let frame = $state(0);
  let playing = $state(false);

  /** The word being said so many frames from now, by its place in WORDS. */
  const coming = (later: number) => Math.max(said.findLastIndex((at) => at <= (frame + later) / FPS), 0);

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

<section class="flex flex-col items-center gap-6 px-5 pt-6 pb-14 text-center md:pt-10">
  <div class="w-80 max-w-full" role="img" aria-label="A small black and white face, talking">
    <Bitmap frames={clips[star]!} at={frame} />
  </div>
  <p class="min-h-32 max-w-150 font-label text-speech md:min-h-24">
    {#each WORDS as word, i}<span class={{ "text-quiet": playing && frame / FPS < said[i]! }}>{word}</span>{" "}{/each}
  </p>
  <div class="flex gap-3">
    <Button href="#chat">Start a chat</Button>
    {#if said.length}
      <Button variant="outline" class="w-32 px-0" onclick={() => (playing = !playing)}>
        <Icon name={playing ? "pause" : "play"} />{playing ? "Pause" : "Play"}
      </Button>
    {/if}
  </div>
</section>

<main class="mx-auto flex max-w-page flex-col gap-5 px-5 pb-18">
  <h1 class="pixel-title">A face in very few pixels</h1>
  <p>
    A face says a lot that words leave out. This project asks whether a model can learn to do that with very little: 32 by
    32 pixels, each one black or white.
  </p>

  <h2 class="pixel-title mt-7">It draws while it talks</h2>
  <p>
    When you chat, a language model writes the reply. A second network follows along and draws a face to go with it, pixel
    by pixel.
  </p>
  <p>
    <em>No one tells it when to smile, blink or look away.</em> It learned that from recordings of people in conversation,
    redrawn as small faces like these.
  </p>

  <h2 class="pixel-title mt-7">One model, two heads</h2>
  <p>
    That second network is a second head on the language model. One head turns what the model is thinking into the next
    word. The other turns it into the next face.
  </p>
  <div class="my-4"><Heads frames={clips[star]!} at={frame} word={WORDS[coming(0)]!} {coming} /></div>
  <p>
    The word head reads the last layer. The face head reads layer 16, two thirds of the way through, along with its own
    last eight seconds, so that each face follows from the one before.
  </p>

  <h2 class="pixel-title mt-7">It can be somebody else</h2>
  <p>
    It can take on a character too, each drawn from a single starting picture and saying the same words. Pick one to put it
    at the top.
  </p>
  <ToggleGroup
    type="single"
    aria-label="Who is at the top"
    class="my-2 flex-wrap justify-center gap-2 md:justify-between"
    bind:value={() => CAST[star]!.id, (id) => id && (star = CAST.findIndex((c) => c.id === id))}
  >
    {#each CAST as { id, name }, i (id)}
      <ToggleGroupItem value={id} class="w-27 px-0.5 pt-2 pb-1 md:w-30">
        <span class="w-24"><Bitmap frames={clips[i]!} at={frame} /></span>{name}
      </ToggleGroupItem>
    {/each}
  </ToggleGroup>

  <h2 class="pixel-title mt-7">Look around</h2>
  <dl class="dots-t">
    {#each LOOK as { name, href, about }}
      <div class="dots-b flex flex-wrap gap-x-6 py-3.5">
        <dt class="w-34 shrink-0 font-label">
          <a {href} class="link">{name}</a>
        </dt>
        <dd class="flex-[1_1_280px]">{about}</dd>
      </div>
    {/each}
  </dl>
</main>

<SiteFooter
  columns={[
    { title: "Pages", links: pages },
    { title: "Code", links: [{ name: "GitHub", href: "https://github.com/cldixon/expressing-machines" }] },
  ]}
  note="Made of 1,024 pixels"
/>
