<script lang="ts">
  /**
   * How the model is put together, as it runs: a language model's layers, with one head for words at the end of them
   * and one for the face part of the way up. The face and the word are those of the clip at the top of the page. The
   * pixels in the layers are made up, and change with each word.
   *
   * True to bitmap_face/express/perform.py: the face reads layer LAYER of 24, and sees its own last eight seconds.
   */
  let { frames, at, word, coming }: {
    frames: Uint8Array;
    at: number;
    /** The word being said. */
    word: string;
    /** Which word there will be so many frames from now, by number: a word is in the first layers before it is said. */
    coming: (later: number) => number;
  } = $props();

  const LAYERS = 24;
  const LAYER = 16;
  /** Layers that a word goes through in one frame. */
  const PACE = 6;
  /** Room on both sides of the layer that the face reads. */
  const apart = (layer: number, room: number) => (layer >= LAYER ? room : 0) + (layer > LAYER ? room : 0);

  /** Whether a pixel is on: by chance, but always the same for the same word. */
  function lit(word: number, layer: number, cell: number): boolean {
    let h = Math.imul(word + 1, 0x9e3779b1) ^ Math.imul(layer, 0x85ebca6b) ^ Math.imul(cell + 1, 0xc2b2ae35);
    h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
    h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
    // Fuller where the face reads, to be seen.
    return ((h ^ (h >>> 15)) >>> 0) % 100 < (layer === LAYER ? 60 : 38);
  }
  const layers = $derived(
    Array.from({ length: LAYERS }, (_, i) => ({ layer: i + 1, word: coming((LAYERS - 1 - i) / PACE) })),
  );

  /** The black pixels of the frame, as one shape 32 wide. */
  const face = $derived.by(() => {
    const start = Math.min(at, frames.length / 128 - 1) * 128;
    let d = "";
    for (let p = 0; p < 1024; p++)
      if ((frames[start + (p >> 3)]! >> (7 - (p & 7))) & 1) d += `M${p & 31} ${p >> 5}h1v1h-1z`;
    return d;
  });

  const ALT =
    "A diagram. Your message goes through the 24 layers of a language model. The word head reads the last layer and gives the next word. The face head reads layer 16, and its own last 8 seconds, and gives the next face.";
</script>

{#snippet tip(x: number, y: number, turn = 0)}
  <path class="fill-ink" d="M0-1h-3v-2h-3v-2h-3v10h3v-2h3v-2h3z" transform="translate({x} {y}) rotate({turn})" />
{/snippet}
{#snippet pixel(on: boolean, layer: number, x: number, y: number, size: number)}
  <rect {x} {y} width={size} height={size} class={!on ? "fill-said" : layer === LAYER ? "fill-ink" : "fill-quiet"} />
{/snippet}
{#snippet head(name: string, x: number, y: number)}
  <rect x={x - 54} y={y - 19} width="108" height="38" class="fill-paper stroke-ink" stroke-width="2" />
  <text {x} y={y + 5} text-anchor="middle">{name}</text>
{/snippet}
{#snippet message(x: number, y: number)}
  <rect x={x - 36} y={y - 18} width="72" height="36" class="fill-said" />
  <text {x} y={y + 5} text-anchor="middle">Hi Bit</text>
{/snippet}

<!-- Each is drawn at the size it is shown, so that its lines and letters are those of the page. -->
<svg viewBox="0 0 640 300" width="640" class="hidden md:block" role="img" aria-label={ALT}>
  {@render message(36, 76)}
  <path class="wire" d="M76 76H90" />
  {@render tip(93, 76)}

  <text x="96" y="18">Language model, 24 layers</text>
  {#each layers as { layer, word }}
    {#each { length: 8 }, cell}
      {@render pixel(lit(word, layer, cell), layer, 85 + layer * 11 + apart(layer, 6), 34 + cell * 11, 8)}
    {/each}
  {/each}

  <path class="wire" d="M374 76H390M502 76H536" />
  {@render tip(393, 76)}
  {@render head("Word head", 448, 76)}
  {@render tip(539, 76)}
  <text x="592" y="83" text-anchor="middle" class="said">{word}</text>

  <path class="wire" d="M271 124V212H390M502 212H536" />
  <text x="258" y="174" text-anchor="end">Layer 16</text>
  {@render tip(393, 212)}
  {@render head("Face head", 448, 212)}
  {@render tip(539, 212)}
  <path class="fill-ink" d={face} transform="translate(544 164) scale(3)" />
  <path class="wire past" d="M592 266V288H448V238" />
  {@render tip(448, 233, -90)}
  <text x="434" y="293" text-anchor="end">Its last 8 seconds</text>
</svg>

<svg viewBox="0 0 320 460" width="320" class="mx-auto max-w-full md:hidden" role="img" aria-label={ALT}>
  {@render message(63, 18)}
  <path class="wire" d="M63 40V53" />
  {@render tip(63, 56, 90)}

  <text x="142" y="73">Language model,</text>
  <text x="142" y="95">24 layers</text>
  {#each layers as { layer, word }}
    {#each { length: 16 }, cell}
      {@render pixel(lit(word, layer, cell), layer, cell * 8, 52 + layer * 8 + apart(layer, 4), 6)}
    {/each}
  {/each}

  <path class="wire" d="M63 263V289M63 333V355" />
  {@render tip(63, 293, 90)}
  {@render head("Word head", 63, 314)}
  {@render tip(63, 359, 90)}
  <text x="63" y="386" text-anchor="middle" class="said">{word}</text>

  <path class="wire" d="M131 187H258V289M258 333V355" />
  <text x="142" y="176">Layer 16</text>
  {@render tip(258, 293, 90)}
  {@render head("Face head", 258, 314)}
  {@render tip(258, 359, 90)}
  <path class="fill-ink" d={face} transform="translate(210 364) scale(3)" />
  <path class="wire past" d="M206 412H164V314H198" />
  {@render tip(203, 314)}
  <text x="164" y="436" text-anchor="middle">Its last</text>
  <text x="164" y="456" text-anchor="middle">8 seconds</text>
</svg>

<style>
  svg {
    shape-rendering: crispEdges;
  }
  text {
    font: var(--text-tag) var(--font-label);
    fill: var(--color-ink);
  }
  .said {
    font-size: var(--text-label);
  }
  .wire {
    fill: none;
    stroke: var(--color-ink);
    stroke-width: 2;
  }
  /* As the dotted lines are elsewhere. */
  .past {
    stroke-dasharray: 2 2;
  }
</style>
