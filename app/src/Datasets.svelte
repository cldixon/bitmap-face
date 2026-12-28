<script lang="ts">
  /** What the faces learn from: a list by stage, and a page for each dataset with examples. */
  import { Button } from "@expressing-machines/design";
  import Bitmap from "./Bitmap.svelte";
  import Example from "./Example.svelte";
  import { examples } from "./lib/api";
  import { DATASETS, STAGES, pictures } from "./lib/datasets";

  /** `id` is the dataset to show; without one, or with an unknown one, the list. */
  let { id }: { id?: string } = $props();

  const one = $derived(DATASETS.find((d) => d.id === id));
  const stage = $derived(STAGES.find((s) => s.id === one?.stage));
  const at = $derived(one ? DATASETS.indexOf(one) : -1);

  let tries = $state(0);
  const found = $derived.by(() => {
    tries;
    return one && examples(one.id);
  });
  $effect(() => {
    id;
    scrollTo(0, 0);
  });

  const capital = (text: string) => text[0]!.toUpperCase() + text.slice(1);
  const LINK = "pressable text-link underline underline-offset-4";
</script>

{#snippet fact(name: string, value: string)}
  <div class="dots-b py-2 md:flex md:gap-6">
    <dt class="font-label text-label leading-8.5 md:w-30 md:shrink-0">{name}</dt>
    <dd>{value}</dd>
  </div>
{/snippet}

{#if one}
  <main class="mx-auto flex max-w-wide flex-col gap-10 px-5 pt-3 pb-18">
    <header class="flex flex-col gap-5">
      <a href="#datasets" class="{LINK} self-start font-label text-note">All datasets</a>
      <div class="flex items-center gap-4 md:gap-6">
        <span class="w-16 shrink-0 md:w-24" aria-hidden="true"><Bitmap frames={pictures(one.icon)} at={0} /></span>
        <div class="flex flex-col gap-1">
          <h1 class="pixel-title">{one.name}</h1>
          <p class="leading-7.5">{one.about}</p>
        </div>
      </div>
    </header>

    <dl class="dots-t">
      {@render fact("Stage", `${stage!.title}. ${stage!.about}`)}
      {@render fact("Status", capital(one.status))}
      {@render fact(one.stage === "test" ? "Tests" : "Trains", one.feeds)}
      {@render fact("Goes in", one.from)}
      {@render fact("Comes out", one.to)}
      <div class="dots-b py-2 md:flex md:gap-6">
        <dt class="font-label text-label leading-8.5 md:w-30 md:shrink-0">{one.sources.length > 1 ? "Sources" : "Source"}</dt>
        <dd class="flex flex-col gap-2">
          {#each one.sources as { name, licence, url, credit }}
            <div>
              {#if url}<a href={url} target="_blank" rel="noreferrer" class={LINK}>{name}</a>{:else}{name}{/if}{#if licence}, <a
                  href={licence.url} target="_blank" rel="noreferrer" class={LINK}>{licence.name}</a
                >{/if}
              {#if credit}<p class="leading-7.5 text-quiet">{credit}</p>{/if}
            </div>
          {/each}
        </dd>
      </div>
    </dl>
    {#if one.note}<p>{one.note}</p>{/if}

    <section class="flex flex-col gap-3">
      <h2 class="pixel-title">How much</h2>
      <dl class="grid grid-cols-2 gap-5 md:grid-cols-3">
        {#each one.counts as [what, amount]}
          <div class="flex flex-col-reverse justify-end font-label">
            <dt class="text-note text-quiet">{what}</dt>
            <dd class="text-speech">{amount}</dd>
          </div>
        {/each}
      </dl>
    </section>

    <section class="flex flex-col gap-3">
      <h2 class="pixel-title">How it is made</h2>
      <ol class="flex flex-col gap-3">
        {#each one.steps as step, i}
          <li class="flex gap-4"><span class="w-5 shrink-0 font-label text-label leading-8.5" aria-hidden="true">{i + 1}</span>{step}</li>
        {/each}
      </ol>
    </section>

    <section class="flex flex-col gap-4">
      <h2 class="pixel-title">Examples</h2>
      {#await found}
        <p class="font-label text-label text-quiet">Loading…</p>
      {:then list}
        {#each list ?? [] as example (example)}
          <Example {example} />
        {:else}
          <p>No examples have been loaded for this one yet.</p>
        {/each}
      {:catch e}
        <p role="alert">{e.message}</p>
        <Button variant="outline" class="self-start" onclick={() => tries++}>Try again</Button>
      {/await}
    </section>

    <nav aria-label="Other datasets" class="flex flex-wrap justify-between gap-x-8 gap-y-3 font-label text-note">
      {#if DATASETS[at - 1]}<a class={LINK} href="#datasets/{DATASETS[at - 1]!.id}">Previous: {DATASETS[at - 1]!.name}</a>{/if}
      {#if DATASETS[at + 1]}<a class="{LINK} ml-auto" href="#datasets/{DATASETS[at + 1]!.id}">Next: {DATASETS[at + 1]!.name}</a>{/if}
    </nav>
  </main>
{:else}
  <main class="mx-auto flex max-w-wide flex-col gap-12 px-5 pt-6 pb-18 md:pt-10">
    <div class="flex max-w-160 flex-col gap-4">
      <h1 class="pixel-title">What the faces learn from</h1>
      <p>
        In the order it is used. The conversations are recordings of real people, so only a few seconds of their words and
        drawings are shown, never video or sound.
      </p>
    </div>
    {#each STAGES as s}
      <section class="flex flex-col gap-4">
        <div class="flex flex-col gap-1">
          <h2 class="pixel-title">{s.title}</h2>
          <p>{s.about}</p>
        </div>
        <ul class="dots-t">
          {#each DATASETS.filter((d) => d.stage === s.id) as d}
            <li class="dots-b">
              <a href="#datasets/{d.id}" class="group flex items-start gap-4 py-3 md:items-center md:gap-5">
                <span class="w-16 shrink-0" aria-hidden="true"><Bitmap frames={pictures(d.icon)} at={0} /></span>
                <span class="flex min-w-0 flex-1 flex-col md:flex-row md:items-center md:gap-5">
                  <span class="flex-1">
                    <span class="font-label text-label text-link underline underline-offset-4 group-hover:bg-link group-hover:text-paper">{d.name}</span>
                    <span class="block leading-7.5">{d.about}</span>
                  </span>
                  <span class="font-label text-note text-quiet">{d.size}, {d.status}</span>
                </span>
              </a>
            </li>
          {/each}
        </ul>
      </section>
    {/each}
  </main>
{/if}
