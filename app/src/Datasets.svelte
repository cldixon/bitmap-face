<script lang="ts">
  /** What the faces learn from: a list by stage, and a page for each dataset with examples. */
  import Bitmap from "./Bitmap.svelte";
  import Example from "./Example.svelte";
  import { SignedOut, examples } from "./lib/api";
  import { DATASETS, STAGES, pictures } from "./lib/datasets";

  /** `id` is the dataset to show; without one, or with an unknown one, the list. */
  let { id, onsignedout }: { id?: string; onsignedout: () => void } = $props();

  const one = $derived(DATASETS.find((d) => d.id === id));
  const stage = $derived(STAGES.find((s) => s.id === one?.stage));
  const at = $derived(one ? DATASETS.indexOf(one) : -1);

  let tries = $state(0);
  const found = $derived.by(() => {
    tries;
    return one && examples(one.id);
  });
  $effect(() => {
    found?.catch((e) => e instanceof SignedOut && onsignedout());
  });
  $effect(() => {
    id;
    scrollTo(0, 0);
  });
</script>

{#snippet face(icon: string)}
  <span class="icon" aria-hidden="true"><Bitmap frames={pictures(icon)} at={0} /></span>
{/snippet}

{#if one}
  <main>
    <p><a href="#datasets">All datasets</a></p>
    <header>
      {@render face(one.icon)}
      <div>
        <h1>{one.name}</h1>
        <p>{one.about}</p>
      </div>
    </header>

    <dl class="summary">
      <div><dt>Stage</dt><dd>{stage!.title}. {stage!.about}</dd></div>
      <div><dt>Status</dt><dd><span class="status" data-status={one.status}>{one.status}</span></dd></div>
      <div><dt>{one.stage === "test" ? "Tests" : "Trains"}</dt><dd>{one.feeds}</dd></div>
      <div><dt>Goes in</dt><dd>{one.from}</dd></div>
      <div><dt>Comes out</dt><dd>{one.to}</dd></div>
      <div>
        <dt>{one.sources.length > 1 ? "Sources" : "Source"}</dt>
        <dd>
          {#each one.sources as { name, licence, url }}
            <span class="source">{#if url}<a href={url} target="_blank" rel="noreferrer">{name}</a>{:else}{name}{/if}, {licence}</span>
          {/each}
        </dd>
      </div>
    </dl>
    {#if one.note}<p class="note">{one.note}</p>{/if}

    <h2>How much</h2>
    <dl class="counts">
      {#each one.counts as [what, amount]}<div><dt>{what}</dt><dd>{amount}</dd></div>{/each}
    </dl>

    <h2>How it is made</h2>
    <ol>
      {#each one.steps as step}<li>{step}</li>{/each}
    </ol>

    <h2>Examples</h2>
    {#await found}
      <p>Loading…</p>
    {:then list}
      {#each list ?? [] as example (example)}
        <Example {example} />
      {:else}
        <p>No examples have been loaded for this one yet.</p>
      {/each}
    {:catch e}
      <p role="alert">{e.message}</p>
      <button onclick={() => tries++}>Try again</button>
    {/await}

    <nav aria-label="Other datasets">
      {#if DATASETS[at - 1]}<a href="#datasets/{DATASETS[at - 1]!.id}">Previous: {DATASETS[at - 1]!.name}</a>{/if}
      {#if DATASETS[at + 1]}<a class="next" href="#datasets/{DATASETS[at + 1]!.id}">Next: {DATASETS[at + 1]!.name}</a>{/if}
    </nav>
  </main>
{:else}
  <main>
    <h1>Datasets</h1>
    <p>
      What the faces learn from, in the order it is used. The conversations are recordings of real people, so only
      tracking numbers, a few seconds of their words and drawings are shown, never video or sound.
    </p>
    {#each STAGES as s}
      <section>
        <h2>{s.title}</h2>
        <p>{s.about}</p>
        <ul>
          {#each DATASETS.filter((d) => d.stage === s.id) as d}
            <li>
              <a href="#datasets/{d.id}">
                {@render face(d.icon)}
                <span class="what"><b>{d.name}</b><span>{d.about}</span></span>
                <span class="size">{d.size}<span class="status" data-status={d.status}>{d.status}</span></span>
              </a>
            </li>
          {/each}
        </ul>
      </section>
    {/each}
  </main>
{/if}

<style>
  main {
    max-width: 60rem;
    margin: 0 auto;
    padding: 0.5rem 1rem max(3rem, env(safe-area-inset-bottom));
    font-size: 0.875rem;
    overflow-wrap: break-word;
  }
  p {
    max-width: 44rem;
    margin: 0;
  }
  main > p a,
  dd a,
  nav a {
    color: inherit;
    text-underline-offset: 0.2em;
  }
  h1 {
    margin: 0;
    font-size: 1.5rem;
    line-height: 1.3;
  }
  h2 {
    margin: 2rem 0 0.25rem;
    font-size: 1.125rem;
  }
  .icon {
    flex: none;
    width: 64px;
    border: 1px solid var(--ink);
  }
  header {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin: 1rem 0 1.5rem;
  }
  header .icon {
    width: 96px;
  }

  ul {
    margin: 0.75rem 0 0;
    padding: 0;
    list-style: none;
    border-bottom: 1px solid var(--ink);
  }
  li a {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.6rem 0;
    border-top: 1px solid var(--ink);
    color: inherit;
    text-decoration: none;
  }
  li a:hover b {
    text-decoration: underline;
    text-underline-offset: 0.2em;
  }
  .what {
    flex: 1;
    min-width: 0;
  }
  .what > * {
    display: block;
  }
  .what b {
    font-size: 1rem;
  }
  .size {
    display: grid;
    justify-items: end;
    gap: 0.25rem;
    text-align: right;
  }
  .status {
    padding: 0 0.4rem;
    border: 1px solid var(--ink);
    white-space: nowrap;
  }
  /* What needs a second look is the one that is filled in. */
  .status[data-status="in progress"],
  .status[data-status="collecting"] {
    background: var(--ink);
    color: var(--paper);
  }

  dl {
    margin: 0;
  }
  dd {
    margin: 0;
  }
  .summary div {
    display: grid;
    grid-template-columns: 6.5rem 1fr;
    gap: 0.75rem;
    padding: 0.35rem 0;
    border-top: 1px solid var(--ink);
  }
  .summary {
    border-bottom: 1px solid var(--ink);
  }
  dt {
    font-weight: bold;
  }
  .source {
    display: block;
  }
  .note {
    margin-top: 1rem;
  }
  .counts {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr));
    gap: 1rem;
    margin-top: 0.5rem;
  }
  .counts div {
    display: flex;
    flex-direction: column-reverse;
    justify-content: flex-end;
  }
  .counts dt {
    font-weight: normal;
  }
  .counts dd {
    font-size: 1.125rem;
    font-weight: bold;
  }
  ol {
    max-width: 44rem;
    margin: 0.5rem 0 0;
    padding-left: 1.75rem;
  }
  ol li + li {
    margin-top: 0.4rem;
  }
  nav {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 2rem;
    margin-top: 2.5rem;
  }
  .next {
    margin-left: auto;
  }
  @media (max-width: 36rem) {
    li a {
      flex-wrap: wrap;
      gap: 0.4rem 0.75rem;
      align-items: start;
    }
    .size {
      display: flex;
      flex-basis: 100%;
      align-items: center;
      justify-content: space-between;
      text-align: left;
    }
  }
</style>
