<script lang="ts">
  import Annotate from "./Annotate.svelte";
  import Chat from "./Chat.svelte";
  import Compare from "./Compare.svelte";
  import Datasets from "./Datasets.svelte";
  import Intro from "./Intro.svelte";
  import SignIn from "./SignIn.svelte";
  import { type Message, signedIn } from "./lib/api";

  let access = $state<"loading" | "out" | "in">("loading");
  let page = $state(location.hash);
  // Kept here, so that a look at the other page does not end the conversation.
  let messages = $state<Message[]>([]);

  signedIn().then(
    (yes) => (access = yes ? "in" : "out"),
    () => (access = "out"),
  );
  /** A dataset has a page of its own, under #datasets/ and its id. */
  const datasets = $derived(page === "#datasets" || page.startsWith("#datasets/"));
  /** Where the address leads without a page in it. */
  const intro = $derived(!["#chat", "#annotate", "#compare"].includes(page) && !datasets);
  const onsignedout = () => (access = "out");
</script>

<svelte:window onhashchange={() => (page = location.hash)} />

{#if access === "in"}
  <nav>
    <a href="#intro" aria-current={intro ? "page" : undefined}>Intro</a>
    <a href="#chat" aria-current={page === "#chat" ? "page" : undefined}>Chat</a>
    <a href="#annotate" aria-current={page === "#annotate" ? "page" : undefined}>Annotate</a>
    <a href="#compare" aria-current={page === "#compare" ? "page" : undefined}>Compare</a>
    <a href="#datasets" aria-current={datasets ? "page" : undefined}>Datasets</a>
  </nav>
  {#if intro}
    <Intro />
  {:else if page === "#annotate"}
    <Annotate {onsignedout} />
  {:else if page === "#compare"}
    <Compare {onsignedout} />
  {:else if datasets}
    <Datasets id={page.split("/")[1]} {onsignedout} />
  {:else}
    <Chat bind:messages {onsignedout} />
  {/if}
{:else if access === "out"}
  <SignIn onsignedin={() => (access = "in")} />
{/if}

<style>
  nav {
    display: flex;
    align-items: end;
    justify-content: center;
    /* Five links on one line of the narrowest phone. */
    gap: clamp(0rem, 6vw - 1.1rem, 1.5rem);
    height: var(--nav);
    font-size: min(1rem, 3.6vw);
  }
  a {
    padding: 0.5rem clamp(0.2rem, 1.5vw, 0.5rem);
    color: inherit;
    text-decoration: none;
  }
  :global(.typing) a {
    display: none;
  }
  a[aria-current] {
    text-decoration: underline;
    text-decoration-thickness: 2px;
    text-underline-offset: 0.3em;
  }
</style>
