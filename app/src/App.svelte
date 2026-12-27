<script lang="ts">
  import Annotate from "./Annotate.svelte";
  import Chat from "./Chat.svelte";
  import Compare from "./Compare.svelte";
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
  const onsignedout = () => (access = "out");
</script>

<svelte:window onhashchange={() => (page = location.hash)} />

{#if access === "in"}
  <nav>
    <a href="#chat" aria-current={page !== "#annotate" && page !== "#compare" ? "page" : undefined}>Chat</a>
    <a href="#annotate" aria-current={page === "#annotate" ? "page" : undefined}>Annotate</a>
    <a href="#compare" aria-current={page === "#compare" ? "page" : undefined}>Compare</a>
  </nav>
  {#if page === "#annotate"}
    <Annotate {onsignedout} />
  {:else if page === "#compare"}
    <Compare {onsignedout} />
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
    gap: 1.5rem;
    height: var(--nav);
  }
  a {
    padding: 0.5rem;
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
