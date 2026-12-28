<script lang="ts">
  import { SiteHeader } from "@expressing-machines/design";
  import Annotate from "./Annotate.svelte";
  import Chat from "./Chat.svelte";
  import Compare from "./Compare.svelte";
  import Datasets from "./Datasets.svelte";
  import Intro from "./Intro.svelte";
  import SignIn from "./SignIn.svelte";
  import { type Message, signedIn } from "./lib/api";

  const NAME = "Expressing Machines";
  let access = $state<"loading" | "out" | "in">("loading");
  let page = $state(location.hash);
  // Kept here, so that a look at the other page does not end the conversation.
  let messages = $state<Message[]>([]);
  /** The header's height, which the pages that fill the screen leave for it. It is 0 while it is hidden. */
  let header = $state(0);

  signedIn().then(
    (yes) => (access = yes ? "in" : "out"),
    () => (access = "out"),
  );
  /** A dataset has a page of its own, under #datasets/ and its id. */
  const datasets = $derived(page === "#datasets" || page.startsWith("#datasets/"));
  /** Where the address leads without a page in it. */
  const intro = $derived(!["#chat", "#annotate", "#compare"].includes(page) && !datasets);
  const pages = $derived([
    { name: "Chat", href: "#chat", current: page === "#chat" },
    { name: "Annotate", href: "#annotate", current: page === "#annotate" },
    { name: "Compare", href: "#compare", current: page === "#compare" },
    { name: "Datasets", href: "#datasets", current: datasets },
  ]);
  const onsignedout = () => (access = "out");
</script>

<svelte:window onhashchange={() => (page = location.hash)} />

{#if access === "in"}
  <div bind:offsetHeight={header} class="pt-[env(safe-area-inset-top)]"><SiteHeader name={NAME} {pages} /></div>
  {#if intro}
    <Intro {pages} />
  {:else if page === "#chat"}
    <Chat bind:messages {onsignedout} above={header} />
  {:else}
    <div class="before" style:--header="{header}px">
      {#if page === "#annotate"}
        <Annotate {onsignedout} />
      {:else if page === "#compare"}
        <Compare {onsignedout} />
      {:else}
        <Datasets id={page.split("/")[1]} {onsignedout} />
      {/if}
    </div>
  {/if}
{:else if access === "out"}
  <SiteHeader name={NAME} pages={[]} />
  <SignIn onsignedin={() => (access = "in")} />
{/if}
