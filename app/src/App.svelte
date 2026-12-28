<script lang="ts">
  import { SiteHeader } from "@expressing-machines/design";
  import Annotate from "./Annotate.svelte";
  import Chat from "./Chat.svelte";
  import Datasets from "./Datasets.svelte";
  import Intro from "./Intro.svelte";
  import SignIn from "./SignIn.svelte";
  import { type Message, signedIn } from "./lib/api";

  const NAME = "Expressing Machines";
  /** Whether the password has been given, which only Chat and Annotations need. */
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
  const chat = $derived(page === "#chat");
  // It was called Annotate, so that address still leads there.
  const annotate = $derived(page === "#annotations" || page === "#annotate");
  const pages = $derived([
    { name: "Chat", href: "#chat", current: chat },
    { name: "Annotations", href: "#annotations", current: annotate },
    { name: "Datasets", href: "#datasets", current: datasets },
  ]);
  /** Home is the address with nothing after it. #intro was its name once, and still leads there. */
  function arrive() {
    page = location.hash;
    if (page === "#intro") history.replaceState(null, "", location.pathname + location.search);
  }
  /** Goes there without loading the site again, which would end the conversation. */
  function home() {
    if (location.hash) history.pushState(null, "", location.pathname + location.search);
    page = "";
    scrollTo(0, 0);
  }
  arrive();
  const onsignedout = () => (access = "out");
</script>

<svelte:window onhashchange={arrive} />

<div bind:offsetHeight={header} class="pt-[env(safe-area-inset-top)]"><SiteHeader name={NAME} {pages} onhome={home} /></div>

{#if chat || annotate}
  <!-- Without the password they are only there to be seen. -->
  <div inert={access !== "in"}>
    {#if chat}
      <Chat bind:messages {onsignedout} above={header} />
    {:else}
      {#key access === "in"}
        <Annotate locked={access !== "in"} {onsignedout} above={header} />
      {/key}
    {/if}
  </div>
  {#if access === "out"}
    <SignIn
      what={chat ? "Chatting with Bit" : "Data annotation"}
      above={header}
      onsignedin={() => (access = "in")}
      onclose={home}
    />
  {/if}
{:else if datasets}
  <Datasets id={page.split("/")[1]} />
{:else}
  <!-- Also where the address leads without a page in it. -->
  <Intro {pages} />
{/if}
