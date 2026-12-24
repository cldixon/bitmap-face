<script lang="ts">
  import Chat from "./Chat.svelte";
  import SignIn from "./SignIn.svelte";
  import { signedIn } from "./lib/api";

  let view = $state<"loading" | "sign-in" | "chat">("loading");

  signedIn().then(
    (yes) => (view = yes ? "chat" : "sign-in"),
    () => (view = "sign-in"),
  );
</script>

{#if view === "chat"}
  <Chat onsignedout={() => (view = "sign-in")} />
{:else if view === "sign-in"}
  <SignIn onsignedin={() => (view = "chat")} />
{/if}
