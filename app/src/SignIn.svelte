<script lang="ts">
  /** Asks for the password. It is the server that keeps others out, by refusing whatever needs one. */
  import { Button, Input, Window } from "@expressing-machines/design";
  import { onMount } from "svelte";
  import { signIn } from "./lib/api";

  /** `what` needs it, and `above` is the height of the header, in pixels. */
  let { what, above, onsignedin, onclose }: { what: string; above: number; onsignedin: () => void; onclose: () => void } =
    $props();
  let password = $state("");
  let error = $state("");
  let busy = $state(false);
  let field = $state<HTMLInputElement | null>(null);

  // After the window has taken the focus for itself.
  onMount(() => {
    const later = setTimeout(() => field?.focus());
    return () => clearTimeout(later);
  });

  async function submit(event: SubmitEvent) {
    event.preventDefault();
    busy = true;
    error = "";
    try {
      await signIn(password);
      onsignedin();
    } catch (e) {
      error = `${(e as Error).message}.`.replace(/^./, (c) => c.toUpperCase());
      field?.select();
    } finally {
      busy = false;
    }
  }
</script>

<Window title="Password" {above} {onclose}>
  <form onsubmit={submit} class="flex flex-col gap-5 p-6">
    <p class="leading-8">{what} needs a password for now. Home and Datasets are open to everyone.</p>
    <div class="flex gap-2.5">
      <Input
        type="password"
        aria-label="Password"
        aria-invalid={!!error}
        autocomplete="current-password"
        class="flex-1"
        bind:ref={field}
        bind:value={password}
      />
      <Button type="submit" disabled={busy || !password}>Enter</Button>
    </div>
    <p role="alert" class="font-label text-note empty:hidden">{error}</p>
  </form>
</Window>
