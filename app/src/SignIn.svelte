<script lang="ts">
  import { Button } from "@expressing-machines/design";
  import { signIn } from "./lib/api";

  let { onsignedin }: { onsignedin: () => void } = $props();
  let password = $state("");
  let error = $state("");
  let busy = $state(false);

  async function submit(event: SubmitEvent) {
    event.preventDefault();
    busy = true;
    error = "";
    try {
      await signIn(password);
      onsignedin();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      busy = false;
    }
  }
</script>

<form onsubmit={submit} class="mx-auto mt-[18vh] flex max-w-110 flex-col gap-2 px-5 font-label text-label">
  <label for="password">Password</label>
  <div class="flex gap-2.5">
    <input
      id="password"
      type="password"
      autocomplete="current-password"
      class="line min-w-0 flex-1 bg-paper px-3.5"
      bind:value={password}
    />
    <Button type="submit" disabled={busy || !password}>Enter</Button>
  </div>
  <p role="alert">{error}</p>
</form>
