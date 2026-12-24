<script lang="ts">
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

<form onsubmit={submit}>
  <label for="password">Password</label>
  <div>
    <input id="password" type="password" autocomplete="current-password" bind:value={password} />
    <button disabled={busy || !password}>Enter</button>
  </div>
  <p role="alert">{error}</p>
</form>

<style>
  form {
    max-width: 24rem;
    margin: 25vh auto 0;
    padding: 0 1rem;
  }
  div {
    display: flex;
    gap: 0.5rem;
    margin-top: 0.5rem;
  }
</style>
