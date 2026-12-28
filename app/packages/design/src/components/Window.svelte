<script lang="ts">
  /**
   * A window over a page that waits for it, as on an early Macintosh. What is `above` it, in pixels, can still be
   * used, so that a visitor can go somewhere else. The page below should be `inert`.
   */
  import { Dialog } from "bits-ui";
  import type { Snippet } from "svelte";

  let {
    title,
    above = 0,
    onclose,
    children,
  }: { title: string; above?: number; onclose: () => void; children: Snippet } = $props();
</script>

{#snippet stripes()}
  <span class="h-5 min-w-4 flex-1 bg-[repeating-linear-gradient(var(--color-ink)_0_2px,transparent_2px_6px)]" aria-hidden="true"></span>
{/snippet}

<Dialog.Root open onOpenChange={(open) => open || onclose()}>
  <Dialog.Portal>
    <Dialog.Overlay class="greyed fixed inset-x-0 bottom-0" style="top: {above}px" />
    <Dialog.Content
      trapFocus={false}
      preventBodyPointerEvents={false}
      interactOutsideBehavior="ignore"
      aria-describedby={undefined}
      class="line fixed left-1/2 w-[min(460px,calc(100vw-24px))] -translate-x-1/2 bg-paper outline-none"
      style="top: calc({above}px + clamp(12px, 24svh - 40px, 240px))"
    >
      <div class="flex h-11 items-center gap-2.5 border-b-2 border-ink px-2">
        {@render stripes()}
        <Dialog.Title class="font-label text-label">{title}</Dialog.Title>
        {@render stripes()}
        <!-- Small to look at and large to press. First on the left, and last for the keyboard. -->
        <Dialog.Close class="group -order-1 -m-2 grid size-11 place-items-center" aria-label="Close">
          <span class="line pressable size-5 bg-paper group-active:bg-link"></span>
        </Dialog.Close>
      </div>
      {@render children()}
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
