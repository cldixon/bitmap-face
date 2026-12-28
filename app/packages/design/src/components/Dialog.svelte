<script lang="ts">
  /**
   * A box over a page that waits for it, which fades. What is `above` it, in pixels, can still be used, so that a
   * visitor can go somewhere else. The page below should be `inert`. Escape closes it.
   */
  import { Dialog } from "bits-ui";
  import type { Snippet } from "svelte";

  /** `title` is for screen readers: what is in the box should speak for itself. */
  let {
    title,
    above = 0,
    onclose,
    children,
  }: { title: string; above?: number; onclose: () => void; children: Snippet } = $props();
</script>

<Dialog.Root open onOpenChange={(open) => open || onclose()}>
  <Dialog.Portal>
    <Dialog.Overlay class="fixed inset-x-0 bottom-0 bg-paper/80" style="top: {above}px" />
    <Dialog.Content
      trapFocus={false}
      preventBodyPointerEvents={false}
      interactOutsideBehavior="ignore"
      aria-describedby={undefined}
      class="line fixed left-1/2 w-[min(460px,calc(100vw-34px))] -translate-x-1/2 bg-paper p-6 outline-none md:p-7"
      style="top: calc({above}px + clamp(12px, 24svh - 40px, 240px))"
    >
      <Dialog.Title class="sr-only">{title}</Dialog.Title>
      {@render children()}
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
