<script lang="ts">
  type Link = { name: string; href: string };
  let { columns, note }: { columns: { title: string; links: Link[] }[]; note: string } = $props();
</script>

<footer
  class="dots-t flex flex-wrap gap-x-18 gap-y-7 px-4.25 pt-8 pb-[max(40px,env(safe-area-inset-bottom))] font-label text-note md:px-8"
>
  {#each columns as { title, links }}
    <div class="flex flex-col gap-1">
      <span class="text-quiet">{title}</span>
      {#each links as { name, href }}<a {href} class="pressable -mx-1 px-1 py-0.75">{name}</a>{/each}
    </div>
  {/each}
  <span class="ml-auto self-end text-quiet">{note}</span>
</footer>
