<script lang="ts">
  /** The name at the left, which leads home, and the pages at the far right. */
  type Page = { name: string; href: string; current: boolean };
  let { name, href = "/", pages, onhome }: {
    name: string;
    href?: string;
    pages: Page[];
    /** Goes home in place of the link, unless it is being opened somewhere else. */
    onhome?: () => void;
  } = $props();

  function go(event: MouseEvent) {
    if (!onhome || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    onhome();
  }
</script>

<header class="flex flex-wrap items-center justify-between gap-x-6 gap-y-1 px-3 py-3.5 font-label md:pr-4.75 md:pl-7.75">
  <a {href} onclick={go} class="pixel-title nav-link px-1.25 leading-11 whitespace-nowrap">{name}</a>
  <nav aria-label="Pages" class="flex flex-wrap text-note leading-6 md:text-nav">
    {#each pages as { name, href, current }}
      <a
        {href}
        aria-current={current ? "page" : undefined}
        class="nav-link px-1.5 py-2.5 md:px-3">{name}</a
      >
    {/each}
  </nav>
</header>
