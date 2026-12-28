<script lang="ts">
	import { cn, type WithElementRef } from "$design/utils.js";
	import type { HTMLAttributes } from "svelte/elements";

	/** What somebody says, in a box with a stepped tail under its right corner. */
	let {
		ref = $bindable(null),
		class: className,
		children,
		...restProps
	}: WithElementRef<HTMLAttributes<HTMLDivElement>> = $props();
</script>

<div
	bind:this={ref}
	data-slot="bubble"
	class={cn("relative mb-4.5 flex w-fit max-w-110 min-w-0 flex-col", className)}
	{...restProps}
>
	{@render children?.()}
	<svg
		aria-hidden="true"
		width="18"
		height="18"
		viewBox="0 0 3 3"
		shape-rendering="crispEdges"
		class="absolute top-full right-0 fill-said"
	>
		<path d="M0 0h3v1h-3zM1 1h2v1h-2zM2 2h1v1h-1z" />
	</svg>
</div>
