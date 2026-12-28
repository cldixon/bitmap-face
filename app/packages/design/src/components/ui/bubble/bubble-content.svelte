<script lang="ts">
	import { cn, type WithElementRef } from "$design/utils.js";
	import type { HTMLAttributes } from "svelte/elements";

	let {
		ref = $bindable(null),
		class: className,
		children,
		...restProps
	}: WithElementRef<HTMLAttributes<HTMLDivElement>> = $props();
</script>

<div
	bind:this={ref}
	data-slot="bubble-content"
	class={cn("bg-said px-4.5 py-3 font-label text-label text-ink wrap-anywhere whitespace-pre-wrap", className)}
	{...restProps}
>
	{@render children?.()}
</div>
