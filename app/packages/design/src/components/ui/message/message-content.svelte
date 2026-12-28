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
	data-slot="message-content"
	class={cn("flex w-full min-w-0 flex-col gap-0.5 wrap-anywhere whitespace-pre-wrap", className)}
	{...restProps}
>
	{@render children?.()}
</div>
