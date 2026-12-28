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
	data-slot="message-avatar"
	class={cn(
		"size-16 shrink-0 self-start",
		className
	)}
	{...restProps}
>
	{@render children?.()}
</div>
