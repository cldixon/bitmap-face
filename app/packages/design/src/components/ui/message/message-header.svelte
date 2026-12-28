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
	data-slot="message-header"
	class={cn("font-label text-label leading-6", className)}
	{...restProps}
>
	{@render children?.()}
</div>
