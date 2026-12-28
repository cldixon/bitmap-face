<script lang="ts">
	import { cn, type WithElementRef } from "$design/utils.js";
	import type { HTMLInputAttributes } from "svelte/elements";

	let {
		ref = $bindable(null),
		value = $bindable(),
		class: className,
		"data-slot": dataSlot = "input",
		...restProps
	}: WithElementRef<HTMLInputAttributes, HTMLInputElement> = $props();
</script>

<input
	bind:this={ref}
	data-slot={dataSlot}
	class={cn(
		"line h-12 w-full min-w-0 bg-paper px-3.5 font-label text-label text-ink placeholder:text-quiet disabled:opacity-40",
		className
	)}
	bind:value
	{...restProps}
/>
