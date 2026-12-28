<script lang="ts">
	import Icon from "$design/icons/Icon.svelte";
	import { cn, type WithElementRef } from "$design/utils.js";
	import type { HTMLSelectAttributes } from "svelte/elements";

	let {
		ref = $bindable(null),
		value = $bindable(),
		class: className,
		children,
		...restProps
	}: WithElementRef<HTMLSelectAttributes, HTMLSelectElement> = $props();
</script>

<div
	class={cn("relative w-fit max-w-full min-w-0 has-[select:disabled]:opacity-40", className)}
	data-slot="native-select-wrapper"
>
	<select
		bind:value
		bind:this={ref}
		data-slot="native-select"
		class="line h-12 w-full min-w-0 cursor-pointer appearance-none truncate bg-paper pr-10 pl-3 font-label text-nav text-ink disabled:cursor-default"
		{...restProps}
	>
		{@render children?.()}
	</select>
	<span class="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2" data-slot="native-select-icon">
		<Icon name="chevron-down" />
	</span>
</div>
