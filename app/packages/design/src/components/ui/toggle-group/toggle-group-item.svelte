<script lang="ts">
	import { ToggleGroup as ToggleGroupPrimitive } from "bits-ui";
	import { cn } from "$design/utils.js";

	let {
		ref = $bindable(null),
		value = $bindable(),
		class: className,
		...restProps
	}: ToggleGroupPrimitive.ItemProps = $props();
</script>

<!-- The one picked has a line around it; the others keep the room for one. -->
<ToggleGroupPrimitive.Item
	bind:ref
	data-slot="toggle-group-item"
	class={cn(
		"flex shrink-0 flex-col items-center border-2 border-transparent bg-paper font-label text-tag text-ink data-[state=on]:border-ink disabled:cursor-default disabled:opacity-40 [@media(hover:hover)]:hover:enabled:border-link",
		className
	)}
	{value}
	{...restProps}
/>
