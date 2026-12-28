<script lang="ts">
	import { cn, type WithElementRef, type WithoutChildren } from "$design/utils.js";
	import type { HTMLTextareaAttributes } from "svelte/elements";

	/** One line high until more is written, and then as high as its `max-h-` lets it be. */
	let {
		ref = $bindable(null),
		value = $bindable(),
		class: className,
		"data-slot": dataSlot = "textarea",
		...restProps
	}: WithoutChildren<WithElementRef<HTMLTextareaAttributes>> = $props();

	// For browsers that can't fit a field to what is in it by themselves.
	$effect(() => {
		void value;
		if (!ref || CSS.supports("field-sizing", "content")) return;
		ref.style.height = "auto";
		ref.style.height = `${ref.scrollHeight + ref.offsetHeight - ref.clientHeight}px`;
	});
</script>

<textarea
	bind:this={ref}
	data-slot={dataSlot}
	rows="1"
	class={cn(
		"line field-sizing-content block w-full min-w-0 resize-none bg-paper px-3.5 py-2 font-label text-label text-ink placeholder:text-quiet disabled:opacity-40",
		className
	)}
	bind:value
	{...restProps}></textarea>
