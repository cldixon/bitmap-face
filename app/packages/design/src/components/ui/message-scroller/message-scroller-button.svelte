<script lang="ts">
	import { MessageScroller as MessageScrollerPrimitive } from "@shadcn-svelte/primitives/message-scroller";
	import Icon from "$design/icons/Icon.svelte";
	import { Button } from "$design/components/ui/button/index.js";
	import type { ButtonSize, ButtonVariant } from "$design/components/ui/button/index.js";
	import { cn } from "$design/utils.js";

	let {
		ref = $bindable(null),
		direction = "end",
		class: className,
		children,
		child: childProp,
		variant = "outline",
		size = "icon",
		...restProps
	}: MessageScrollerPrimitive.ButtonProps & {
		variant?: ButtonVariant;
		size?: ButtonSize;
	} = $props();
</script>

<MessageScrollerPrimitive.Button
	bind:ref
	data-slot="message-scroller-button"
	data-direction={direction}
	data-variant={variant}
	data-size={size}
	{direction}
	class={cn(
		"absolute left-1/2 -translate-x-1/2 data-[active=false]:hidden data-[direction=end]:bottom-3 data-[direction=start]:top-3 data-[direction=start]:[&_svg]:rotate-180",
		className
	)}
	{...restProps}
>
	{#snippet child(state)}
		{#if childProp}
			{@render childProp(state)}
		{:else}
			<Button {variant} {size} {...state.props}>
				{#if children}
					{@render children()}
				{:else}
					<Icon name="arrow-down" />
					<span class="sr-only">
						{direction === "end" ? "Scroll to end" : "Scroll to start"}
					</span>
				{/if}
			</Button>
		{/if}
	{/snippet}
</MessageScrollerPrimitive.Button>
