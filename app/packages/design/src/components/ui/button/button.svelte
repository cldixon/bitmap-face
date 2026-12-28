<script lang="ts" module>
	import { type VariantProps, tv } from "tailwind-variants";
	import { cn, type WithElementRef } from "$design/utils.js";
	import type { HTMLAnchorAttributes, HTMLButtonAttributes } from "svelte/elements";

	export const buttonVariants = tv({
		base: "inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap font-label text-label leading-6 select-none disabled:cursor-default disabled:opacity-40 aria-disabled:opacity-40 [&_svg]:shrink-0",
		variants: {
			variant: {
				default: "line bg-ink text-paper not-disabled:hover:border-quiet not-disabled:hover:bg-quiet not-disabled:active:border-quiet not-disabled:active:bg-quiet",
				outline: "line bg-paper text-ink not-disabled:hover:bg-said not-disabled:active:bg-said aria-pressed:bg-ink aria-pressed:text-paper",
				action: "action",
			},
			size: {
				default: "min-h-12 px-5.5 py-2.5",
				small: "min-h-11 px-3.5 py-1.5 text-note",
				icon: "size-11",
				inline: "py-2",
			},
		},
		defaultVariants: {
			variant: "default",
			size: "default",
		},
	});

	export type ButtonVariant = VariantProps<typeof buttonVariants>["variant"];
	export type ButtonSize = VariantProps<typeof buttonVariants>["size"];

	export type ButtonProps = WithElementRef<HTMLButtonAttributes> &
		WithElementRef<HTMLAnchorAttributes> & {
			variant?: ButtonVariant;
			size?: ButtonSize;
		};
</script>

<script lang="ts">
	let {
		class: className,
		variant = "default",
		size = "default",
		ref = $bindable(null),
		href = undefined,
		type = "button",
		disabled,
		children,
		...restProps
	}: ButtonProps = $props();
</script>

{#if href}
	<a
		bind:this={ref}
		data-slot="button"
		class={cn(buttonVariants({ variant, size }), className)}
		href={disabled ? undefined : href}
		aria-disabled={disabled}
		role={disabled ? "link" : undefined}
		tabindex={disabled ? -1 : undefined}
		{...restProps}
	>
		{@render children?.()}
	</a>
{:else}
	<button
		bind:this={ref}
		data-slot="button"
		class={cn(buttonVariants({ variant, size }), className)}
		{type}
		{disabled}
		{...restProps}
	>
		{@render children?.()}
	</button>
{/if}
