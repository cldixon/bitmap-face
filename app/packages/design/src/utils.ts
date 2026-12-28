import { type ClassValue, clsx } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

/** So that it does not take text-label, a size, for a colour. */
const merge = extendTailwindMerge({
  extend: { theme: { text: ["title", "body", "speech", "label", "nav", "note", "tag"] } },
});

/** Joins classes; of two that set the same thing, the later wins. */
export const cn = (...classes: ClassValue[]) => merge(clsx(classes));

export type WithoutChild<T> = T extends { child?: unknown } ? Omit<T, "child"> : T;
export type WithoutChildren<T> = T extends { children?: unknown } ? Omit<T, "children"> : T;
export type WithoutChildrenOrChild<T> = WithoutChildren<WithoutChild<T>>;
export type WithElementRef<T, U extends HTMLElement = HTMLElement> = T & { ref?: U | null };
