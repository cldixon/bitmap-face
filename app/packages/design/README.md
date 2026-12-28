# The design system

What every page of the site is drawn with. A page takes its parts from here and never sets a colour, a font or a
border of its own.

| Where | What |
| --- | --- |
| `src/tokens.css` | Colours, type, spacing and lines. The Paper file has the same tokens under the same names, so change both |
| `src/styles.css` | What a page imports: fonts, tokens, the few classes Tailwind lacks (`line`, `dots-t`, `page-title`, `pixel-title`, `link`, `action`, `nav-link`) |
| `src/shadcn.css` | shadcn-svelte's names for things, in terms of our tokens |
| `src/components/ui/` | shadcn-svelte's components, redrawn. How they behave is theirs, how they look is ours |
| `src/components/` | Parts that are only ours, such as the header |
| `src/icons/` | Icons drawn on 8 by 8 pixels, under the names Lucide has for them |

```svelte
<script>
  import { Button, Icon } from "@expressing-machines/design";
</script>

<Button variant="outline"><Icon name="play" />Play</Button>
```

**Adding a component.** Run `bun x shadcn-svelte@latest add dialog` in this folder, then make it look like the rest:
square corners, two-pixel lines, our type, no shadows or fades. Take out the variants nobody uses, and export it from
`src/index.ts`. If it brings `@lucide/svelte`, swap that for an icon of ours.

**Adding an icon.** Draw it in `src/icons/pixels.ts`, a `#` for each black pixel. Show it at 16 or 24 pixels, so that
its pixels are whole and about as thick as the lines.

**Quiet first.** The page is paper and ink with dotted lines between its parts. A solid line goes around what can be used,
and nothing looks like a window with a title bar. `Dialog` is for the one thing a page waits for, such as the password: a
plain box, over a page that fades.

**Blue is for links.** `link` is for words that lead to another page or site, and nothing else is ever blue. Words that do
something where you are, such as Undo, are `action` (or `<Button variant="action">`): black, with a line under them. Links
in the header and footer are `nav-link`: black, with a thin gray line under a pointer. The page you are on has a
black line under it. Buttons turn gray under a pointer, and what has the keyboard gets a black line around it.

**A page starts with its name.** `page-title` is for that alone, in the same words as the header, with a gray line or two
under it saying what is there. `pixel-title` is for the headings below.

**There is no dark mode for now.** Every colour comes from the five tokens, so one could come back by giving them other
values, for the whole site or under one page. The faces are drawn by hand in black on white (`Live.svelte`,
`Bitmap.svelte` and `Face.svelte` in the app), so they would need the other colours too.

**Three fonts, each with one job.** `font-pixel` is for the name and the headings. `font-label` is for whatever is
pressed, or said out loud. `font-read` is for reading. All are under the Open Font License and come with the site.
