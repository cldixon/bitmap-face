/**
 * The site's icons, a character a pixel. They go by the names Lucide gives the same signs, but Lucide
 * draws thin round lines, which look borrowed next to the pixel type.
 */
export const PIXELS = {
  "arrow-down": [
    "...##...",
    "...##...",
    "...##...",
    "...##...",
    "##.##.##",
    ".######.",
    "..####..",
    "...##...",
  ],
  "chevron-down": [
    "........",
    "........",
    "##....##",
    ".##..##.",
    "..####..",
    "...##...",
    "........",
    "........",
  ],
  play: [
    ".##.....",
    ".####...",
    ".#####..",
    ".#######",
    ".#######",
    ".#####..",
    ".####...",
    ".##.....",
  ],
  pause: [
    "........",
    ".##..##.",
    ".##..##.",
    ".##..##.",
    ".##..##.",
    ".##..##.",
    ".##..##.",
    "........",
  ],
  square: [
    "........",
    ".######.",
    ".######.",
    ".######.",
    ".######.",
    ".######.",
    ".######.",
    "........",
  ],
} as const satisfies Record<string, readonly string[]>;

export type IconName = keyof typeof PIXELS;

/** The picture as an SVG path, a run of pixels at a time. */
export const path = (rows: readonly string[]): string =>
  rows
    .flatMap((row, y) => [...row.matchAll(/#+/g)].map((run) => `M${run.index} ${y}h${run[0].length}v1h-${run[0].length}z`))
    .join("");
