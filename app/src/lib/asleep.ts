/** The moving faces' character with its eyes shut: 32 rows of 32 bits, as `asleep` in perform.py draws it. */
const DRAWN =
  "AAAAHwAf+AIAYAYEAYABiAIAAB8EAABwCAAAIBAAAHAT/D8AIAAABCAAAARAAAACQAAAAkAAAAJAAAACQ/w/wkAAAAJAAAACQAAAAkAAAAJAAAACIAAABCAAAAQQH/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=";
export const ASLEEP = Uint8Array.from(atob(DRAWN), (c) => c.charCodeAt(0));
