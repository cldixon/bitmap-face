/** The faces the chat offers, oldest first. The model service reads the same file. */
import list from "../../../bitmap_face/express/versions.json";

/**
 * `name` is what people see, and can change. `id` can't: saved answers, clips, each device's last
 * pick and the weights go by it. So the Bits, called Dots until 28 December 2026, have ids in `dot-`.
 */
export type Version = { id: string; name: string; kind: string; was?: string; portrait?: boolean };

export const VERSIONS: Version[] = list;
const KEY = "face-version";

/** A face with performances to look at that the live chat does not offer. The next one is Bit 1.1. */
const BIT_1 = { id: "direct_main", name: "Bit 1 · Draws itself, slowly" };

/** The models with these `made_by` names, oldest first. One made before versions had names is known by its old one. */
export function models(made: Iterable<string>): { made_by: string; name: string }[] {
  const known = VERSIONS.flatMap((v) => (v.id === "dot-1.1" ? [BIT_1, v] : [v]));
  const place = (by: string) => known.findIndex((v) => v.id === by || ("was" in v && v.was === by));
  return [...new Set(made)]
    .map((made_by) => ({ made_by, at: place(made_by) }))
    .sort((a, b) => (a.at < 0 ? known.length : a.at) - (b.at < 0 ? known.length : b.at))
    .map(({ made_by, at }) => ({ made_by, name: known[at]?.name ?? made_by }));
}

/** "Bit 1.1" of "Bit 1.1 · Draws itself". */
export const shortName = (version: Version): string => version.name.split(" · ")[0]!;

/** The one picked last time on this device, or else the newest. */
export function remembered(): Version {
  const id = localStorage.getItem(KEY);
  return VERSIONS.find((v) => v.id === id) ?? VERSIONS.at(-1)!;
}

export const remember = (version: Version) => localStorage.setItem(KEY, version.id);
