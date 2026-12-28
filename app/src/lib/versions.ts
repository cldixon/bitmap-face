/** The faces the chat offers, oldest first. The model service reads the same file. */
import list from "../../../bitmap_face/express/versions.json";

/**
 * `name` is what people see, and can change. `id` can't: saved answers, clips, each device's last
 * pick and the weights go by it. So the Bits, called Dots until 28 December 2026, have ids in `dot-`.
 */
export type Version = { id: string; name: string; kind: string; portrait?: boolean };

export const VERSIONS: Version[] = list;
const KEY = "face-version";

/** "Bit 1.1" of "Bit 1.1 · Draws itself". */
export const shortName = (version: Version): string => version.name.split(" · ")[0]!;

/** The one picked last time on this device, or else the newest. */
export function remembered(): Version {
  const id = localStorage.getItem(KEY);
  return VERSIONS.find((v) => v.id === id) ?? VERSIONS.at(-1)!;
}

export const remember = (version: Version) => localStorage.setItem(KEY, version.id);
