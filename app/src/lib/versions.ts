/** The faces the chat offers, oldest first. The model service reads the same file. */
import list from "../../../bitmap_face/express/versions.json";

export type Version = { id: string; name: string; about: string; kind: string };

export const VERSIONS: Version[] = list;
const KEY = "face-version";

/** The one picked last time on this device, or else the newest. */
export function remembered(): Version {
  const id = localStorage.getItem(KEY);
  return VERSIONS.find((v) => v.id === id) ?? VERSIONS.at(-1)!;
}

export const remember = (version: Version) => localStorage.setItem(KEY, version.id);
