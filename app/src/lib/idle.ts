/**
 * What the tab's face does while no face is drawn live: quiet moments the model drew earlier, of the
 * character the chat has. They learned from recordings that are not ours to publish, so the server
 * keeps them (see server/index.ts), and not this repository.
 *
 * Played end to end they would soon be a loop to the eye. A face at rest keeps coming back to exactly
 * the same picture, though, and from there it can go on as it did any other time, unseen.
 */
import { CHARACTERS, type Character, rememberedCharacter } from "./characters.ts";
import { showIcon, showsLive } from "./icon.ts";
import { FPS, bytes } from "./moving.ts";
import { remembered } from "./versions.ts";

/** `takes` are frame by frame which of `pictures` (base64 of 128 bytes) is on. */
export type Quiet = { pictures: string[]; takes: number[][] };

/** How likely a frame that can go on differently does: about once in two seconds. */
const TURN = 1 / 30;

export class Idle {
  private pictures: Uint8Array[];
  /** Where each picture is, other than at the end of a take. */
  private places: [take: number, at: number][][];
  private take = 0;
  private at = 0;

  constructor(
    private quiet: Quiet,
    private random: () => number = Math.random,
  ) {
    this.pictures = quiet.pictures.map(bytes);
    this.places = quiet.pictures.map(() => []);
    quiet.takes.forEach((take, t) => take.slice(0, -1).forEach((p, at) => this.places[p]!.push([t, at])));
  }

  tick(): Uint8Array {
    const take = this.quiet.takes[this.take]!;
    const over = this.at >= take.length - 1;
    if (over || this.random() < TURN) {
      const places = this.places[take[this.at]!]!;
      // A take ends on a picture that is somewhere else too; bitmap_face/idle.py sees to that.
      [this.take, this.at] = places[Math.floor(this.random() * places.length)] ?? [0, -1];
    }
    this.at++;
    return this.pictures[this.quiet.takes[this.take]![this.at]!]!;
  }
}

/** Who the chat's face is. The versions that are always themselves look like the first. */
const who = (): Character => (remembered().portrait ? rememberedCharacter() : CHARACTERS[0]!);

/** Keeps the tab's face moving for as long as the page is open. */
export function idle(): void {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const found = new Map<string, Idle | null>();
  const portraits = new Map(CHARACTERS.map((c) => [c.id, bytes(c.portrait)]));
  let last = performance.now();

  async function load({ id }: Character) {
    found.set(id, null);
    // Without one the face is still, which is no reason to bother anybody.
    const response = await fetch(`/api/idle/${id}`).catch(() => null);
    const [quiet] = response?.ok ? ((await response.json().catch(() => [])) as Quiet[]) : [];
    if (quiet) found.set(id, new Idle(quiet));
  }

  setInterval(() => {
    const now = performance.now();
    const due = Math.floor(((now - last) * FPS) / 1000);
    last += (due * 1000) / FPS;
    if (showsLive()) return;
    const character = who();
    if (!reduced.matches && !found.has(character.id)) load(character);
    const face = reduced.matches ? null : found.get(character.id);
    if (!face) return showIcon(portraits.get(character.id)!, character);
    let picture!: Uint8Array;
    // After a long sleep there is nothing to catch up with.
    for (let i = 0; i < Math.min(Math.max(due, 1), FPS); i++) picture = face.tick();
    showIcon(picture, face);
  }, 1000 / 8);
}
