/** The 32x32 face: the repository's browser decoder, with its weights bundled in. */
import weights from "../../../data/face32/decoder.bin?url";
import meta from "../../../data/face32/decoder.json?url";
import { Face32 } from "../../../web/face32/decoder.js";
import { FacePlayer } from "../../../web/face32/player.js";

async function get(url: string): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load the face (${response.status})`);
  return response;
}

export async function loadPlayer(): Promise<FacePlayer> {
  const [layout, bin] = await Promise.all([
    get(meta).then((r) => r.json()),
    get(weights).then((r) => r.arrayBuffer()),
  ]);
  return new FacePlayer(await Face32.create(layout, bin));
}
