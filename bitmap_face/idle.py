"""
Have a Bit sit quietly as each of the chat's characters, for the face in the browser's tab.

    python -m bitmap_face.idle WEIGHTS.pt idle.json [CHARACTER ...]
    python -m bitmap_face.datasets idle.json      # sends it to the app; see there

Each take starts from the character's portrait with nobody speaking, as in the live chat, and
none are picked. app/src/lib/idle.ts plays them. The weights learned from recordings under
CC BY-NC 4.0, so what they draw stays out of this repository.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

CHARACTERS = Path(__file__).parent.parent / "app/src/lib/characters.ts"
FPS = 15


def portraits() -> dict[str, bytes]:
    found = re.findall(
        r'\bid: "([\w-]+)".*?portrait:\s*"([^"]+)"', CHARACTERS.read_text(), re.DOTALL
    )
    return {id: base64.b64decode(picture) for id, picture in found}


def sit(face, pictures: list[bytes], seconds: float, seed: int) -> np.ndarray:
    """One take of each picture: (takes, frames, 128), 8 pixels a byte."""
    import torch

    from .direct.clocks import clocks

    b, n = len(pictures), int(seconds * FPS)
    bits = np.unpackbits(np.frombuffer(b"".join(pictures), np.uint8)).reshape(b, 32, 32)
    start = torch.tensor(bits).float() * 2 - 1
    nothing = np.zeros(n + 1, np.int64)
    quiet = torch.as_tensor(clocks(nothing, nothing, nothing).astype(np.int64))
    nobody = torch.zeros(b, n + 1, dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        drawn = face.roll(
            start[:, None],
            torch.zeros(b, n + 1, 3, face.cfg.states),
            nobody,
            nobody,
            generator=torch.Generator().manual_seed(seed),
            clocks=quiet[None].repeat(b, 1, 1),
            portrait=start,
        )
    return np.packbits((drawn > 0).numpy().reshape(b, n, -1), axis=2)


def pack(takes: list[np.ndarray]) -> dict:
    """
    {pictures, takes} for idle.ts. Each take is cut where its last picture is also somewhere
    that goes on, so that the player always has a way to continue.
    """
    names: dict[bytes, int] = {}
    order = [[names.setdefault(f.tobytes(), len(names)) for f in take] for take in takes]
    while True:
        goes_on = {p for take in order for p in take[:-1]}
        cut = []
        for take in order:
            n = len(take)
            while n > 1 and take[n - 1] not in goes_on:
                n -= 1
            cut.append(take[:n])
        if cut == order:
            break
        order = cut
    used = sorted({p for take in order for p in take})
    place = {p: i for i, p in enumerate(used)}
    pictures = list(names)
    return {
        "pictures": [base64.b64encode(pictures[p]).decode() for p in used],
        "takes": [[place[p] for p in take] for take in order],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("characters", nargs="*", help="default: all")
    p.add_argument("--takes", type=int, default=4)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args()

    from .direct.model import DirectFace

    face, _ = DirectFace.load(a.weights)
    known = portraits()
    found = {}
    for i, id in enumerate(a.characters or known):
        takes = sit(face, [known[id]] * a.takes, a.seconds, a.seed + i)
        found["idle-" + id] = [pack(list(takes))]
        a.out.write_text(json.dumps(found, separators=(",", ":")))
        print(id, len(found["idle-" + id][0]["pictures"]), "pictures", flush=True)


if __name__ == "__main__":
    main()
