"""
Performances as film strips a judge can look at, with nothing saying which version is which.

    python -m bitmap_face.judge.sheets --stage stage.npz --entries entries \\
        --versions nowords words --judges 3 --out round1 --key round1_key.json

Five faces a second, with the words under the moment they are said. Two kinds of sheet:

- pairs: two versions of one reply, A above B at each moment. Every judge meets a reply
  once per pack, in an order of their own, and half the judges see A and B swapped.
- alone: one performance and no words, to name the feeling from the face.

With --against, only pairs of a version in --versions with one in --against are drawn.
The key says what each sheet held. Keep it away from the judges.
"""

from __future__ import annotations

import argparse
import itertools
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bitmap_face.judge import REPLIES
from bitmap_face.motion.knobs import FPS

STEP = 3  # frames between pictures
ZOOM = 3
CELL = 32 * ZOOM + 4
ACROSS = 15
LEFT = 26
FONT = ImageFont.load_default(15)
SMALL = ImageFont.load_default(13)


def load(entries, name) -> np.ndarray:
    with np.load(Path(entries) / f"{name}.npz") as z:
        bits = z["bits"]
    return np.unpackbits(bits, axis=-1).reshape(*bits.shape[:2], 32, 32).astype(bool)


def moments(stage, i: int) -> np.ndarray:
    return np.arange(max(stage["begin"][i] - 6, 0), stage["end"][i], STEP)


def captions(stage, i: int, at: np.ndarray) -> list[str]:
    """The words begun during each picture's fifth of a second."""
    mine = stage["word_of"] == i
    start = stage["word_at"][mine][:, 0] * FPS
    said = stage["words"][mine]
    return [" ".join(said[(start >= f) & (start < f + STEP)]) for f in at]


def strip(stage, i: int, takes: list[np.ndarray], words: bool) -> Image.Image:
    at = moments(stage, i)
    rows = -(-len(at) // ACROSS)
    caption = 34 if words else 6
    top = 62 if words else 8
    tall = len(takes) * CELL + caption
    im = Image.new("L", (LEFT + ACROSS * CELL, top + rows * tall), 215)
    d = ImageDraw.Draw(im)
    if words:
        d.text((8, 6), "They say: " + REPLIES[i]["ask"], fill=0, font=FONT)
        d.text((8, 30), "The face says: " + REPLIES[i]["say"], fill=0, font=FONT)
    under = captions(stage, i, at)
    for q, f in enumerate(at):
        x, y = LEFT + q % ACROSS * CELL, top + q // ACROSS * tall
        for k, take in enumerate(takes):
            face = Image.fromarray(np.where(take[i, f], 0, 255).astype(np.uint8))
            im.paste(face.resize((32 * ZOOM,) * 2, Image.Resampling.NEAREST), (x, y + k * CELL))
            if q % ACROSS == 0 and len(takes) > 1:
                d.text((8, y + k * CELL + 38), "AB"[k], fill=0, font=FONT)
        if words and under[q]:
            for n, line in enumerate(textwrap.wrap(under[q], 13)[:2]):
                d.text((x, y + len(takes) * CELL + 14 * n), line, fill=0, font=SMALL)
    return im


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name in ("stage", "entries", "out", "key"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--versions", nargs="+", required=True)
    p.add_argument("--against", nargs="*", default=[])
    p.add_argument("--replies", nargs="*", help="only these, by id")
    p.add_argument("--judges", type=int, default=3)
    p.add_argument("--readers", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    with np.load(a.stage) as z:
        stage = {k: z[k] for k in z.files if k != "states"}
    takes = {v: load(a.entries, v) for v in dict.fromkeys(a.versions + a.against)}
    if a.against:
        pairs = [(v, w) for v in a.versions for w in a.against if v != w]
    else:
        pairs = list(itertools.combinations(a.versions, 2))
    out, key = Path(a.out), {}

    def put(pack: str, jobs: list) -> None:
        (out / pack).mkdir(parents=True, exist_ok=True)
        for n, (i, shown, words) in enumerate(jobs, 1):
            strip(stage, i, [takes[v] for v in shown], words).save(out / pack / f"{n:02}.png")
            key[f"{pack}/{n:02}"] = {"reply": REPLIES[i]["id"], "shown": shown}

    R = len(REPLIES)
    use = [i for i, r in enumerate(REPLIES) if not a.replies or r["id"] in a.replies]
    for k in range(len(pairs)):
        flip = rng.permutation(R) % 2  # which side is first, evenly split within a pack
        for j in range(a.judges):
            jobs = []
            for i in rng.permutation(use):
                pair = pairs[(i + k) % len(pairs)]
                if (takes[pair[0]][i] == takes[pair[1]][i]).all():
                    continue  # nothing to choose between
                jobs.append((int(i), list(pair[:: -1 if (flip[i] + j) % 2 else 1]), True))
            put(f"pairs{k}{'abcdefgh'[j]}", jobs)
    for k in range(len(a.versions)):
        for j in range(a.readers):
            jobs = [
                (int(i), [a.versions[(i + i // len(a.versions) + k) % len(a.versions)]], False)
                for i in rng.permutation(use)
            ]
            put(f"alone{k}{'abcdefgh'[j]}", jobs)
    Path(a.key).write_text(json.dumps(key, indent=0))
    print(len(key), "sheets in", len({k.split("/")[0] for k in key}), "packs")


if __name__ == "__main__":
    main()
