"""
The pairs a person picks between, as files for page/index.html.

    python -m bitmap_face.judge.page --stage stage.npz --entries entries \\
        --versions nowords words --out page --names names.json

`scenes.json` holds each reply's faces and every version's clip of it. A clip is called by a
hash of its pictures; which version made it is only in `names`, which stays off the page.
`pairs.json` goes through all replies once before showing any reply again, and starts with
the first two versions named.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from bitmap_face.judge import REPLIES
from bitmap_face.judge.sheets import load
from bitmap_face.motion.knobs import FPS

BEFORE = 8  # frames shown before the first word


def text(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name in ("stage", "entries", "out", "names"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--versions", nargs="+", required=True)
    a = p.parse_args()
    with np.load(a.stage) as z:
        stage = {k: z[k] for k in z.files if k != "states"}
    takes = {v: load(a.entries, v) for v in a.versions}
    (Path(a.out) / "data").mkdir(parents=True, exist_ok=True)
    names, scenes, pairs = {}, [], [[] for _ in range(len(a.versions) * (len(a.versions) - 1) // 2)]
    for i, r in enumerate(REPLIES):
        b, e = max(stage["begin"][i] - BEFORE, 0), stage["end"][i]
        clips = {v: np.packbits(t[i, b:e].reshape(e - b, -1), axis=1) for v, t in takes.items()}
        ids = {v: hashlib.sha1(c.tobytes()).hexdigest()[:10] for v, c in clips.items()}
        for v, c in ids.items():
            names.setdefault(c, {"reply": r["id"], "versions": []})["versions"].append(v)
        faces, back = np.unique(np.concatenate(list(clips.values())), axis=0, return_inverse=True)
        back = back.reshape(len(clips), -1).astype("<u2")
        spoken = stage["word_of"] == i
        scene = {
            "ask": r["ask"],
            "say": r["say"],
            "at": np.round(stage["word_at"][spoken][:, 0] - b / FPS, 2).tolist(),
            "faces": text(faces),
            "clips": {ids[v]: text(back[k]) for k, v in enumerate(clips)},
        }
        scenes.append({"id": r["id"], **scene})
        two = list(itertools.combinations(a.versions, 2))
        mine = []
        turn = i % max(len(two) - 1, 1)
        for x, y in two[:1] + two[1:][turn:] + two[1:][:turn]:
            side = [r["id"], *sorted((ids[x], ids[y]))]  # hashes, so as good as a coin toss
            if ids[x] != ids[y] and side not in mine:
                mine.append(side)
        for k, side in enumerate(mine):
            pairs[k].append(side)
    rng = np.random.default_rng(5)
    order = [k[j] for k in pairs for j in rng.permutation(len(k))]
    for name, rows in (("pairs", order), ("scenes", scenes)):
        lines = ",\n".join(json.dumps(q) for q in rows)
        (Path(a.out) / "data" / f"{name}.json").write_text(f"[\n{lines}\n]\n")
    Path(a.names).write_text(json.dumps(names, indent=0))
    print(len(order), "pairs")


if __name__ == "__main__":
    main()
