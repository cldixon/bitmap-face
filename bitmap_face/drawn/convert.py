"""
Recorded motion -> the new codes, and whether a blink survives the trip.

    python -m bitmap_face.drawn.convert data/drawn/tokenizer.pt val_knobs_40x30s.npz --out codes.npz

The recordings are `FaceParams` knobs over time. They are drawn, and the pictures are
read; nothing about knobs reaches the codes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bitmap_face.drawn import net
from bitmap_face.wide.space import KNOB_NAMES, Face, render
from bitmap_face.wide.tokens import faces_from_params, steady

PLAIN = np.zeros(9, np.int64)
SHUT, OPEN = 0.3, 0.7


def draw(knobs: np.ndarray) -> np.ndarray:
    """(frames, 35) -> (frames, 32, 32), drawing each distinct face once."""
    each, back = np.unique(knobs, axis=0, return_inverse=True)
    return np.stack([render(Face(k, PLAIN)) for k in each])[back.reshape(-1)]


@torch.no_grad()
def read(model: net.PictureTokenizer, x: np.ndarray, slack: float = 0.2) -> torch.Tensor:
    """One clip of pictures -> (frames, codes) ids."""
    each, back = np.unique(x.reshape(len(x), -1), axis=0, return_inverse=True)
    z = [model.encode(c) for c in torch.from_numpy(each).view(-1, 32, 32).split(256)]
    return net.steady_ids(model, torch.cat(z)[torch.from_numpy(back.reshape(-1))], slack)


def with_eyes(knobs: np.ndarray, value: float) -> np.ndarray:
    out = knobs.copy()
    out[:, [KNOB_NAMES.index("open_l"), KNOB_NAMES.index("open_r")]] = value
    return out


def check(
    model: net.PictureTokenizer, names: list[str], motion: np.ndarray
) -> tuple[dict, np.ndarray]:
    wrong, still, calm, blinks, kept, ids = [], 0, 0, 0, 0, []
    eye = KNOB_NAMES.index("open_l")
    for clip in steady(faces_from_params(names, motion)):
        x = draw(clip)
        code = read(model, x)
        y = torch.cat([model.detokenize(c) for c in code.split(256)]).numpy()
        ids.append(code.numpy().astype(np.uint8))
        wrong.append((x != y).sum((1, 2)))
        same = (x[1:] == x[:-1]).all((1, 2))
        still += int(same.sum())
        calm += int((ids[-1][1:] == ids[-1][:-1]).all(1)[same].sum())
        # A blink is kept if, somewhere in it, the picture is nearer the shut face than the open.
        a, b = draw(with_eyes(clip, 0.0)), draw(with_eyes(clip, OPEN))
        looks_shut = (y != a).sum((1, 2)) < (y != b).sum((1, 2))
        edges = np.flatnonzero(np.diff(np.r_[0, clip[:, eye] < SHUT, 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            blinks, kept = blinks + 1, kept + bool(looks_shut[s:e].any())
    w = np.concatenate(wrong)
    return {
        "frames": len(w), "wrong_mean": round(float(w.mean()), 2), "wrong_median": float(np.median(w)),
        "blinks": blinks, "blinks_kept": kept,
        "still_frames_with_steady_codes": round(calm / max(still, 1), 4),
    }, np.stack(ids)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("motion", type=Path, help="npz with `knobs` (clips, frames, n) and `names`")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d = np.load(a.motion)
    start = time.time()
    result, ids = check(
        net.load(a.checkpoint), [str(n) for n in d["names"]], d["knobs"].astype("f")
    )
    print(json.dumps({**result, "seconds": round(time.time() - start)}, indent=1))
    if a.out:
        np.savez_compressed(a.out, ids=ids)


if __name__ == "__main__":
    main()
