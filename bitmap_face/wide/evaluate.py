"""
Does the tokenizer do its job, before any text is involved?

    python -m bitmap_face.wide.evaluate data/wide/tokenizer.pt     # writes metrics.json beside it

Faces it was not shown, in four steps away from home:

    unseen       new draws from the sampler
    keyframes    the 93 named expressions, exactly
    withheld     pairs of parts the training set never puts together
    drawings     the 16 hand-made faces of `directed`, with shapes no knob can make

`menu` is what picking the closest of the existing 109 faces would score, so a
number here can be read against something.

Motion, over every clip and faces it was not shown:

    each frame   a token for every frame at 24 a second
    glide        a token six times a second, the numbers eased between them

`blips` counts pixels that flip and flip straight back in the next frame, per
second. The true clips have a few; anything above that is flicker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bitmap_face.directed.drawings import DRAWINGS
from bitmap_face.face32 import targets, vocab
from bitmap_face.face32.emotions import EMOTIONS
from bitmap_face.face32.parts import NEUTRAL
from bitmap_face.face32.parts import render as render_old
from bitmap_face.wide.model import FaceTokenizer, from_ids, load, quantize
from bitmap_face.wide.motion import CLIPS, FPS, change
from bitmap_face.wide.sample import face, withheld_faces
from bitmap_face.wide.space import from_params, render

SEED = 77_000  # far from every training seed
GLIDE_EVERY = 4  # frames between tokens: six tokens a second


def pictures(faces) -> torch.Tensor:
    return torch.from_numpy(np.stack([render(f) for f in faces]))


def wrong(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a != b).flatten(1).sum(1).float()


def test_sets(n: int = 1000) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(SEED)
    return {
        "unseen": pictures([face(rng) for _ in range(n)]),
        "keyframes": torch.from_numpy(np.stack([k.bits for k in vocab.keyframes()])),
        "withheld": pictures(withheld_faces(n, SEED + 1)),
        "drawings": torch.from_numpy(np.stack([d.bits for d in DRAWINGS])),
    }


@torch.no_grad()
def rebuild(model: FaceTokenizer, sets: dict[str, torch.Tensor]) -> dict:
    menu = torch.cat([sets["keyframes"], sets["drawings"]]).flatten(1).float()
    out = {}
    for name, x in sets.items():
        z = model.encode(x)
        e = wrong(model.decode(quantize(z)), x)
        flat = x.flatten(1).float()
        dist = torch.cdist(flat, menu, p=1)
        dist[dist == 0] = 1e9  # a menu face may not stand in for itself
        out[name] = {
            "n": len(x),
            "wrong_pixels": round(e.mean().item(), 2),
            "median": e.median().item(),
            "p95": round(e.quantile(0.95).item(), 1),
            "unrounded": round(wrong(model.decode(z), x).mean().item(), 2),
            "menu": round(dist.min(1).values.mean().item(), 2),
        }
    return out


def glide(z: torch.Tensor, every: int = GLIDE_EVERY) -> torch.Tensor:
    """Keep one row in `every`, rounded to codes, and move in straight lines between them."""
    n = len(z)
    at = torch.arange(n) / every
    keys = quantize(z[torch.arange(0, n + every, every).clamp(max=n - 1)])
    k = at.long()
    return keys[k] + (keys[k + 1] - keys[k]) * (at - k)[:, None]


def _movement(x: torch.Tensor) -> tuple[float, float]:
    """Pixels changed per frame, and pixels per second that change for one frame only."""
    flips = x[1:] != x[:-1]
    blips = (flips[1:] & flips[:-1]).flatten(1).sum(1).float()
    return flips.flatten(1).sum(1).float().mean().item(), blips.mean().item() * FPS


@torch.no_grad()
def motion(model: FaceTokenizer, starts: int = 8) -> dict:
    rng = np.random.default_rng(SEED + 2)
    faces = [face(rng) for _ in range(starts)]
    clips = {n: [fn(f) for f in faces] for n, fn in CLIPS.items()}
    clips["change"] = [change(a, b) for a, b in zip(faces, faces[1:] + faces[:1])]
    rows: dict[str, dict] = {}
    for name, takes in clips.items():
        got = []
        for frames in takes:
            x = pictures(frames)
            z = model.encode(x)
            each, slid = model.decode(quantize(z)), model.decode(glide(z))
            got.append([
                *_movement(x),
                wrong(each, x).mean().item(), *_movement(each),
                wrong(slid, x).mean().item(), *_movement(slid),
            ])  # fmt: skip
        m = np.mean(got, 0).round(2).tolist()
        rows[name] = {
            "truth": {"change": m[0], "blips": m[1]},
            "each_frame": {"wrong_pixels": m[2], "change": m[3], "blips": m[4]},
            "glide": {"wrong_pixels": m[5], "change": m[6], "blips": m[7]},
        }
    rows["mean"] = {
        k: {m: round(float(np.mean([r[k][m] for r in rows.values()])), 2) for m in v}
        for k, v in next(iter(rows.values())).items()
    }
    return rows


@torch.no_grad()
def halfway(model: FaceTokenizer) -> dict:
    """Neutral to each named expression: the midpoint of the codes against the real halfway face."""
    ends = torch.from_numpy(np.stack([render_old(e.anchor) for e in EMOTIONS]))
    truth = pictures([from_params(e.at(0.5)) for e in EMOTIONS])
    home = torch.from_numpy(render_old(NEUTRAL))[None]
    zh, ze = quantize(model.encode(home)), quantize(model.encode(ends))
    old = targets.autoencoder()
    oh, oe = old.encode(home)[0], old.encode(ends)[0]
    return {
        "wide": round(wrong(model.decode((zh + ze) / 2), truth).mean().item(), 2),
        "face32": round(wrong(old.decode((oh + oe) / 2), truth).mean().item(), 2),
    }


@torch.no_grad()
def invented(model: FaceTokenizer, n: int = 1000) -> dict:
    """
    Codes nobody chose. If what they draw is a real face, reading that drawing
    back should land on much the same face; a smear reads back as something else.
    """
    g = torch.Generator().manual_seed(SEED)
    x = model.decode(from_ids(torch.randint(0, 256, (n, model.cfg.codes), generator=g)))
    back = wrong(model.decode(quantize(model.encode(x))), x)
    return {
        "read_back_wrong_pixels": round(back.mean().item(), 2),
        "within_10": round((back <= 10).float().mean().item(), 3),
        "different": len(torch.unique(x.flatten(1), dim=0)),
        "n": n,
    }


def evaluate(model: FaceTokenizer) -> dict:
    return {
        "codes": model.cfg.codes,
        "rebuild": rebuild(model, test_sets()),
        "motion": motion(model),
        "halfway": halfway(model),
        "invented": invented(model),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["metrics"]
    result = {**evaluate(load(args.checkpoint)), "training": ckpt}
    out = args.out or args.checkpoint.with_name("metrics.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "training"}, indent=1))


if __name__ == "__main__":
    main()
