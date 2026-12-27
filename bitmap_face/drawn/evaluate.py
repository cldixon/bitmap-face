"""
Score picture tokenizers side by side, on things none of them studied.

    python -m bitmap_face.drawn.evaluate data/drawn/tokenizer.pt --old data/wide/tokenizer.pt

Stills are counted in wrong pixels of 1,024. For clips, a flicker is a pixel that
changes and changes straight back; real motion hardly has any.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from bitmap_face.drawn import mixture, net
from bitmap_face.wide.motion import FPS

Rebuild = Callable[[np.ndarray], np.ndarray]


def flicker(x: np.ndarray) -> float:
    """Pixels a second that flip and flip back within three frames."""
    return float(((x[2:] == x[:-2]) & (x[1:-1] != x[:-2])).sum((1, 2)).mean() * FPS)


def summary(wrong: np.ndarray) -> dict[str, float]:
    return {
        "mean": round(float(wrong.mean()), 2),
        "median": float(np.median(wrong)),
        "within_10": round(float((wrong <= 10).mean()), 3),
    }


def nearest(tests: dict[str, np.ndarray], bank: np.ndarray) -> dict[str, float]:
    """Wrong pixels if each picture were replaced by the closest one in `bank`."""
    b = bank.reshape(len(bank), -1).astype(np.float32)
    out = {}
    for k, a in tests.items():
        x = a.reshape(len(a), -1).astype(np.float32)
        out[k] = round(float((x.sum(1)[:, None] + b.sum(1)[None] - 2 * x @ b.T).min(1).mean()), 2)
    return out


@torch.no_grad()
def new_codes(model: net.PictureTokenizer, slack: float | None = None) -> Rebuild:
    def run(x: np.ndarray) -> np.ndarray:
        z = torch.cat([model.encode(c) for c in torch.from_numpy(x).split(256)])
        ids = model.ids(z) if slack is None else net.steady_ids(model, z, slack)
        return torch.cat([model.detokenize(c) for c in ids.split(256)]).numpy()

    return run


def old_codes(path: Path) -> Rebuild:
    from bitmap_face.wide.model import load, quantize

    model = load(path)
    return torch.no_grad()(
        lambda x: model.decode(quantize(model.encode(torch.from_numpy(x)))).numpy().astype(np.uint8)
    )


def stills(run: Rebuild, tests: dict[str, np.ndarray]) -> dict[str, dict]:
    return {k: summary((run(a) != a).sum((1, 2))) for k, a in tests.items()}


def moving(run: Rebuild, clips: list[np.ndarray]) -> dict[str, float]:
    got = [(x, run(x)) for x in clips]
    return {
        "wrong": round(float(np.mean([(x != y).sum((1, 2)).mean() for x, y in got])), 2),
        "flicker": round(float(np.mean([flicker(y) for _, y in got])), 1),
        "true_flicker": round(float(np.mean([flicker(x) for x, _ in got])), 1),
    }


@torch.no_grad()
def changes(model: net.PictureTokenizer, clips: list[np.ndarray], slack: float) -> dict[str, float]:
    """How often codes change from frame to frame, when the picture did and did not."""
    still, moved = [], []
    for x in clips:
        ids = net.steady_ids(model, model.encode(torch.from_numpy(x)), slack).numpy()
        same = (x[1:] == x[:-1]).all((1, 2))
        ch = (ids[1:] != ids[:-1]).sum(1)
        still += ch[same].tolist()
        moved += ch[~same].tolist()
    return {"codes_changed_when_moving": round(float(np.mean(moved)), 2),
            "codes_changed_when_still": round(float(np.mean(still or [0])), 2)}  # fmt: skip


def evaluate(path: Path, old: Path | None = None) -> dict:
    tests = mixture.test_sets()
    held = mixture.test()
    clips = {
        "procedural": mixture.clips([None] * 40, 7),
        "known_drawings": mixture.clips(mixture.study()[::8], 8),
        "held_out_drawings": mixture.clips([d for v in held.values() for d in v], 9),
    }
    model = net.load(path)
    runs = {"every_frame": new_codes(model), "steady": new_codes(model, 0.2)}
    if old:
        runs["old"] = old_codes(old)
    known = mixture.study()
    bank = np.concatenate([tests["keyframes"], mixture.stills(known, 30, 1)])
    return {
        "bits": model.cfg.bits,
        "stills": {k: stills(r, tests) for k, r in runs.items() if k != "steady"},
        "closest_of_10000_known_pictures": nearest(tests, bank),
        "clips": {k: {c: moving(r, v) for c, v in clips.items()} for k, r in runs.items()},
        "codes": {c: changes(model, v, 0.2) for c, v in clips.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = json.dumps(evaluate(a.checkpoint, a.old), indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
