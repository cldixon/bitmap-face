"""
The page for judging a picture tokenizer by eye.

    python -m bitmap_face.drawn.review data/drawn/tokenizer.pt data/drawn/metrics.json page/ --old data/wide/tokenizer.pt

Writes index.html and review.json: a clip of every drawing, and for the held-out
ones the same clip after a trip through the new codes and through the old.
"""  # fmt: skip

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from bitmap_face.directed.drawings import DRAWINGS as SIXTEEN
from bitmap_face.drawn import kit, mixture, net
from bitmap_face.drawn.evaluate import new_codes, old_codes
from bitmap_face.wide.motion import CLIPS, FPS
from bitmap_face.wide.space import BASE

#: Good-humoured starting faces, so the wall is not all one expression.
MOODS = (
    {"curve": 0.7}, {"curve": -0.6, "tilt_l": -0.5, "tilt_r": -0.5}, {"curve": 0.2, "gaze_x": 0.7},
    {"open_l": 1.0, "open_r": 1.0, "raise_l": 0.8, "raise_r": 0.8}, {"curve": 0.9, "open": 0.5},
    {"tilt_l": 0.7, "tilt_r": 0.7, "curve": -0.5},
)  # fmt: skip
CALM = ("blink", "glance", "smile", "talk", "doubt", "gasp")


def clip(d: kit.Drawing, i: int) -> np.ndarray:
    frames = CLIPS[CALM[i % len(CALM)]](BASE.with_(**MOODS[i % len(MOODS)]))[::2]
    return np.stack([kit.render(d, f, 40 + i, 2 * j / FPS) for j, f in enumerate(frames)])


def pack(x: np.ndarray) -> str:
    return base64.b64encode(np.packbits(x.astype(np.uint8).reshape(len(x), -1), axis=1)).decode()


def content(checkpoint: Path, old: Path, metrics: dict) -> dict:
    new, was = new_codes(net.load(checkpoint), 0.2), old_codes(old)
    ds = list(kit.load().values())
    wall, exam = [], []

    def ask(name: str, group: str, x: np.ndarray) -> None:
        a, b = new(x), was(x)
        exam.append({
            "name": name, "group": group, "true": pack(x), "new": pack(a), "old": pack(b),
            "wrong": [round(float((y != x).sum((1, 2)).mean())) for y in (a, b)],
        })  # fmt: skip

    for i, d in enumerate(ds):
        x = clip(d, i)
        name = d.name.replace("_", " ")
        wall.append({"name": name, "theme": d.theme.replace("_", " "), "clip": pack(x)})
        if kit.held_out(d):
            ask(name, "pastimes" if d.theme == kit.HELD_OUT_THEME else "drawings", x)
    for d in SIXTEEN:
        ask(d.name, "earlier", d.bits[None])
    return {"wall": wall, "exam": exam, "metrics": metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("metrics", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--old", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = content(a.checkpoint, a.old, json.loads(a.metrics.read_text()))
    (a.out / "review.json").write_text(json.dumps(data, separators=(",", ":")))
    (a.out / "index.html").write_text(Path(__file__).with_name("review.html").read_text())


if __name__ == "__main__":
    main()
