"""
The vocabulary and the training set.

The **vocabulary** is the curated part: every named emotion at four intensities,
plus neutral -- the keyframes a person would recognise and name. It is written
to `data/face32/vocabulary.jsonl` in both of the package's forms (grid and hex,
now eight hex digits a row) so it can be read, diffed, and shown to a language
model exactly as the 16 x 10 faces were.

The **training set** is the vocabulary's neighbourhood: blends of two emotions,
intensities slightly past the anchors, jittered knobs, random glances and
blinks. A face beside a conversation spends most of its time *between* named
expressions, so the latent space has to be dense there, not only at the
keyframes. It is regenerated from a seed rather than stored.

    python -m bitmap_face.face32.vocab            # write the vocabulary
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bitmap_face.bitmap import draw, hex_from_bits
from bitmap_face.face32 import SIZE
from bitmap_face.face32.emotions import EMOTIONS, INTENSITIES
from bitmap_face.face32.parts import NAMES as PARAM_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED, FaceParams, clip, render

ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = ROOT / "data" / "face32" / "vocabulary.jsonl"

#: Index 0 is neutral; emotions follow in declaration order.
LABELS: tuple[str, ...] = ("neutral",) + tuple(e.name for e in EMOTIONS)


@dataclass(frozen=True)
class Face:
    label: str
    intensity: float
    params: FaceParams
    bits: np.ndarray  # (32, 32) uint8

    def record(self) -> dict:
        rows = self.bits.tolist()
        return {
            "label": self.label,
            "intensity": self.intensity,
            "hex": hex_from_bits(rows),
            "grid": draw(rows),
            "params": self.params.as_dict(),
        }


def keyframes() -> list[Face]:
    out = [Face("neutral", 0.0, NEUTRAL, render(NEUTRAL))]
    for e in EMOTIONS:
        for i in INTENSITIES:
            p = e.at(i)
            out.append(Face(e.name, i, p, render(p)))
    return out


def sample(rng: np.random.Generator) -> Face:
    """One face from the neighbourhood of the vocabulary."""
    if rng.random() < 0.06:
        label, target = "neutral", NEUTRAL
    else:
        a = EMOTIONS[rng.integers(len(EMOTIONS))]
        label, target = a.name, a.anchor
        if rng.random() < 0.35:  # a blend: the minor emotion never outweighs the major
            b = EMOTIONS[rng.integers(len(EMOTIONS))]
            target = target.lerp(b.anchor, float(rng.uniform(0.1, 0.5)))
    intensity = float(rng.uniform(0.05, 1.1)) if label != "neutral" else 0.0
    v = NEUTRAL.lerp(target, intensity).vector()
    v = v + rng.normal(0, 0.07, size=v.shape).astype(np.float32)
    p = FaceParams.from_vector(v)
    if rng.random() < 0.4:  # people look around regardless of what they feel
        p = p.with_(gaze_x=float(rng.uniform(-1, 1)), gaze_y=float(rng.uniform(-1, 1)))
    if rng.random() < 0.07:  # blinks have to be in the space or the face can never blink
        shut = float(rng.uniform(0, 0.15))
        p = p.with_(eye_open_l=shut, eye_open_r=shut)
    p = clip(p)
    return Face(label, round(intensity, 3), p, render(p))


def training_set(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """n faces as arrays: bits (n, 32, 32), params (n, P) scaled to 0..1, labels, intensities."""
    rng = np.random.default_rng(seed)
    faces = [sample(rng) for _ in range(n)]
    return stack(faces)


def stack(faces: list[Face]) -> dict[str, np.ndarray]:
    return {
        "bits": np.stack([f.bits for f in faces]).astype(np.uint8),
        "params": np.stack([normalise(f.params) for f in faces]),
        "labels": np.array([LABELS.index(f.label) for f in faces], dtype=np.int64),
        "intensity": np.array([f.intensity for f in faces], dtype=np.float32),
    }


def normalise(p: FaceParams) -> np.ndarray:
    """Params mapped to 0..1 for every knob, so they can be a regression target."""
    v = p.vector()
    signed = np.array([n in SIGNED for n in PARAM_NAMES])
    return np.where(signed, (v + 1) / 2, v).astype(np.float32)


def write_vocabulary(path: Path = VOCAB_PATH) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    faces = keyframes()
    with path.open("w") as fh:
        for f in faces:
            fh.write(json.dumps(f.record()) + "\n")
    return len(faces)


def read_vocabulary(path: Path = VOCAB_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    n = write_vocabulary()
    print(f"wrote {n} keyframes ({SIZE}x{SIZE}) to {VOCAB_PATH.relative_to(ROOT)}")
