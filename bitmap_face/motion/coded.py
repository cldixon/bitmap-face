"""
Moving knobs + a character -> face codes, ready to train on.

Half the segments get the plain face. The rest get a character of their own --
another head, hair, eyes, glasses -- so the model learns that a face keeps its
looks while it moves, and can animate a face it is handed.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.motion.knobs import MOVING
from bitmap_face.wide.sample import face
from bitmap_face.wide.space import BASE, KNOB_NAMES, Face
from bitmap_face.wide.tokens import steady

#: Styles that still show a gaze, a blink and an open mouth.
EYES = ("solid", "outlined", "shiny", "ring", "lashes")
MOUTHS = ("line", "bold", "teeth", "tongue", "fangs")
WHERE = [KNOB_NAMES.index(n) for n in MOVING]


def character(rng: np.random.Generator) -> Face:
    f = BASE.take(face(rng), ["head", "wear"])
    return f.with_(
        eye_style=str(rng.choice(EYES)),
        eye_size=float(rng.uniform(0, 1)),
        pupil=float(rng.uniform(0, 1)),
        brow_style=str(rng.choice(["thin", "thick", "short", "none"], p=[0.4, 0.3, 0.2, 0.1])),
        mouth_style=str(rng.choice(MOUTHS)),
    )


def dressed(moving: np.ndarray, who: Face) -> np.ndarray:
    """(..., frames, 15) moving knobs on one character -> (..., frames, 35), not yet snapped."""
    out = np.broadcast_to(who.knobs, (*moving.shape[:-1], len(KNOB_NAMES))).copy()
    out[..., WHERE] = moving
    return out


def snapped(clips: list[np.ndarray]) -> list[np.ndarray]:
    """`steady` over clips of different lengths at once: it loops over time, so batch the rest."""
    longest = max(map(len, clips))
    block = np.stack([np.pad(c, ((0, longest - len(c)), (0, 0)), mode="edge") for c in clips])
    done = steady(block)
    return [d[: len(c)] for d, c in zip(done, clips)]
