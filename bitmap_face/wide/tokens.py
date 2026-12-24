"""
Knobs over time -> codes, without drawing anything.

    knobs = steady(faces_from_params(names, clip))    # (frames, 35), on visible steps
    ids = ids_of(model, knobs, choices)               # (frames, 15), each 0..255
    bits = model.detokenize(ids)                      # (frames, 32, 32)

This is the exact and quick route for motion that starts as knobs. The encoder is
for faces that only exist as pictures.

`steady` matters for recorded motion. A knob resting on the line between two steps
crosses it with every tremor, and each crossing is a new code. So a knob keeps its
step until it has moved clearly past the line.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from bitmap_face.face32.parts import NAMES as OLD_NAMES
from bitmap_face.face32.parts import NEUTRAL
from bitmap_face.wide.model import FaceTokenizer, describe, to_ids
from bitmap_face.wide.space import CHOICE_NAMES, HIGH, KNOB_NAMES, LOW, STEPS, from_params, snap

#: Wide knobs that are an old knob under another name; the rest share a name or have no old knob.
RENAMED = {
    "open_l": "eye_open_l", "open_r": "eye_open_r",
    "raise_l": "brow_raise_l", "raise_r": "brow_raise_r",
    "tilt_l": "brow_tilt", "tilt_r": "brow_tilt",
    "curve": "mouth_curve", "open": "mouth_open", "width": "mouth_width", "skew": "mouth_skew",
}  # fmt: skip


def faces_from_params(names: Sequence[str], values: np.ndarray) -> np.ndarray:
    """(..., len(names)) `FaceParams` knobs -> (..., 35) wide knobs; the unnamed stay at rest."""
    rest = from_params(NEUTRAL).knobs
    out = np.broadcast_to(rest, (*values.shape[:-1], len(rest))).copy()
    unknown = set(names) - set(OLD_NAMES)
    if unknown:
        raise ValueError(f"not FaceParams knobs: {sorted(unknown)}")
    for i, name in enumerate(KNOB_NAMES):
        old = RENAMED.get(name, name)
        if old in names:
            out[..., i] = values[..., list(names).index(old)]
    return np.clip(out, LOW, HIGH)


def steady(knobs: np.ndarray, slack: float = 0.3) -> np.ndarray:
    """
    (..., frames, 35) knobs -> the steps to draw them at, without chatter.

    A knob changes step once it is more than half a step plus `slack` steps away from
    where it is. `slack` 0 is plain `snap`.
    """
    at = (np.clip(knobs, LOW, HIGH) - LOW) / (HIGH - LOW) * (STEPS - 1)
    near = np.floor(at + 0.5)
    out = near.copy()
    for t in range(1, knobs.shape[-2]):
        held = out[..., t - 1, :]
        stay = np.abs(at[..., t, :] - held) <= 0.5 + slack
        out[..., t, :] = np.where(stay, held, near[..., t, :])
    return (LOW + out / (STEPS - 1) * (HIGH - LOW)).astype(np.float32)


@torch.no_grad()
def ids_of(
    model: FaceTokenizer, knobs: np.ndarray, choices: np.ndarray | None = None, batch: int = 8192
) -> np.ndarray:
    """(N, 35) knobs and (N, 9) choices (all default if left out) -> (N, 15) uint8 codes."""
    if choices is None:
        choices = np.zeros((len(knobs), len(CHOICE_NAMES)), np.int64)
    out = [
        to_ids(
            model.reader(
                describe(
                    torch.from_numpy(np.asarray(knobs[i : i + batch], np.float32)),
                    torch.from_numpy(np.asarray(choices[i : i + batch], np.int64)),
                )
            )
        )
        for i in range(0, len(knobs), batch)
    ]
    return torch.cat(out).numpy().astype(np.uint8)


__all__ = ["faces_from_params", "ids_of", "snap", "steady"]
