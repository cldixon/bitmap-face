"""
Does generated motion move like the people it learned from?

Clips are compared as coded faces, so real and generated go through the same
mill. What the face is doing (lids, gaze, mouth, head) is read back from codes
by looking up what those codes meant on average in the recordings.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.motion.knobs import FPS, MOVING

#: Slots that carry each knob group in `wide`: pose, eyes, brows, mouth.
SLOTS = {"pose": (2, 4), "eyes": (4, 7), "brows": (7, 9), "mouth": (9, 11)}
READS = {
    "pose": ("turn_x", "turn_y", "tilt"),
    "eyes": ("open_l", "gaze_x", "gaze_y"),
    "brows": ("raise_l", "tilt_l"),
    "mouth": ("open", "curve"),
}
SHUT = 0.31  # the lid height at which the eye is drawn as a line


def _key(codes: np.ndarray) -> np.ndarray:
    return codes.astype(np.int64) @ (256 ** np.arange(codes.shape[-1]))


class Meaning:
    """Codes -> average knob values, from coded recordings with known knobs."""

    def __init__(self, codes: np.ndarray, moving: np.ndarray):
        self.table = {}
        for group, (a, b) in SLOTS.items():
            keys, inv = np.unique(_key(codes[:, a:b]), return_inverse=True)
            n = np.bincount(inv)
            cols = [MOVING.index(k) for k in READS[group]]
            mean = np.stack([np.bincount(inv, moving[:, c]) / n for c in cols], 1)
            self.table[group] = keys, mean

    def save(self, path) -> None:
        np.savez_compressed(
            path, **{f"{g}_{i}": a for g, t in self.table.items() for i, a in enumerate(t)}
        )

    @classmethod
    def load(cls, path) -> Meaning:
        m = cls.__new__(cls)
        with np.load(path) as z:
            m.table = {g: (z[f"{g}_0"], z[f"{g}_1"]) for g in SLOTS}
        return m

    def read(self, codes: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
        """(..., 15) codes -> knobs by name, and the share of code groups never recorded."""
        out, strange = {}, 0.0
        for group, (a, b) in SLOTS.items():
            keys, mean = self.table[group]
            k = _key(codes[..., a:b])
            i = np.searchsorted(keys, k).clip(0, len(keys) - 1)
            strange += float((keys[i] != k).mean()) / len(SLOTS)
            for j, name in enumerate(READS[group]):
                out[name] = mean[i, j]
        return out, strange


def _spells(on: np.ndarray) -> np.ndarray:
    """Lengths in frames of the runs of True in each row of (clips, frames)."""
    edge = np.diff(np.pad(on.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    return np.nonzero(edge == -1)[1] - np.nonzero(edge == 1)[1]


def habits(codes: np.ndarray, talk: np.ndarray, meaning: Meaning) -> dict[str, float]:
    """(clips, frames, 15) codes and (clips, frames) talking -> how these faces behave."""
    k, strange = meaning.read(codes)
    minutes = codes.shape[0] * codes.shape[1] / FPS / 60
    shut = k["open_l"] < SHUT
    blinks = _spells(shut)
    moved = (codes[:, 1:] != codes[:, :-1]).any(-1)
    back = (codes[:, 2:] == codes[:, :-2]).all(-1) & moved[:, 1:]
    still = _spells(~moved)
    jaw = np.abs(np.diff(k["open"], axis=1))
    talking = talk[:, 1:].astype(bool)
    head = np.stack([k["turn_x"], k["turn_y"], k["tilt"]], -1)
    glance = np.hypot(np.diff(k["gaze_x"], axis=1), np.diff(k["gaze_y"], axis=1)) > 0.35
    looks = codes[..., [0, 1, 11, 12]]
    return {
        "blinks_per_minute": len(blinks) / minutes,
        "blink_frames_median": float(np.median(blinks)) if len(blinks) else 0.0,
        "share_shut": float(shut.mean()),
        "share_frames_moving": float(moved.mean()),
        "flicker_per_second": float(back.sum()) / minutes / 60,
        "longest_still_seconds": float(np.percentile(still, 99)) / FPS if len(still) else 0.0,
        "glances_per_minute": float(glance.sum()) / minutes,
        "jaw_motion_talking": float(jaw[talking].mean()),
        "jaw_motion_quiet": float(jaw[~talking].mean()),
        "head_steps_per_minute": float((np.abs(np.diff(head, axis=1)).max(-1) > 0.15).sum())
        / minutes,
        "head_spread": float(head.std(1).mean()),
        "smile_mean": float(k["curve"].mean()),
        "never_recorded": strange,
        "character_changed": float((looks != looks[:, :1]).any(-1).mean()),
    }
