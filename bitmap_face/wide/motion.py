"""
Short performances: a face changing over time, one face per frame.

A clip is a starting face and a few moves on named knobs, each with a start, a
length and an ease. This is how the tokenizer's motion is judged, because every
frame has a right answer. It is also the seed of the bulk data for the next
stage, where a model learns how faces move before it learns why.

A choice (star eyes, a hat) cannot be eased into, so `change` does what an
animator does and hides the swap behind a blink.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from bitmap_face.wide.space import KNOB_NAMES, Face

FPS = 24


def ease(t: float) -> float:
    """Slow out, slow in."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class Move:
    """One knob to one value, starting at a time and taking a while (seconds)."""

    knob: str
    to: float
    at: float
    over: float


def play(start: Face, moves: Sequence[Move], seconds: float) -> list[Face]:
    """The clip's frames. A knob's moves run in order, each from wherever the last one left it."""
    n = round(seconds * FPS)
    tracks = np.repeat(start.knobs[None], n, 0)
    times = np.arange(n) / FPS
    for m in sorted(moves, key=lambda m: m.at):
        i = KNOB_NAMES.index(m.knob)
        begun = times >= m.at
        if not begun.any():
            continue
        origin = tracks[np.argmax(begun), i]
        for k in np.flatnonzero(begun):
            tracks[k, i] = origin + (m.to - origin) * ease((times[k] - m.at) / max(m.over, 1e-6))
    return [Face(k, start.choices) for k in tracks]


def _both(knob: str, to: float, at: float, over: float) -> list[Move]:
    return [Move(f"{knob}_l", to, at, over), Move(f"{knob}_r", to, at, over)]


def _blink(f: Face, at: float) -> list[Move]:
    return [
        *_both("open", 0.0, at, 0.09),
        Move("open_l", f["open_l"], at + 0.13, 0.13),
        Move("open_r", f["open_r"], at + 0.13, 0.13),
    ]


def blink(f: Face) -> list[Face]:
    return play(f, [*_blink(f, 0.5), *_blink(f, 1.4)], 2.0)


def glance(f: Face) -> list[Face]:
    return play(f, [
        Move("gaze_x", 0.9, 0.3, 0.12), Move("turn_x", 0.5, 0.36, 0.35),
        Move("gaze_x", -0.9, 1.1, 0.16), Move("turn_x", -0.5, 1.16, 0.4),
        Move("gaze_x", f["gaze_x"], 1.9, 0.14), Move("turn_x", f["turn_x"], 1.95, 0.35),
    ], 2.5)  # fmt: skip


def nod(f: Face) -> list[Face]:
    down = [(0.3, 0.9), (0.55, -0.3), (0.8, 0.8), (1.05, -0.1), (1.3, f["turn_y"])]
    return play(f, [Move("turn_y", y, t, 0.24) for t, y in down], 1.9)


def shake(f: Face) -> list[Face]:
    side = [(0.3, 0.8), (0.55, -0.8), (0.85, 0.7), (1.15, -0.5), (1.45, f["turn_x"])]
    return play(f, [Move("turn_x", x, t, 0.27) for t, x in side], 2.0)


def smile(f: Face) -> list[Face]:
    return play(f, [
        Move("curve", 1.0, 0.3, 0.6), Move("width", 0.85, 0.3, 0.6),
        Move("lid_bottom", 0.5, 0.5, 0.5), *_both("raise", 0.4, 0.35, 0.4),
        Move("tilt", 0.3, 0.6, 0.6),
    ], 2.0)  # fmt: skip


def gasp(f: Face) -> list[Face]:
    return play(f, [
        *_both("raise", 0.95, 0.3, 0.14), *_both("open", 1.0, 0.32, 0.12),
        Move("eye_size", 0.85, 0.32, 0.14), Move("open", 0.75, 0.38, 0.16),
        Move("width", 0.2, 0.38, 0.16), Move("turn_y", -0.5, 0.34, 0.2),
        *_both("raise", 0.3, 1.3, 0.7), Move("open", 0.2, 1.3, 0.6),
        Move("eye_size", 0.5, 1.3, 0.7), Move("turn_y", 0.0, 1.3, 0.6),
    ], 2.4)  # fmt: skip


def talk(f: Face) -> list[Face]:
    shapes = [(0.45, 0.6), (0.1, 0.45), (0.6, 0.35), (0.25, 0.7), (0.0, 0.5), (0.5, 0.5),
              (0.2, 0.25), (0.65, 0.6), (0.15, 0.6), (0.4, 0.4), (0.0, 0.5)]  # fmt: skip
    moves = _blink(f, 1.0)
    for i, (o, w) in enumerate(shapes):
        moves += [Move("open", o, 0.2 + i * 0.17, 0.15), Move("width", w, 0.2 + i * 0.17, 0.15)]
    return play(f, moves, 2.4)


def sigh(f: Face) -> list[Face]:
    return play(f, [
        *_both("raise", 0.5, 0.2, 0.5), Move("turn_y", -0.4, 0.2, 0.5),
        *_both("open", 0.0, 0.8, 0.3), Move("turn_y", 0.7, 0.9, 0.8),
        *_both("tilt", -0.8, 0.9, 0.6), *_both("raise", -0.2, 0.9, 0.7),
        Move("curve", -0.6, 0.9, 0.7), Move("tilt", -0.3, 0.9, 0.8),
    ], 2.6)  # fmt: skip


def doubt(f: Face) -> list[Face]:
    return play(f, [
        Move("raise_l", 1.0, 0.3, 0.25), Move("raise_r", -0.5, 0.3, 0.25),
        Move("tilt_r", 0.6, 0.3, 0.25), Move("open_r", 0.4, 0.35, 0.25),
        Move("skew", 0.8, 0.6, 0.4), Move("gaze_x", 0.7, 0.8, 0.15), Move("tilt", 0.6, 0.5, 0.6),
    ], 2.0)  # fmt: skip


def bob(f: Face) -> list[Face]:
    """Swaying to something, with whatever floats beside the head floating."""
    n = round(2.4 * FPS)
    out = []
    for k in range(n):
        s = math.sin(2 * math.pi * k / FPS / 1.2)
        c = 0.5 - 0.5 * math.cos(2 * math.pi * k / FPS / 0.6)
        out.append(f.with_(tilt=0.7 * s, turn_x=0.4 * s, turn_y=0.5 * c, float=c))
    return out


def change(a: Face, b: Face, seconds: float = 2.0) -> list[Face]:
    """From one face to quite another: knobs ease, choices swap while the eyes are shut."""
    n = round(seconds * FPS)
    mid = seconds / 2
    out = []
    for k in range(n):
        t = k / FPS
        f = a.lerp(b, ease((t - mid + 0.3) / 0.6))
        lids = min(abs(t - mid) / 0.16, 1.0)  # shut at the swap, open again either side
        out.append(f.with_(open_l=f["open_l"] * ease(lids), open_r=f["open_r"] * ease(lids)))
    return out


CLIPS: dict[str, Callable[[Face], list[Face]]] = {
    "blink": blink, "glance": glance, "nod": nod, "shake": shake, "smile": smile, "gasp": gasp,
    "talk": talk, "sigh": sigh, "doubt": doubt, "bob": bob,
}  # fmt: skip
