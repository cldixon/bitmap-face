"""
Random faces, and the two kinds of pair the tokenizer learns from.

Three faces in ten start from a named expression, since those are the ones that
have to be right; the rest draw every group at random, which is where props,
odd heads and lopsided looks come from. Nothing is stored: a seed is a dataset.

Some combinations are never shown. `WITHHELD` lists pairs of choices that the
sampler refuses, so there is a test the training set cannot have leaked into:
each half has been seen thousands of times, the two together never.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bitmap_face.face32 import vocab
from bitmap_face.wide.space import (
    BASE,
    CHOICES,
    GROUPS,
    HIGH,
    KNOB_GROUP,
    KNOB_NAMES,
    LOW,
    OPTIONS,
    Face,
    from_params,
    render,
)

WITHHELD: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("eye_style", "star"), ("mouth_style", "wave")),
    (("eye_style", "heart"), ("mouth_style", "grid")),
    (("eye_style", "cross"), ("hat", "crown")),
    (("eye_style", "shades"), ("mouth_style", "lick")),
    (("eye_style", "spiral"), ("symbol", "question")),
    (("mouth_style", "fangs"), ("hat", "bow")),
    (("mouth_style", "cat"), ("hat", "headphones")),
    (("mouth_style", "moustache"), ("hat", "catears")),
    (("glasses", "round"), ("hat", "tophat")),
    (("symbol", "bulb"), ("hat", "bob")),
)

#: How often each choice is its plain default; the rest is shared evenly.
_PLAIN = {
    "nose": 0.6, "ears": 0.75, "eye_style": 0.22, "brow_style": 0.5, "mouth_style": 0.3,
    "hat": 0.35, "glasses": 0.75, "symbol": 0.5, "side": 0.6,
}  # fmt: skip


def withheld(face: Face) -> bool:
    return any(face[a] == x and face[b] == y for (a, x), (b, y) in WITHHELD)


def _random_knobs(rng: np.random.Generator) -> np.ndarray:
    """Half near the resting value, half anywhere, so both subtle and extreme are common."""
    anywhere = rng.uniform(LOW, HIGH)
    near = BASE.knobs + rng.normal(0, 0.25, len(LOW)) * (HIGH - LOW) / 2
    by_group = rng.random(len(GROUPS))[KNOB_GROUP] < 0.6
    return np.clip(np.where(by_group, anywhere, near), LOW, HIGH).astype(np.float32)


def _random_choices(rng: np.random.Generator) -> np.ndarray:
    out = []
    for _, name, options in CHOICES:
        plain = rng.random() < _PLAIN[name]
        out.append(0 if plain else int(rng.integers(1, len(options))))
    return np.array(out, np.int64)


def _tidy(face: Face, rng: np.random.Generator) -> Face:
    """What people do and noise does not: eyes move together, and most faces are level."""
    kw: dict[str, float] = {}
    if rng.random() < 0.6:
        kw["open_r"] = face["open_l"]
    if rng.random() < 0.25:  # a wink
        kw["open_l" if rng.random() < 0.5 else "open_r"] = 0.0
    if rng.random() < 0.5:
        kw["raise_r"], kw["tilt_r"] = face["raise_l"], face["tilt_l"]
    for name, p in (("tears", 0.88), ("sweat", 0.88), ("blush", 0.85)):
        kw[name] = 0.0 if rng.random() < p else float(rng.uniform(0.5, 1))
    for name, p in (("tilt", 0.45), ("slide", 0.6), ("skew", 0.4)):
        if rng.random() < p:
            kw[name] = 0.0
    if rng.random() < 0.35:
        kw.update(turn_x=0.0, turn_y=0.0)
    if rng.random() < 0.35:
        kw.update(head_w=1.0, head_h=1.0, square=0.0, jaw=0.0)
    return face.with_(**kw)


def face(rng: np.random.Generator) -> Face:
    """One face, never a withheld one."""
    while True:
        f = _tidy(Face(_random_knobs(rng), _random_choices(rng)), rng)
        if rng.random() < 0.3:
            plain = from_params(vocab.sample(rng).params)
            # The expression keeps its eyes, brows and mouth; the rest may be anyone's.
            keep = [g for g in ("head", "pose", "wear", "extra") if rng.random() < 0.6]
            f = f.take(plain, ["eyes", "brows", "mouth", *keep])
        if not withheld(f):
            return f


@dataclass(frozen=True)
class Lesson:
    """Two faces, one with some of the other's parts, and one part way between them."""

    a: Face
    b: Face
    groups: np.ndarray  # (7,) bool: the groups `mixed` takes from b
    mixed: Face
    t: float
    between: Face


def _moved(f: Face, rng: np.random.Generator) -> Face:
    """The same character a moment later: knobs move in some groups, choices stay."""
    groups = rng.random(len(GROUPS)) < 0.5
    k = np.where(groups[KNOB_GROUP], _random_knobs(rng), f.knobs)
    return _tidy(Face(k, f.choices), rng)


def lesson(rng: np.random.Generator) -> Lesson:
    while True:
        a = face(rng)
        b = _moved(a, rng) if rng.random() < 0.6 else face(rng)
        groups = rng.random(len(GROUPS)) < 0.5
        mixed = a.take(b, np.flatnonzero(groups))
        t = float(rng.uniform(0.05, 0.95))
        between = a.lerp(b, t)
        if not (withheld(b) or withheld(mixed)):
            return Lesson(a, b, groups, mixed, t, between)


def lessons(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ls = [lesson(rng) for _ in range(n)]
    return {
        "a": np.stack([render(x.a) for x in ls]),
        "b": np.stack([render(x.b) for x in ls]),
        "mixed": np.stack([render(x.mixed) for x in ls]),
        "between": np.stack([render(x.between) for x in ls]),
        "groups": np.stack([x.groups for x in ls]),
        "knobs_a": np.stack([x.a.knobs for x in ls]),
        "knobs_b": np.stack([x.b.knobs for x in ls]),
        "choices_a": np.stack([x.a.choices for x in ls]).astype(np.uint8),
        "choices_b": np.stack([x.b.choices for x in ls]).astype(np.uint8),
        "t": np.array([x.t for x in ls], np.float32),
    }


def withheld_faces(n: int, seed: int) -> list[Face]:
    """Faces built around a pair of choices the training set never contains."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        (a, x), (b, y) = WITHHELD[len(out) % len(WITHHELD)]
        out.append(face(rng).with_(**{a: x, b: y}))
    return out


__all__ = ["KNOB_NAMES", "OPTIONS", "WITHHELD", "Lesson", "face", "lesson", "lessons"]
