"""
What the picture tokenizer studies: pairs of neighbouring moments, from a mixture.

Every example is two pictures a twenty-fourth of a second apart. Four in ten show
the procedural faces of `wide.sample`; the rest show one of the drawn recipes on
such a face. Most pairs are lifted from a clip (a blink, a nod, talking ...), some
change one face into another, and some do not move at all.

Held-out drawings never appear here; `test_sets` is where they live.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.drawn import kit
from bitmap_face.drawn.sheet import host
from bitmap_face.wide import sample
from bitmap_face.wide.motion import CLIPS, FPS, change

DRAWN_SHARE = 0.6
MOVES = {**CLIPS, "change": None}


def study() -> list[kit.Drawing]:
    return [d for d in kit.load().values() if not kit.held_out(d)]


def test() -> dict[str, list[kit.Drawing]]:
    """Held-out drawings: new things of a known kind, and a kind nobody has seen."""
    ds = [d for d in kit.load().values() if kit.held_out(d)]
    return {
        "new_drawings": [d for d in ds if d.theme != kit.HELD_OUT_THEME],
        "new_theme": [d for d in ds if d.theme == kit.HELD_OUT_THEME],
    }


def moment(d: kit.Drawing | None, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two neighbouring frames of somebody doing something."""
    face = sample.face(rng) if d is None else host(d, rng)
    seed, beat = int(rng.integers(2**31)), float(rng.random())
    move = list(MOVES)[int(rng.integers(len(MOVES)))]
    if move == "change":
        clip = change(face, sample._moved(face, rng))
    else:
        clip = MOVES[move](face)
    i = int(rng.integers(len(clip) - 1))
    a = kit.render(d, clip[i], seed, beat)
    b = kit.render(d, clip[i + 1], seed, beat + 1 / FPS)
    return a, b


def pairs(n: int, seed: int) -> np.ndarray:
    """(n, 2, 128) uint8: packed pictures."""
    rng = np.random.default_rng(seed)
    ds = study()
    out = np.empty((n, 2, 128), np.uint8)
    for i in range(n):
        d = ds[int(rng.integers(len(ds)))] if rng.random() < DRAWN_SHARE else None
        a, b = moment(d, rng)
        out[i, 0], out[i, 1] = np.packbits(a), np.packbits(b)
    return out


def stills(ds: list[kit.Drawing], each: int, seed: int) -> np.ndarray:
    """(len(ds) * each, 32, 32): every drawing on `each` different faces."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [kit.render(d, host(d, rng), int(rng.integers(2**31))) for d in ds for _ in range(each)]
    )


def clips(ds: list[kit.Drawing | None], seed: int) -> list[np.ndarray]:
    """One whole clip (frames, 32, 32) per entry."""
    rng = np.random.default_rng(seed)
    out = []
    for i, d in enumerate(ds):
        face = sample.face(rng) if d is None else host(d, rng)
        s = int(rng.integers(2**31))
        frames = list(CLIPS.values())[i % len(CLIPS)](face)
        out.append(np.stack([kit.render(d, f, s, j / FPS) for j, f in enumerate(frames)]))
    return out


def test_sets(each: int = 12, seed: int = 90210) -> dict[str, np.ndarray]:
    """Every still test, none of it studied: see `test`, plus fresh rolls of what was."""
    from bitmap_face.directed.drawings import DRAWINGS
    from bitmap_face.face32.vocab import keyframes

    rng = np.random.default_rng(seed)
    known = study()
    return {
        "known_drawings_new_faces": stills(known, 2, seed + 1),
        **{k: stills(v, each, seed + 2) for k, v in test().items()},
        "sixteen_old_drawings": np.stack([d.bits for d in DRAWINGS]),
        "procedural": np.stack([kit.render(None, sample.face(rng)) for _ in range(600)]),
        "keyframes": np.stack([k.bits for k in keyframes()]),
    }
