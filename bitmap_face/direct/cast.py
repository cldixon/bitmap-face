"""
The cast: characters that a recorded performance can be given to.

    who = ordinary(rng)  or  member(drawing, rng)
    pictures = who.act(moving)      # (frames, 15) knobs of `motion.knobs` -> (frames, 32, 32)
    who.portrait()                  # the same character at rest, eyes open

`ordinary` people are the procedural faces: other heads, hair, hats, eyes and glasses.
Members of the cast come from the hand-drawn recipes of `drawn.themes`: a robot, a teapot,
someone in ski goggles or a powdered wig. Only drawings that can carry a performance are in
it. A blink and an open mouth must show, and a passing state (tears, a wave, a rain cloud)
is not someone to be. A drawing's own clock is stopped, so all that moves is the person.

Drawings that `kit.held_out` sets aside are never given to anyone in training.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from bitmap_face.drawn import kit
from bitmap_face.motion.coded import WHERE, character
from bitmap_face.wide.space import BASE, Face

#: Themes about who someone is, or what they have on them; the rest are about a passing moment.
THEMES = (
    "people", "creatures", "eyewear_masks", "hair", "headwear", "styles", "clothes_settings",
    "eyes", "mouths", "held_things", "pastimes",
)  # fmt: skip
SHOWS = {"blink": 3, "talk": 4}  # least pixels that must change
AT_REST = {"open_l": 0.7, "open_r": 0.7}


def shows(d: kit.Drawing, seeds: int = 5) -> dict[str, float]:
    """Pixels that a blink and an open mouth change: the median over a few rolls of the dice."""
    calm = BASE.with_(**AT_REST)
    changed = {"blink": calm.with_(open_l=0, open_r=0), "talk": calm.with_(open=0.7)}
    return {
        k: float(np.median([(kit.render(d, f, s) != kit.render(d, calm, s)).sum()
                            for s in range(seeds)]))
        for k, f in changed.items()
    }  # fmt: skip


@cache
def cast(held_out: bool = False) -> tuple[kit.Drawing, ...]:
    return tuple(
        d for d in kit.load().values()
        if d.theme in THEMES and kit.held_out(d) == held_out
        and all(v >= SHOWS[k] for k, v in shows(d).items())
    )  # fmt: skip


@dataclass(frozen=True)
class Actor:
    face: Face  # what stays put: the head, the styles
    drawing: kit.Drawing | None = None
    seed: int = 0

    def act(self, moving: np.ndarray) -> np.ndarray:
        """Each distinct pose is drawn once."""
        each, back = np.unique(moving, axis=0, return_inverse=True)
        out = np.empty((len(each), 32, 32), np.uint8)
        for i, m in enumerate(each):
            knobs = self.face.knobs.copy()
            knobs[WHERE] = m
            out[i] = kit.render(self.drawing, Face(knobs, self.face.choices), self.seed)
        return out[back.reshape(-1)]

    def portrait(self) -> np.ndarray:
        still = BASE.with_(**AT_REST).knobs[WHERE]
        return self.act(np.asarray(still)[None])[0]


def ordinary(rng: np.random.Generator, plain: float = 0.25) -> Actor:
    """`plain` is the share of the plain round face."""
    return Actor(BASE if rng.random() < plain else character(rng))


def member(d: kit.Drawing, rng: np.random.Generator) -> Actor:
    """A drawing on somebody: half the time the plain face, else a head of their own."""
    who = BASE if rng.random() < 0.5 else character(rng).with_(glasses="none")
    if rng.random() < 0.7:
        who = who.with_(hat="none")
    return Actor(who, d, int(rng.integers(2**31)))


__all__ = ["Actor", "cast", "member", "ordinary", "shows"]
