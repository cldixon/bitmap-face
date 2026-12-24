"""
The shared way to draw a new prop, feature or character.

A drawing is a small function. It is handed a canvas, the face it is drawn for,
and its own dice, and it puts pixels down:

    @prop("lollipop")
    def _(cv, f, r):
        x, y = f.at(19, 24)                       # a spot on the default head, moved with this one
        cv.disc(x + 6, y + 2, r.real("size", 2, 4))
        cv.line([(x, y), (x + 4, y + 2)])

`prop` draws on top of an ordinary face (and may take over its eyes, brows,
mouth ...); `character` draws the whole picture itself, but still from the
face's expression, so that it can blink, talk and look about.

Two rules make a drawing usable for motion as well as for stills:

* Everything about who it is comes from `r`, by name. The same name always
  gives the same value within one clip.
* Everything that moves comes from `f` (the expression, the pose) or from
  `r.beat`, a clock that runs 0 -> 1 and wraps.

Which drawings are for training and which are for testing is decided by their
names (`held_out`), before anyone has seen how well a model does on them.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import pkgutil
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from bitmap_face.face32 import SIZE
from bitmap_face.face32.canvas import Canvas, trace
from bitmap_face.wide import space
from bitmap_face.wide.space import BASE, CHOICE_NAMES, KNOB_NAMES, OPTIONS, Face, snap

#: The parts of an ordinary face a prop may replace.
PARTS = ("hat", "nose", "eyes", "brows", "glasses", "mouth", "extras", "ears", "outline")
#: One theme nobody trains on, so there is a test on a whole new kind of thing.
HELD_OUT_THEME = "pastimes"
HELD_OUT_SHARE = 0.15


class Pen(Canvas):
    """`face32`'s canvas with the shapes a drawing needs. Ink is 1, paper is 0."""

    def line(self, points: Iterable[tuple[float, float]], ink: int = 1, thick: int = 1) -> None:
        """A clean one-pixel polyline; `thick` 2 or 3 widens it."""
        for x, y in trace(points):
            for dx, dy in (
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 1),
                (-1, 0),
                (0, -1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            )[: {1: 1, 2: 4}.get(thick, 9)]:
                self.set(x + dx, y + dy, ink)

    def shape(self, mask: np.ndarray, fill: int | None = 0, edge: int | None = 1) -> None:
        """A region in front of what is there: filled, with a one-pixel edge inside its rim."""
        if fill is not None:
            self.px[mask] = fill
        if edge is not None:
            self.px[space._boundary(mask)] = edge

    def oval(self, cx, cy, rx, ry, fill: int | None = 0, edge: int | None = 1) -> None:
        self.shape(self.ellipse_mask(cx, cy, rx, ry), fill, edge)

    def disc(self, cx, cy, r, ink: int = 1) -> None:
        self.px[self.ellipse_mask(cx, cy, r, r)] = ink

    def box(self, x0, y0, x1, y1, fill: int | None = 0, edge: int | None = 1) -> None:
        """Corners included."""
        x0, x1, y0, y1 = *sorted((x0, x1)), *sorted((y0, y1))
        self.shape(
            (self._xs >= x0 - 0.5) & (self._xs < x1 + 0.5)
            & (self._ys >= y0 - 0.5) & (self._ys < y1 + 0.5), fill, edge,
        )  # fmt: skip

    def poly(
        self, points: Sequence[tuple[float, float]], fill: int | None = 0, edge: int | None = 1
    ) -> None:
        """A closed polygon, by the even-odd rule."""
        inside = np.zeros((self.size, self.size), bool)
        for (x0, y0), (x1, y1) in zip(points, [*points[1:], points[0]]):
            if y0 == y1:
                continue
            crosses = (self._ys >= min(y0, y1)) & (self._ys < max(y0, y1))
            inside ^= crosses & (self._xs < x0 + (self._ys - y0) * (x1 - x0) / (y1 - y0))
        if fill is not None:
            self.px[inside] = fill
        if edge is not None:
            self.line([*points, points[0]], ink=edge)

    def arc(self, cx, cy, rx, ry, start: float, end: float, ink: int = 1, thick: int = 1) -> None:
        """Part of an ellipse, in degrees: 0 is right, 90 is down."""
        n = max(6, int(abs(end - start) / 6))
        a = [math.radians(start + (end - start) * i / n) for i in range(n + 1)]
        self.line([(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in a], ink, thick)

    def art(
        self, x, y, text: str, flip: bool = False, clear: int = 0, anchor: str = "corner"
    ) -> None:
        """Pixels by hand: '#' ink, '.' paper, space leaves what is there.

        `clear` empties that many pixels round the drawing first, so it does not
        tangle with the face. `anchor="centre"` places it by its middle.
        """
        a = space._art(text)
        if flip:
            a = a[:, ::-1]
        if anchor == "centre":
            x, y = x - (a.shape[1] - 1) / 2, y - (a.shape[0] - 1) / 2
        x, y = math.floor(x + 0.5), math.floor(y + 0.5)
        if clear:
            grown = np.pad(a >= 0, clear)
            for _ in range(clear):
                p = np.pad(grown, 1)
                grown = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            space._stamp(self, x - clear, y - clear, np.where(grown, 0, -1).astype(np.int8))
        space._stamp(self, x, y, a)

    def shade(self, mask: np.ndarray, tone: float = 0.5) -> None:
        """Tone by a fixed dot pattern: about 0.25, 0.5 or 0.75 of the pixels are ink."""
        x, y = self._xs.astype(int), self._ys.astype(int)
        half = (x + y) % 2 == 0
        dots = {0.25: half & (y % 2 == 0), 0.5: half, 0.75: half | (y % 2 == 0)}
        pattern = dots[min(dots, key=lambda k: abs(k - tone))]
        self.px[mask] = pattern[mask]

    def invert(self, mask: np.ndarray) -> None:
        self.px[mask] ^= 1


class Dice:
    """Random choices by name: the same name gives the same answer all through a clip."""

    def __init__(self, seed: int, beat: float = 0.0) -> None:
        self.seed = int(seed)
        #: 0 -> 1 and round again, about every second: steam, a bounce, a swing.
        self.beat = beat % 1.0

    def _rng(self, name: str) -> np.random.Generator:
        h = hashlib.blake2b(f"{self.seed}/{name}".encode(), digest_size=8).digest()
        return np.random.default_rng(int.from_bytes(h, "little"))

    def real(self, name: str, low: float, high: float) -> float:
        return float(self._rng(name).uniform(low, high))

    def whole(self, name: str, low: int, high: int) -> int:
        """Both ends included."""
        return int(self._rng(name).integers(low, high + 1))

    def pick(self, name: str, options: Sequence):
        return options[int(self._rng(name).integers(len(options)))]

    def chance(self, name: str, p: float = 0.5) -> bool:
        return bool(self._rng(name).random() < p)

    def side(self, name: str = "side") -> int:
        """-1 for the picture's left, 1 for its right."""
        return 1 if self.chance(name) else -1

    def wave(self, size: float = 1.0, phase: float = 0.0) -> float:
        """A smooth swing between -size and size, once per beat."""
        return size * math.sin(2 * math.pi * (self.beat + phase))


class Look(SimpleNamespace):
    """A face as a drawing sees it: every knob and choice by name, and where things are.

    cx, cy, rx, ry   the head's middle and radii, in pixels
    sx, sy           how big the head is against the default one (1.0)
    at(x, y)         where a spot on the default head has gone on this one.
                     Default spots: eyes (10.5, 13) and (20.5, 13), brows y 7,
                     nose (15.5, 18), mouth (15.5, 22.5), chin (15.5, 30),
                     cheeks (6, 19) and (25, 19), ears (0.5, 15) and (30.5, 15).
    head             (32, 32) bool: the pixels inside the head
    """

    def at(self, x: float, y: float) -> tuple[int, int]:
        u, v = self._place(x, y)
        return math.floor(u + 0.5), math.floor(v + 0.5)


def look(face: Face) -> Look:
    f = SimpleNamespace(
        **dict(zip(KNOB_NAMES, snap(face.knobs).tolist())),
        **{n: OPTIONS[n][int(i)] for n, i in zip(CHOICE_NAMES, face.choices)},
    )
    at = space._layout(f)
    head = space._head(Pen(SIZE), f, at)
    return Look(
        **vars(f), cx=at.cx, cy=at.cy, rx=at.rx, ry=at.ry, sx=at.sx, sy=at.sy, head=head,
        _place=at.place, _layout=at,
    )  # fmt: skip


Draw = Callable[[Pen, Look, Dice], None]


@dataclass(frozen=True)
class Drawing:
    name: str
    theme: str
    draw: Draw
    #: "over" draws on a finished face, "under" before it, "whole" draws everything.
    kind: str = "over"
    replaces: tuple[str, ...] = ()
    #: Knobs it needs, as fixed values or (low, high) ranges, e.g. a smaller head to leave room.
    wants: dict[str, float | tuple[float, float]] | None = None


DRAWINGS: dict[str, Drawing] = {}


def _register(d: Drawing) -> None:
    if d.name in DRAWINGS and DRAWINGS[d.name].draw.__code__ != d.draw.__code__:
        raise ValueError(f"two drawings are called {d.name!r}")
    unknown = set(d.replaces) - set(PARTS) | set(d.wants or {}) - set(KNOB_NAMES)
    if unknown or not re.fullmatch(r"[a-z0-9_]+", d.name):
        raise ValueError(f"{d.name}: unknown {sorted(unknown)} or a bad name")
    DRAWINGS[d.name] = d


def prop(
    name: str, *, replaces: Sequence[str] = (), under: bool = False, wants: dict | None = None
):
    """Something on, in front of or beside an ordinary face."""

    def add(fn: Draw) -> Draw:
        theme = fn.__module__.rsplit(".", 1)[-1]
        _register(Drawing(name, theme, fn, "under" if under else "over", tuple(replaces), wants))
        return fn

    return add


def character(name: str, *, wants: dict | None = None):
    """A whole picture, drawn from scratch but moved by the same expression."""

    def add(fn: Draw) -> Draw:
        _register(Drawing(name, fn.__module__.rsplit(".", 1)[-1], fn, "whole", (), wants))
        return fn

    return add


def held_out(d: Drawing) -> bool:
    """Whether a drawing is kept for testing. Decided by its name alone."""
    if d.theme == HELD_OUT_THEME:
        return True
    h = hashlib.blake2b(f"held out/{d.name}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2**64 < HELD_OUT_SHARE


def fit(d: Drawing, face: Face, seed: int) -> Face:
    """The face with whatever the drawing needs of it (head size and so on)."""
    if not d.wants:
        return face
    r = Dice(seed)
    kw = {k: r.real(f"wants/{k}", *v) if isinstance(v, tuple) else v for k, v in d.wants.items()}
    return face.with_(**kw)


def render(d: Drawing | None, face: Face = BASE, seed: int = 0, beat: float = 0.0) -> np.ndarray:
    """One picture, (32, 32) uint8. `d` None is the plain face."""
    cv = Pen(SIZE)
    if d is None:
        return space.render(face)
    face = fit(d, face, seed)
    f, r = look(face), Dice(seed, beat)
    if d.kind == "whole":
        d.draw(cv, f, r)
        return cv.px
    if d.kind == "under":
        d.draw(cv, f, r)
    g, at = SimpleNamespace(**vars(f)), f._layout
    if "ears" in d.replaces:
        g.ears = "none"
    head = f.head
    if "outline" not in d.replaces:
        space._head(cv, g, at)
    steps = {
        "hat": lambda: space._hat(cv, g, at, head), "nose": lambda: space._nose(cv, g, at),
        "eyes": lambda: space._eyes(cv, g, at), "brows": lambda: space._brows(cv, g, at),
        "glasses": lambda: space._glasses(cv, g, at), "mouth": lambda: space._mouth(cv, g, at),
        "extras": lambda: space._extras(cv, g, at),
    }  # fmt: skip
    for part, step in steps.items():
        if part not in d.replaces:
            step()
    if d.kind == "over":
        d.draw(cv, f, r)
    return cv.px


def load(theme: str | None = None) -> dict[str, Drawing]:
    """Import every theme (or one) and return the drawings by name."""
    from bitmap_face.drawn import themes

    for m in pkgutil.iter_modules(themes.__path__):
        if m.name == theme or (theme is None and not m.name.startswith("_")):
            importlib.import_module(f"{themes.__name__}.{m.name}")
    return {n: d for n, d in sorted(DRAWINGS.items()) if theme is None or d.theme == theme}
