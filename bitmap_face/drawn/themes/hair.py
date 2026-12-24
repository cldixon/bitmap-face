"""
Hair and beards: long, short, tied, shaved, soaked, frightened and gone.

A style is one or more masks laid over the head in black, in outline or in grey.
Whatever the hair covers, the eyes, brows and mouth are cut back out of it with a
pixel of paper round them (`_worn`), so a face in a heavy fringe or a big beard
still acts.
"""

from __future__ import annotations

import math
from functools import wraps
from types import SimpleNamespace

import numpy as np

from bitmap_face.drawn.kit import Pen, prop
from bitmap_face.wide import space

ROOM_ABOVE = {"head_w": (0.0, 0.5), "head_h": (0.0, 0.3), "at_y": (0.7, 1.0), "at_x": (-0.5, 0.5)}
ROOM_ROUND = {"head_w": (0.0, 0.3), "head_h": (0.0, 0.3), "at_y": (0.0, 0.7), "at_x": (-0.4, 0.4)}
ROOM_BELOW = {"head_w": (0.0, 0.5), "head_h": (0.0, 0.3), "at_y": (-0.8, -0.2), "at_x": (-0.4, 0.4)}
SHORT = {"head_w": (0.1, 0.9), "head_h": (0.0, 0.7), "at_y": (0.4, 1.0)}
BEARDED = {"head_w": (0.1, 0.9), "head_h": (0.0, 0.5), "at_y": (-1.0, -0.4)}


# -- shared tools ------------------------------------------------------------------


def _grow(m: np.ndarray, n: int = 1) -> np.ndarray:
    """The region and `n` more pixels all round it, with rounded corners."""
    for i in range(n):
        p = np.pad(m, 1)
        m = m | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        if i % 2:
            m = m | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    return m


def _worn(name: str, wants: dict, also: tuple[str, ...] = ()):
    """`prop`, but hair makes way for the features: `f.keep` is where they are.

    A drawing takes pixels out of `f.keep` where the hair really does hide the face.
    """

    def add(draw):
        @wraps(draw)
        def go(cv, f, r):
            bare, before = Pen(), cv.px.copy()
            g = SimpleNamespace(**{**vars(f), "ears": "none"})
            space._head(bare, g, f._layout)
            keep = f.head & (before != bare.px)
            for x, open_ in ((10.5, f.open_l), (20.5, f.open_r)):
                keep |= cv.ellipse_mask(*f.at(x, 13), 3, 3 * open_)
            keep = _grow(keep)
            # From the brows down to the eyes is forehead: the hairline arches over it.
            brow = np.maximum.accumulate(keep, axis=0) & (cv._ys <= f.at(15.5, 13)[1])
            f.keep = keep | brow & f.head
            draw(cv, f, r)
            cv.px[f.keep] = before[f.keep]
            space._extras(cv, f, f._layout)

        return prop(name, replaces=("hat", "extras", *also), wants=wants)(go)

    return add


def _spots(cv, f) -> SimpleNamespace:
    """Every pixel as seen from the head: x, y tilt and turn with the face; X, Y hang straight."""
    X, Y = cv._xs - f.cx, cv._ys - f.cy
    a = f.tilt * 0.32
    x, y = X * math.cos(a) + Y * math.sin(a), Y * math.cos(a) - X * math.sin(a)
    return SimpleNamespace(X=X, Y=Y, x=x, y=y, fx=x - 3.2 * f.sx * f.turn_x, up=1.5 * f.turn_y)


def _root(f, x: float, y: float) -> tuple[float, float]:
    """A spot on the skull, as shares of its radii, tilted with it."""
    a = f.tilt * 0.32
    u, v = x * f.rx, y * f.ry
    return f.cx + u * math.cos(a) - v * math.sin(a), f.cy + u * math.sin(a) + v * math.cos(a)


def _tone(r, *options: str) -> str:
    return r.pick("tone", options or ("black", "black", "light", "grey"))


def _lay(cv, f, mask, tone: str, strands=None, soft: bool = False) -> None:
    """Hair: solid with paper strands, outlined with ink strands, or a grey tint.

    `soft` leaves out the edge round a feature, so a mouth sits in a beard and not in a frame.
    """
    mask = mask & ~f.keep
    edge = space._boundary(mask)
    if soft:
        edge = edge & ~_grow(f.keep)
    if tone == "black":
        cv.px[mask] = 1
    elif tone == "light":
        cv.px[mask] = 0
    else:
        cv.shade(mask, 0.5 if tone == "grey" else 0.25)
    cv.px[edge] = 1
    if strands is not None and tone in ("black", "light"):
        cv.px[mask & ~edge & strands] = int(tone == "light")


def _rope(cv, points, w0: float, w1: float) -> np.ndarray:
    """A lock along a bend of three points, `w0` thick at the root and `w1` at the tip."""
    (ax, ay), (bx, by), (cx, cy) = points
    m = np.zeros_like(cv.px, bool)
    for t in np.linspace(0, 1, 28):
        k0, k1, k2 = (1 - t) ** 2, 2 * t * (1 - t), t * t
        w = max(w0 + (w1 - w0) * t, 0.55)
        x, y = k0 * ax + k1 * bx + k2 * cx, k0 * ay + k1 * by + k2 * cy
        m |= (cv._xs - x) ** 2 + (cv._ys - y) ** 2 <= w * w
    return m


def _step(v: float) -> int:
    return math.floor(v + 0.5)


# -- long hair ---------------------------------------------------------------------


def _long(cv, f, r, wavy: bool) -> None:
    p, puff = _spots(cv, f), r.whole("puff", 1, 3)
    sway = _step(r.wave(1.2) - 1.5 * f.tilt)
    side = r.real("part", -0.6, 0.6) * f.rx
    long = f.ry * r.real("length", 0.75, 1.7)
    drop = np.clip(p.Y / 12, 0, 2)
    ripple = np.sin(p.Y * 2 * math.pi / r.pick("wave", (6, 8))) * 1.2 if wavy else 0
    X = p.X - sway * (drop > 0.5) - ripple
    wide = f.rx + puff - 0.5 + drop * r.real("flare", -0.5, 1.8)
    hang = (np.abs(X) <= wide) & (p.Y > 0)
    if r.chance("pointed", 0.4):
        hang &= p.Y <= long - 0.7 * np.abs(np.abs(X) - f.rx)
    else:
        hang &= p.Y <= long + (np.floor(p.X / 2) % 2 if wavy else 0)
    if r.chance("bangs", 0.35):
        line = -0.52 * f.ry + (np.floor(p.X) % 3 == 0)
    else:
        line = -f.ry + 1 + r.real("slope", 0.35, 0.9) * np.abs(p.fx - side)
    inside = np.abs(X - 0.5 * p.fx + 0.5 * p.x) < f.rx * r.real("window", 0.68, 0.84)
    window = inside & (p.y > line + p.up) | (np.abs(p.X) < f.rx * 0.6) & (p.Y > 0)
    tops = _grow(f.head, puff) & (p.y < 1)
    flow = np.floor(np.abs(X) + (0 if wavy else 0.12 * p.Y)) % 3 == (f.rx // 1) % 3
    _lay(cv, f, (tops | hang) & ~window, _tone(r), flow & (p.y > line - 4))


@_worn("long_straight", ROOM_BELOW)
def _long_straight(cv, f, r):
    _long(cv, f, r, wavy=False)


@_worn("long_wavy", ROOM_BELOW)
def _long_wavy(cv, f, r):
    _long(cv, f, r, wavy=True)


@_worn("hair_over_one_eye", ROOM_BELOW | {"at_y": (0.0, 0.8)})
def _over_one_eye(cv, f, r):
    p, s, puff = _spots(cv, f), r.side(), r.whole("puff", 1, 2)
    sway = _step(r.wave(1.0))
    x = p.fx * s
    # The sweep starts at a parting on the far side and falls across the near eye.
    fall = -f.ry + 1.5 + 0.10 * (x + 0.55 * f.rx) ** 2 * r.real("sweep", 0.8, 1.6)
    front = f.head & (x > -0.55 * f.rx) & (p.y < fall)
    lock = f.head & (x > 1.5) & (p.y < f.ry * r.real("reach", 0.15, 0.6) + 0.5 * x)
    far = f.head & (x <= -0.55 * f.rx) & (p.y < -f.ry * 0.45)
    tops = _grow(f.head, puff) & ~f.head & (p.y < 1)
    long = f.ry * r.real("length", 0.1, 1.2)
    ends = p.X * s - sway * (p.Y > 4)
    hang = ~f.head & (ends > 0) & (ends < f.rx + puff) & (p.Y > 0) & (p.Y < long)
    strands = np.floor(x + 0.03 * (p.y - 4) ** 2) % 4 == 1
    f.keep &= ~((front | lock) & (p.y < f.ry * 0.3))
    _lay(cv, f, front | lock | far | tops | hang, _tone(r), strands)


@_worn("wet_hair", ROOM_ROUND | {"at_y": (-0.5, 0.2)})
def _wet(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "light")
    part = r.real("part", -0.4, 0.4)
    cap = _grow(f.head, 1) & (p.y < -f.ry * 0.62 + p.up)
    _lay(cv, f, cap, tone, np.abs(p.fx - part * f.rx) < 0.6)
    # Limp locks stuck to the sides of the face, each ending in a point.
    n = r.whole("locks", 2, 3)
    for s in (-1, 1):
        for i in range(n):
            x, y = _root(f, s * (0.72 + 0.17 * i), -0.62 + 0.2 * i)
            tip = _step(f.cx + s * (f.rx - 1.5 + 2.6 * i)), y + r.real(f"long{i}{s}", 10, 19)
            lock = _rope(cv, ((x, y), (tip[0], y + 3), tip), 1.7, 0.4)
            _lay(cv, f, lock, tone)
    if r.chance("on_nose", 0.6):
        x, y = _root(f, part, -0.8)
        nose, strand = f.at(15.5, 16), Pen()
        strand.line([(x, y), (nose[0] + 1, nose[1] - 6), nose])
        f.keep &= strand.px == 0
        cv.px[strand.px > 0] = 1
    for i in range(r.whole("drips", 2, 3)):
        s = (-1, 1, r.side())[i]
        t = (r.beat + i * 0.37) % 1.0
        x, y = _step(f.cx + s * (f.rx - 1 + i)), _step(f.cy + f.ry * 0.7 + t * 13)
        drop = "  #\n #.#\n#...#\n#...#\n ###" if r.chance(f"big{i}", 0.4) else " #\n###\n###"
        cv.art(x - 1, y, drop, clear=1)


# -- big hair ----------------------------------------------------------------------


@_worn("afro", ROOM_ROUND | {"at_y": (0.6, 1.0)})
def _afro(cv, f, r):
    p = _spots(cv, f)
    big, high = f.rx + r.real("wide", 2, 5), f.ry + r.real("high", 3, 8)
    bounce = _step(r.wave(0.8))
    angle = np.arctan2(p.Y, p.X)
    lumps = 0.05 * np.cos(angle * r.pick("lumps", (13, 17, 21)))
    ball = np.hypot(p.X / big, (p.Y + 3 + bounce) / high) <= 1 + lumps
    ball &= p.Y < f.ry * r.real("low", 0.0, 0.5)
    half = f.rx * 0.8
    line = -f.ry * r.real("line", 0.6, 0.78) + p.up + 5 * (np.abs(p.fx) / half) ** 4
    window = (np.abs(p.fx) < half + 1) & (p.y > line)
    tone = _tone(r, "black", "black", "black", "light", "grey")
    x, y = cv._xs.astype(int) - int(f.cx), cv._ys.astype(int) - int(f.cy)
    curls = ((x + 2 * y) % 5 == 0) & (y % 2 == 0)
    mask = ball & ~window
    _lay(cv, f, mask, tone, curls if tone == "light" or r.chance("shine") else None)
    if r.chance("band", 0.35):
        band = mask & (p.y > line - 4) & (p.y < line - 1) & (np.abs(p.x) < f.rx + 1)
        cv.shape(band, fill=int(tone != "black"))


@_worn("beehive", ROOM_ABOVE | {"at_y": 1.0, "head_h": 0.0})
def _beehive(cv, f, r):
    p, wob = _spots(cv, f), _step(r.wave(0.8))
    tall = r.real("tall", 10, 12.5)
    base = -f.ry * 0.62
    t = np.clip((base - p.y) / (tall + 0.3 * f.ry), 0, 1.2)
    lean = wob * (t > 0.5)
    wide = f.rx * (0.86 - 0.32 * t) * np.sqrt(np.clip(1.04 - t**3, 0, 1))
    hive = (np.abs(p.x - lean) <= wide) & (p.y <= base + 2) & (t < 1.05)
    window = p.y > base - 1.5 + 0.03 * p.fx**2 * r.pick("line", (1, -0.4)) + p.up
    sides = _grow(f.head, 1) & (np.abs(p.x) > 0.74 * f.rx) & (p.y < f.ry * 0.2) & (p.y > base)
    rings = np.floor(p.y - 0.035 * p.x**2 + 0.15 * p.x + 0.5) % 4 == 0
    _lay(cv, f, hive & ~(window & f.head) | sides, _tone(r), rings)
    if r.chance("ribbon"):
        x, y = _root(f, 0.45 * r.side("bow"), -0.95)
        cv.art(x, y, "##.##\n#.#.#\n##.##", clear=1, anchor="centre")


@_worn("fright_hair", ROOM_ABOVE)
def _fright(cv, f, r):
    p, n = _spots(cv, f), r.whole("spikes", 5, 9)
    cap = _grow(f.head, 1) & (p.y < -f.ry * 0.72 + 0.02 * p.x**2 + p.up)
    fan = r.real("fan", 0.35, 1.1)
    tone = _tone(r, "black", "black", "light")
    for i in range(n):
        a = (i / (n - 1) - 0.5) * 2
        x, y = _root(f, 0.8 * a, -0.9 + 0.35 * a * a)
        shake = _step(r.wave(0.7, i / 2))
        long = r.real(f"long{i}", 6, 11) * (1.1 if tone == "black" else 1.2)
        tip = (x + fan * a * 7 + shake, y - long * (1 - 0.3 * a * a))
        cap |= _rope(cv, ((x, y), ((x + tip[0]) / 2, (y + tip[1]) / 2), tip), 1.9, 0.2)
    _lay(cv, f, cap, tone)


@_worn("bed_head", SHORT | {"head_h": (0.0, 0.4)})
def _bed_head(cv, f, r):
    p = _spots(cv, f)
    cap = _grow(f.head, 2)
    cap &= p.y < -f.ry * 0.68 + 0.035 * p.fx**2 + p.up + (np.floor(p.fx / 2) % 2)
    for i in range(r.whole("tufts", 4, 7)):
        a = r.real(f"angle{i}", -1.35, 1.35)
        x, y = f.cx + 0.88 * f.rx * math.sin(a), f.cy - 0.88 * f.ry * math.cos(a)
        long, bend = r.real(f"long{i}", 4, 7.5), a + r.real(f"bend{i}", -1.6, 1.6)
        nod = _step(r.wave(0.8, i / 3)) if i == 0 else 0
        mid = x + long * 0.6 * math.sin(a), y - long * 0.6 * math.cos(a)
        tip = mid[0] + long * 0.6 * math.sin(bend) + nod, mid[1] - long * 0.6 * math.cos(bend)
        cap |= _rope(cv, ((x, y), mid, tip), 2.6, 0.4)
    _lay(cv, f, cap, _tone(r), np.floor(p.x + 0.4 * p.y) % 5 == 0)


@_worn("windblown", ROOM_ROUND | {"head_h": (0.0, 0.4), "at_y": (0.1, 0.9)})
def _windblown(cv, f, r):
    p, s = _spots(cv, f), r.side()
    cap = _grow(f.head, 1) & (p.y < -f.ry * 0.62 + 0.45 * (p.fx * s + 2) + p.up)
    n = r.whole("locks", 4, 6)
    for i in range(n):
        t = i / (n - 1)
        x, y = _root(f, s * (-0.3 + 1.15 * t), -0.95 + 0.5 * t * t)
        long = r.real(f"long{i}", 7, 12)
        flap = _step(r.wave(1.5, -i / n))
        mid = x + s * long * 0.5, y - 2.5 + flap / 2
        cap |= _rope(cv, ((x, y), mid, (x + s * long, y - 1 + flap)), 2.5, 0.3)
    _lay(cv, f, cap, _tone(r), np.floor(p.y - 0.45 * p.x * s) % 4 == 0)


# -- short hair --------------------------------------------------------------------


@_worn("side_parting", SHORT)
def _side_parting(cv, f, r):
    p, s = _spots(cv, f), r.side()
    x, puff = p.fx * s, r.whole("puff", 1, 2)
    part = -f.rx * r.real("part", 0.3, 0.6)
    over = p.y < -f.ry * 0.78 + 0.32 * (x - part) + p.up
    near = p.y < -f.ry * 0.78 - 1.1 * (x - part) + p.up
    low = f.ry * r.real("low", -0.35, 0.1)
    burns = (np.abs(p.x) > 0.8 * f.rx) & (p.y < low)
    cap = _grow(f.head, puff) & (p.y < low) & (np.where(x > part, over, near) | burns)
    tone = _tone(r)
    _lay(cv, f, cap, tone, np.floor(p.y + 6 - 0.35 * x + 0.03 * x * x) % 4 == 0)
    cut = cap & (np.abs(x - part) < 0.6) & ~f.keep
    cv.px[cut] = int(tone == "light")


@_worn("curtains", SHORT)
def _curtains(cv, f, r):
    p, puff = _spots(cv, f), r.whole("puff", 1, 2)
    part = r.real("part", -0.15, 0.15) * f.rx
    far = np.abs(p.fx - part)
    swing = _step(r.wave(0.7)) * (p.y > -f.ry * 0.3)
    low = f.ry * r.real("low", -0.1, 0.45)
    top = _grow(f.head, puff) & (p.y < -f.ry + 1.5 + 0.075 * far**2 * r.real("open", 0.7, 1.3))
    flick = (np.abs(p.x + swing) > f.rx * 0.72 + 0.12 * (p.y - low)) & (p.y > -f.ry * 0.6)
    lock = _grow(f.head, puff) & flick & (p.y < low)
    tone = _tone(r)
    _lay(cv, f, top | lock, tone, np.floor(far - 0.04 * (p.y - 3) ** 2 + 20) % 4 == 0)
    cv.px[(top | lock) & ~f.keep & (far < 0.6) & (p.y > -f.ry - 1)] = int(tone == "light")


@_worn("quiff", ROOM_ABOVE)
def _quiff(cv, f, r):
    p, s = _spots(cv, f), r.side()
    tone, high = _tone(r), r.real("high", 5, 8)
    bob = _step(r.wave(0.8))
    sides = _grow(f.head, 1) & (np.abs(p.x) > 0.8 * f.rx) & (p.y < f.ry * r.real("burn", -0.3, 0.2))
    if r.chance("shaved", 0.5):
        cv.shade(sides & f.head & (p.y > -f.ry * 0.62) & ~f.keep, 0.5)
        sides &= p.y < -f.ry * 0.5
    crest = high + bob

    def spot(u: float, up: float) -> tuple[float, float]:
        x, y = _root(f, s * u, -1)
        return x, y - up

    # One wave: up from the far temple, over, and curling back under at the tip.
    tip, curl = r.real("tip", 0.8, 1.1), r.real("curl", 2, 4)
    wave = Pen()
    wave.poly(
        [spot(-0.9, -4), spot(-0.75, 1), spot(-0.2, crest * 0.75), spot(0.4, crest)]
        + [spot(tip, crest - 0.5), spot(tip + 0.12, crest - curl), spot(0.85, 0), spot(0.8, -4)],
        fill=1,
    )
    mass = (wave.px > 0) & (~f.head | (p.y < -f.ry * 0.68 + p.up))
    lines = Pen()
    for i in range(r.whole("strands", 2, 3)):
        a, b, c = spot(0.42 * i - 0.5, -2), spot(0.42 * i - 0.4, crest * 0.55), spot(0.8, crest - 2)
        c = c[0], c[1] + 2 * i
        ts = np.linspace(0, 1 - 0.1 * i, 12)
        lines.line(
            [tuple((1 - t) ** 2 * u + 2 * t * (1 - t) * v + t * t * w for u, v, w in zip(a, b, c))
             for t in ts]
        )  # fmt: skip
    _lay(cv, f, mass | sides, tone, lines.px > 0)


@_worn("undercut", ROOM_ABOVE | {"head_h": (0.0, 0.5)})
def _undercut(cv, f, r):
    p, s = _spots(cv, f), r.side()
    x, high = p.x * s, r.real("high", 2, 5)
    fade = f.head & (np.abs(p.x) > 0.76 * f.rx) & (p.y < f.ry * r.real("low", -0.15, 0.15))
    cv.shade(fade & ~f.keep & ~space._boundary(f.head), r.pick("fade", (0.25, 0.5)))
    drop = f.ry * r.real("drop", 0.0, 0.7)
    flop = r.chance("flop", 0.6)
    top = (p.y > -f.ry - high + 0.03 * (x - 3) ** 2) & (np.abs(x - 1) < f.rx * 0.95)
    top &= p.y < -f.ry * 0.66 + 0.1 * x + p.up
    x0, y0 = _root(f, 0.8 * s, -0.75)
    if flop:
        sway = _step(r.wave(0.8))
        top |= _rope(
            cv, ((x0, y0), (x0 + 6 * s, y0 + 1), (x0 + (4 + sway) * s, y0 + drop + 4)), 3, 0.8
        )
    _lay(cv, f, top, _tone(r), np.floor(p.y + 0.05 * (x - 6) ** 2 - 0.2 * x) % 4 == 0)


@_worn("mohawk", ROOM_ABOVE)
def _mohawk(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey")
    if r.chance("stubble", 0.6):
        shaved = f.head & (p.y < -f.ry * 0.45 + 0.02 * p.x**2) & ~space._boundary(f.head)
        cv.shade(shaved & ~f.keep, 0.25)
    if r.chance("fan"):
        n, wide = r.whole("points", 3, 5), r.real("wide", 0.18, 0.32)
        fin = f.head & (np.abs(p.x) < wide * f.rx) & (p.y < -f.ry * 0.7)
        for i in range(n):
            a = 2 * i / (n - 1) - 1
            x, y = _root(f, a * wide * 0.8, -0.88)
            wag = _step(r.wave(0.7))
            tip = x + a * 2.5 + wag, y - r.real("tall", 8, 10) + 2.5 * a * a
            fin |= _rope(cv, ((x, y), ((x + tip[0]) / 2, y - 4), tip), 2.0, 0.4)
        _lay(cv, f, fin, tone)
        return
    # Brushed up into one crest, with a toothed edge.
    wide, tall = r.real("crest", 2.0, 3.5), r.real("tall", 6, 9)
    lean = r.real("lean", -0.35, 0.35) + 0.12 * r.wave()
    x = p.x + lean * (p.y + f.ry)
    teeth = np.abs(np.floor(p.x) % 4 - 1.5)
    fin = (np.abs(x) < wide + 0.12 * (-f.ry - p.y)) & (p.y < -f.ry * 0.62 + p.up)
    fin &= p.y > -f.ry - tall + teeth
    _lay(cv, f, fin, tone, (np.floor(x) % 4 == 1) & (p.y > -f.ry - tall + 4))


@_worn("topknot", ROOM_ABOVE)
def _topknot(cv, f, r):
    p, tone = _spots(cv, f), _tone(r)
    size, flat = r.real("size", 3, 4.6), r.real("flat", 0.75, 1.0)
    line = -f.ry * r.real("line", 0.62, 0.78) + 0.025 * p.fx**2 * r.pick("bend", (1, 0)) + p.up
    cap = _grow(f.head, 1) & (p.y < line)
    if r.chance("shaved", 0.4):
        cap &= np.abs(p.x) < 0.75 * f.rx
        cv.shade(f.head & (np.abs(p.x) > 0.78 * f.rx) & (p.y < -1) & ~f.keep, 0.5)
    x, y = _root(f, r.real("off", -0.35, 0.35), -1)
    _lay(cv, f, cap, tone)
    y -= size * flat - 0.5 + _step(r.wave(0.6))
    x, y = _step(x), max(y, size * flat - 0.5)
    bun = cv.ellipse_mask(x, y, size, size * flat)
    cv.px[_grow(bun)] = 0
    _lay(cv, f, bun, tone)
    if tone == "light" and size > 3.4:
        cv.arc(x, y, size * 0.45, size * 0.4, 150, 330)
    cv.line([(x - 2, y + size), (x + 2, y + size)])
    if r.chance("stick", 0.35):
        cv.line([(x - size - 2, y + 2), (x - size + 1, y + 1)])
        cv.line([(x + size - 1, y - 1), (x + size + 2, y - 2)])
    if r.chance("wisps"):
        for s in (-1, 1):
            a, b = _root(f, 0.8 * s, -0.5)
            cv.line([(a, b), (a + s, b + 4), (a, b + 7)])


# -- tied up -----------------------------------------------------------------------


def _smooth_cap(cv, f, r, p, tone: str) -> None:
    """Hair pulled back from the forehead, perhaps with a parting."""
    line = -f.ry * r.real("line", 0.6, 0.78) + p.up
    line = line + np.abs(p.fx) * r.pick("cap", (0.0, 0.18, 0.5))
    cap = _grow(f.head, r.whole("puff", 1, 2)) & (p.y < line) & (p.y < 0)
    _lay(cv, f, cap, tone, np.abs(p.fx) < 0.6 if r.chance("parted", 0.6) else None)


PLAITS = {
    ("black", 5): " ### \n#.#.#\n##.##",
    ("light", 5): "## ##\n#.#.#\n#...#",
    ("grey", 5): "## ##\n#.#.#\n##.##",
    ("black", 7): " ##### \n##.#.##\n###.###\n#######",
    ("light", 7): " ##.## \n#..#..#\n#.....#\n##...##",
    ("grey", 7): " ##### \n#.#.#.#\n##.#.##\n#.#.#.#",
}


def _plait(cv, path, tone: str, wide: int, tie: str = "tuft") -> None:
    """A braid down a function of depth, `path(y) -> x`, one woven row at a time."""
    rows = PLAITS[tone, wide].split("\n")
    spots = list(path)
    for i, (x, y) in enumerate(spots):
        cv.art(x - wide // 2, y, rows[i % len(rows)])
    x, y = spots[-1]
    ends = {
        "tuft": " ### \n     \n ### \n#####\n# # #",
        "bow": "## ##\n#.#.#\n## ##\n ### \n # # ",
        "bead": " ### \n#...#\n#...#\n ### ",
    }
    cv.art(x - 2, y + 1, ends[tie].replace("     ", " ... "))


@_worn("two_braids", ROOM_ROUND | {"at_y": (-0.6, 0.1)})
def _two_braids(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "light", "grey")
    _smooth_cap(cv, f, r, p, tone)
    n, wide = r.whole("rows", 9, 17), r.pick("wide", (5, 5, 7))
    out, tie = r.chance("stick_out", 0.3), r.pick("tie", ("tuft", "bow", "bead"))
    sway = r.wave(1.2) - 2 * f.tilt
    for s in (-1, 1):
        x = min(max(f.cx + s * (f.rx + 1.2), wide // 2), 31 - wide // 2)
        y = _step(f.cy + f.ry * r.real("root", -0.35, 0.1))
        lean = s * 0.5 if out else sway / n
        _plait(cv, [(_step(x + i * lean), y + i) for i in range(n)], tone, wide, tie)


@_worn("two_buns", ROOM_ABOVE)
def _two_buns(cv, f, r):
    p, tone = _spots(cv, f), _tone(r)
    _smooth_cap(cv, f, r, p, tone)
    size, out = r.real("size", 3.6, 5.2), r.real("out", 0.62, 0.85)
    for s in (-1, 1):
        x, y = _root(f, s * out, -math.sqrt(1 - out * out))
        nod = _step(r.wave(0.6, 0.25 * s))
        x, y = _step(x + s * size * 0.5), _step(y - size * 0.6 + nod)
        bun = cv.ellipse_mask(x, y, size, size)
        cv.px[_grow(bun)] = 0
        _lay(cv, f, bun, tone)
        curl = ".#.\n#..\n.##" if tone == "black" else ".##.\n#..#\n#.#.\n#..."
        if tone != "grey":
            ink = 0 if tone == "black" else 1
            for dy, row in enumerate(curl.split("\n")):
                for dx, c in enumerate(row):
                    if c == "#":
                        cv.set(x - 1 + dx, y - 1 + dy, ink)


@_worn("high_ponytail", ROOM_ABOVE | {"at_y": (0.5, 1.0), "at_x": (-0.6, 0.6)})
def _high_ponytail(cv, f, r):
    p, tone, s = _spots(cv, f), _tone(r), r.side()
    _smooth_cap(cv, f, r, p, tone)
    x, y = _root(f, 0.35 * s, -1.0)
    swing, long = r.wave(1.6) - 2 * f.tilt * s, r.real("long", 8, 17)
    out = r.real("out", 8, 12)
    fat = r.real("fat", 2.3, 3.2)
    end = _step(x + s * (out - 1) + swing), _step(y + long)
    tail = _rope(cv, ((x, y - 2), (x + s * out, y - 8), end), fat, 0.8)
    if r.chance("split", 0.4):
        tail |= _rope(
            cv, ((x, y - 2), (x + s * out, y - 6), (end[0] - 4 * s, end[1] - 2)), fat, 0.6
        )
    cv.px[_grow(tail) & ~f.head] = 0
    _lay(cv, f, tail, tone)
    cv.art(x, y - 2, "##\n##\n##" if tone != "black" else "#.\n#.\n#.", anchor="centre", clear=0)


@_worn("locs", ROOM_ROUND | {"at_y": (-0.6, 0.4)})
def _locs(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "black", "light")
    _smooth_cap(cv, f, r, p, tone)
    n, chin = r.whole("each_side", 2, 3), r.chance("chin_length", 0.4)
    bare = ~(f.head & (np.abs(p.x) < 0.8 * f.rx))
    for i in range(n):
        for s in (-1, 1):
            sway = _step(r.wave(1.0, i * 0.2) - 1.5 * f.tilt)
            a = 0.62 + 0.36 * i / (n - 1)
            x, y = _root(f, s * a, -math.sqrt(1 - a * a))
            long = r.real(f"long{i}{s}", 8, 12) if chin else r.real(f"long{i}{s}", 15, 23)
            down = x + s * (f.rx * (1 - a) + 3.4 * i - 0.5)
            lock = _rope(cv, ((x, y), (down, y + 3), (down + sway, y + long)), 1.5, 1.4)
            lock &= bare
            cv.px[_grow(lock) & ~f.keep & ~f.head] = 0
            _lay(cv, f, lock, tone)
            knots = lock & ~f.keep & (cv._ys % 3 == i) & (np.abs(cv._xs - down - sway / 2) < 1)
            cv.px[knots] = int(tone != "black")
            if r.chance(f"cuff{i}{s}", 0.3):
                cv.art(down - 1.5, y + long * 0.6, "####\n#..#\n####")


@_worn("cornrows", ROOM_ROUND | {"at_y": (-0.5, 0.0), "head_h": (0.4, 0.8)})
def _cornrows(cv, f, r):
    p, gap = _spots(cv, f), r.pick("gap", (3, 4))
    line = -f.ry * r.real("line", 0.5, 0.62) + 0.02 * p.fx**2 + p.up
    cap = _grow(f.head, 1) & (p.y < line)
    k = p.fx * (1 - 0.035 * (p.y + f.ry)) if r.chance("fan") else p.fx + 0.4 * r.side() * p.y
    row = np.floor(k + 60) % gap
    _lay(cv, f, cap, "black")
    cv.px[cap & ~f.keep & (row == 0) & (p.y > -f.ry + 0.5)] = 0
    if r.chance("tails", 0.7):
        n = r.whole("beads", 2, 4)
        for s in (-1, 1):
            x = _step(f.cx + s * (f.rx + 1.5) + r.wave(0.8) - 1.5 * f.tilt)
            y = _step(f.cy - 2)
            cv.line([(f.cx + s * (f.rx - 1), y - 4), (x, y), (x, y + 6)], thick=2)
            for i in range(n):
                cv.art(x - 1, y + 5 + 3 * i, " ## \n#..#\n ## ", clear=0)


@_worn("afro_puffs", ROOM_ABOVE)
def _afro_puffs(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "light", "grey")
    _smooth_cap(cv, f, r, p, tone)
    size, out = r.real("size", 4.8, 6.6), r.real("out", 0.7, 0.9)
    for s in (-1, 1):
        x, y = _root(f, s * out, -math.sqrt(1 - out * out))
        x, y = x + s * size * 0.4, y - size * 0.4 + _step(r.wave(0.6, 0.25 * s))
        turn = np.arctan2(cv._ys - y, cv._xs - x)
        ripple = 0.07 * np.cos(turn * 11)
        puff = np.hypot(cv._xs - x, cv._ys - y) < size * (1 + ripple)
        cv.px[_grow(puff) & ~f.keep] = 0
        dots = (cv._xs + 2 * cv._ys) % 5 == 0
        _lay(cv, f, puff, tone, dots & (cv._ys % 2 == 0))
        a, b = _root(f, s * out * 0.93, -math.sqrt(1 - out * out) * 0.93)
        cv.art(a, b, " # \n#.#\n # ", clear=0, anchor="centre")


@_worn("flat_top", ROOM_ABOVE)
def _flat_top(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "black", "grey", "light")
    tall, flare = r.real("tall", 3, 8), r.real("flare", -0.05, 0.25)
    slope = r.real("slope", -0.2, 0.2)
    rise = -f.ry * 0.6 - p.y
    top = p.y > -f.ry - tall + slope * p.x + _step(r.wave(0.6)) * 0.5
    block = top & (np.abs(p.x) < 0.8 * f.rx + flare * rise) & (rise > 0)
    fade = f.head & (np.abs(p.x) > 0.74 * f.rx) & (p.y < f.ry * 0.1) & ~space._boundary(f.head)
    cv.shade(fade & ~f.keep & (p.y < -f.ry * 0.2), 0.5)
    cv.shade(fade & ~f.keep & (p.y >= -f.ry * 0.2), 0.25)
    _lay(cv, f, block, tone, ((cv._xs + 2 * cv._ys) % 5 == 0) if r.chance("curly") else None)
    if r.chance("line", 0.4) and tone != "light":
        x, y = _root(f, 0.5 * r.side("cut"), -0.95)
        cv.line([(x, y - 3), (x + 2, y)], ink=0)


@_worn("rollers", ROOM_ABOVE)
def _rollers(cv, f, r):
    p, tone = _spots(cv, f), _tone(r)
    _smooth_cap(cv, f, r, p, tone)
    big = r.chance("big")
    art = (
        " ##### \n#.#.#.#\n#######\n#.#.#.#\n ##### " if r.chance("mesh")
        else " ##### \n#.....#\n#.###.#\n#.....#\n ##### "
    )  # fmt: skip
    side = " ### \n#...#\n#.#.#\n#...#\n ### "
    x, y = _root(f, 0, -1.0)
    nod = _step(r.wave(0.6))
    if big:
        cv.art(x, y - 5 + nod, art, clear=1, anchor="centre")
    cv.art(x, y, art, clear=1, anchor="centre")
    for s in (-1, 1):
        for a, on in ((0.75, True), (1.0, r.chance("low", 0.6))):
            if on:
                x, y = _root(f, s * a, -math.sqrt(max(1 - a * a, 0)))
                cv.art(x + s, y - 1, side, clear=1, anchor="centre")


@_worn("powdered_wig", ROOM_ROUND | {"at_y": (0.4, 1.0)})
def _wig(cv, f, r):
    p, high = _spots(cv, f), r.real("high", 3, 7)
    tone = _tone(r, "light", "light", "tint")
    top = np.hypot(p.x / (f.rx * 0.95), (p.y + f.ry * 0.5) / (f.ry * 0.5 + high)) < 1
    waves = np.floor(np.abs(p.x) - 0.08 * (p.y + f.ry) ** 2 + 40) % 4 == 0
    _lay(cv, f, top & (p.y < -f.ry * 0.62 + p.up), tone, waves)
    curl = " ##### \n#.....#\n#.###.#\n#.#...#\n#..###\n ##   "
    small = " ####\n#....#\n#.##.#\n#.#..#\n ####"
    art = r.pick("curl", (curl, small))
    rows = r.whole("rolls", 2, 4)
    for s in (-1, 1):
        x = f.cx + s * (f.rx + 0.5)
        for i in range(rows):
            y = f.cy - f.ry * 0.55 + 5 * i + (_step(r.wave(0.7)) if i == rows - 1 else 0)
            cv.art(x, y, art, flip=s > 0, clear=0, anchor="centre")


# -- going, going ------------------------------------------------------------------


@_worn("balding_tufts", ROOM_ROUND | {"head_h": (0.0, 0.6), "at_y": (0.0, 1.0)})
def _balding(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey")
    n, long = r.whole("tufts", 3, 4), r.real("long", 3, 5)
    for s in (-1, 1):
        tuft = (
            _grow(f.head, 1) & (p.x * s > 0.84 * f.rx) & (np.abs(p.y + 0.15 * f.ry) < 0.35 * f.ry)
        )
        for i in range(n):
            x, y = _root(f, 0.97 * s, -0.42 + 0.55 * i / (n - 1))
            up = r.real(f"up{i}", -1, 3) + (r.wave(0.7) if i == 0 else 0)
            tuft |= _rope(cv, ((x, y), (x + s * long * 0.6, y), (x + s * long, y - up)), 1.5, 0.3)
        _lay(cv, f, tuft, tone)
    x, y = _root(f, 0, -1)
    if r.chance("last_hairs", 0.7):
        for i in range(r.whole("hairs", 1, 3)):
            a, sway = 2 * i - 2, _step(r.wave(1.0, i * 0.2))
            cv.line([(x + a, y), (x + a, y - 2), (x + a + 2 + sway, y - 5)])
    else:
        a, b = _root(f, 0.45 * r.side("shine"), -0.72)
        cv.art(a, b, "  #\n # \n#  ", flip=r.side("shine") > 0, anchor="centre")


@_worn("comb_over", ROOM_ROUND | {"head_h": (0.3, 0.9), "at_y": (0.8, 1.0)})
def _comb_over(cv, f, r):
    """Bald on top: what grows low on one side is laid right over to the other."""
    p, tone, s = _spots(cv, f), _tone(r, "black", "black", "grey"), r.side()
    x, ragged = p.x * s, np.floor(p.Y) % 2
    side = _grow(f.head, 1) & (p.y < 0.12 * f.ry)
    root = side & (x > 0.74 * f.rx - ragged) & (p.y > -0.5 * f.ry)
    far = side & (-x > 0.88 * f.rx - ragged) & (p.y > -0.25 * f.ry)
    _lay(cv, f, root | far, tone)
    lift = max(0.0, r.wave(1.0)) * r.pick("breeze", (1, 2, 3))
    brow = f.at(15.5, 7)[1] - 2
    # one strand inside the skull's line and one or two outside it, a clear pixel apart
    for i, d in enumerate((2.0, -2.0, 4.0)[: r.whole("strands", 2, 3)]):
        reach = 0.35 + 2.3 * r.real(f"over{i}", 0.6, 0.95)
        points = []
        for t in np.linspace(0, 1, 16):
            a = 0.35 + (reach - 0.35) * t
            u, v = s * math.cos(a) * (1 + d / f.rx), -math.sin(a) * (1 + d / f.ry)
            x, y = _root(f, u, v)
            points.append((x, y - (lift * t * t if d > 0 else 0)))
        line = Pen()
        line.line(points)
        cv.px[(line.px > 0) & ~f.keep & ((cv._ys < brow) | (d > 0))] = 1


# -- beards and moustaches ---------------------------------------------------------


def _crop(cv, f, r, p, tone: str) -> None:
    """What the owner of a beard has on top: nothing, a little, or a neat short cut."""
    kind = r.pick("on_top", ("none", "none", "short", "short", "peak", "shadow"))
    if kind == "none":
        return
    line = -f.ry * 0.68 + p.up + (0.4 if kind != "peak" else -0.3) * np.abs(p.fx) * 0.6
    cap = (_grow(f.head, 1) if kind != "shadow" else f.head) & (p.y < line) & (p.y < 0)
    if kind == "shadow":
        cv.shade(cap & ~f.keep, 0.5)
    else:
        _lay(cv, f, cap, tone)


def _beard(cv, f, r, p, long: float, taper: float) -> np.ndarray:
    """From the ears, under the nose and round the chin: `long` below it, narrowing by `taper`."""
    mx, my = f.at(15.5, 22.5)
    u = np.abs(p.x) / f.rx
    lip = my - f.cy - r.pick("lip", (3.5, 4.5))
    top = lip - np.clip(u - 0.5, 0, 1) ** 1.3 * 1.9 * (lip + 0.25 * f.ry)
    top = top + 1.5 * ((u > 0.35) & (u < 0.6))
    below = np.clip((p.Y - 0.35 * f.ry) / (0.65 * f.ry + long), 0, 1.2)
    wide = (f.rx + r.whole("bushy", 0, 1)) * np.clip(1 - below ** (2.6 - 1.2 * taper), 0, 1) ** (
        0.5 + 0.4 * taper
    )
    wide = np.where(p.Y < 0.35 * f.ry, f.rx + 1, wide)
    body = (np.abs(p.X - 0.3 * (mx - f.cx) * below) <= wide) & (below < 1)
    return body & (p.y > top) & (_grow(f.head, 1) | (p.Y > 0.35 * f.ry))


@_worn("big_beard", BEARDED)
def _big_beard(cv, f, r):
    p, tone = _spots(cv, f), _tone(r)
    _crop(cv, f, r, p, tone)
    long = r.real("long", 2, 7) + _step(2 * f.open)
    mask = _beard(cv, f, r, p, long, r.real("taper", 0, 0.5))
    edge = r.pick("edge", ("smooth", "ragged", "forked"))
    if edge == "ragged":
        mask &= p.Y < f.ry + long - 2 + 1.5 * (np.floor(p.X + 60) % 3) - 0.1 * p.X**2
    elif edge == "forked":
        mask &= p.Y < f.ry + long - 6 + 2.2 * np.abs(p.X)
    bend = np.floor(np.abs(p.X) + 0.06 * (p.Y - f.ry) ** 2 + 0.5) % 4 == 2
    strands = bend & (p.Y > 0.6 * f.ry) if tone == "light" or r.chance("strands", 0.6) else None
    _lay(cv, f, mask, tone, strands, soft=True)


@_worn("wizard_beard", BEARDED | {"head_h": 0.0, "at_y": -1.0, "head_w": (0.0, 0.5)})
def _wizard_beard(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "light", "light", "tint", "grey", "black")
    if r.chance("hair", 0.6):
        side = _grow(f.head, 2) & (np.abs(p.x) > 0.84 * f.rx) & (p.y > -0.5 * f.ry)
        _lay(cv, f, side, tone)
    mask = _beard(cv, f, r, p, r.real("long", 7.5, 10.5) + f.open, r.real("taper", 0.5, 1.0))
    sway = _step(r.wave(1.2)) * (p.Y > f.ry * 1.25)
    mask = np.where(sway != 0, np.roll(mask, int(sway.flat[np.abs(sway).argmax()]), 1), mask)
    flow = np.floor(np.abs(p.X - sway) * (1 + 0.03 * p.Y) + 0.5) % 4 == 1
    _lay(cv, f, mask, tone, flow & (p.Y > 0.75 * f.ry) & (np.floor(p.Y / 5) % 3 != 0), soft=True)
    if r.chance("shaven_lip", 0.55):
        return
    x, y = f.at(15.5, 20)
    for s in (-1, 1):
        tip = x + s * r.real("tache", 7, 11), y + r.real("droop", 3, 9)
        lock = _rope(cv, ((x + s, y), (x + s * 6, y - 2), tip), 1.6, 0.5)
        f.keep &= ~lock
        _lay(cv, f, lock, "black" if r.chance("dark_tache", 0.4) else "light")


@_worn("goatee", BEARDED | {"at_y": (-1.0, 0.2)})
def _goatee(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "black", "grey")
    _crop(cv, f, r, p, tone)
    kind = r.pick("kind", ("point", "square", "ring", "patch"))
    x, y = f.at(15.5, 22.5)
    dx, dy = np.abs(cv._xs - x), cv._ys - y
    chin = f.cy + f.ry - y
    jaw = _step(2 * f.open)
    if kind == "ring":
        w = r.real("wide", 6.5, 8)
        mask = (np.hypot(dx / w, (dy - 0.8) / (4.6 + jaw)) < 1) | (dx < w - 2) & (dy > 0)
        mask &= dy < chin + r.whole("long", 0, 3)
    elif kind == "point":
        long = r.real("long", 3, 8)
        mask = (dy > chin - 4) & (
            dx < r.real("wide", 3, 5) * (1 - (dy - chin + 4) / (long + 5)) + 0.6
        )
        mask &= dy < chin + long
    elif kind == "square":
        mask = (
            (dy > chin - 4.5) & (dx < r.real("wide", 2.5, 5)) & (dy < chin + r.real("long", 1, 4))
        )
    else:
        mask = (dx < 1.2) & (dy > 1) & (dy < 5)
        mask |= (dx < 3.2) & (dy > chin - 3) & (dy < chin + 1)
    _lay(cv, f, mask, tone)
    if kind != "ring" and r.chance("tache", 0.5):
        w = r.whole("tache_w", 3, 5)
        cv.line([(x - w, y - 2), (x - 1, y - 4), (x + 1, y - 4), (x + w, y - 2)], thick=1)


@_worn("stubble", {"head_w": (0.1, 1.0), "head_h": (0.2, 1.0)})
def _stubble(cv, f, r):
    p, tone = _spots(cv, f), r.pick("dots", (0.25, 0.25, 0.5))
    _crop(cv, f, r, p, "black")
    mask = f.head & ~space._boundary(f.head) & ~f.keep
    u = np.abs(p.fx) / f.rx
    kind = r.pick("kind", ("full", "jaw", "tache"))
    line = {"full": 0.3 - 0.45 * u, "jaw": 0.72 - 0.75 * u, "tache": 0.22 + 0 * u}[kind]
    mask &= p.y - p.up > line * f.ry
    if kind == "tache":
        mask &= (u < 0.5) | (p.y > 0.6 * f.ry)
    cv.shade(mask, tone)


@_worn("sideburns", SHORT)
def _sideburns(cv, f, r):
    """Chops: thin at the temple, broad and square on the jaw."""
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey")
    low = f.ry * r.real("low", 0.4, 0.7)
    flare = r.real("flare", 0.15, 0.35)
    left, right = f.head.argmax(1)[:, None], 31 - f.head[:, ::-1].argmax(1)[:, None]
    deep = np.minimum(cv._xs - left, right - cv._xs)  # how far in from the cheek's edge
    burn = f.head & (deep < 2 + flare * np.clip(p.y + 0.5 * f.ry, 0, 20))
    burn &= (p.y < low) & (p.y > -0.75 * f.ry)
    line = -f.ry * 0.74 + p.up + 0.03 * p.fx**2
    cap = _grow(f.head, 1) & (p.y < line) if r.chance("hair", 0.6) else burn
    _lay(cv, f, burn | cap, tone)


def _low_mouth(cv, f) -> None:
    """A mouth in the gap between a big moustache and the chin."""
    x, y = f.at(15.5, 25)
    w = 2.0 + 2.2 * f.width
    if f.open > 0.15:
        cv.oval(x, y, w, 0.8 + 1.8 * f.open, fill=1)
    else:
        c = _step(1.4 * f.curve)
        cv.line([(x - w, y - c), (x - w / 3, y), (x + w / 3, y), (x + w, y - c)])


TACHE = {"head_w": (0.1, 1.0), "head_h": (0.4, 1.0)}


@_worn("handlebar_moustache", TACHE, also=("mouth",))
def _handlebar(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey")
    _crop(cv, f, r, p, tone)
    x, y = f.at(15.5, 19.5)
    fat = r.real("fat", 1.6, 2.4)
    out, up = min(r.real("out", 8, 13), f.rx - 2), r.real("up", 1, 3)
    twirl = _step(r.wave(0.9) + 1.2 * f.curve)
    for s in (-1, 1):
        end = x + s * out, y - up - twirl
        lock = _rope(cv, ((x + s * 1.4, y), (x + s * out, y + 4.5), end), fat, 0.6)
        if r.chance("curl"):
            lock |= _rope(cv, (end, (end[0] - s, end[1] - 2), (end[0] - s * 2, end[1])), 0.6, 0.6)
        lock &= ~f.keep | (cv._ys > y - 2)
        f.keep &= ~lock
        _lay(cv, f, lock, tone)
    _low_mouth(cv, f)


@_worn("walrus_moustache", TACHE, also=("mouth",))
def _walrus(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey", "light")
    _crop(cv, f, r, p, tone)
    x, y = f.at(15.5, 20)
    out, droop = r.real("out", 5.5, 9), r.real("droop", 1.5, 5)
    puff = _step(0.8 * r.wave() * (f.open > 0.2))
    fat, tip = r.real("fat", 2.0, 2.8), r.real("tip", 0.6, 2.0)
    whole = np.zeros_like(f.head)
    for s in (-1, 1):
        end = x + s * out, y + droop
        whole |= _rope(cv, ((x + s, y), (x + s * out, y - 1.5 - puff), end), fat, tip)
    f.keep &= ~whole
    _lay(cv, f, whole, tone, (np.abs(cv._xs - x) < 0.6) & (cv._ys > y - 1))
    _low_mouth(cv, f)


@_worn("plaited_beard", BEARDED | {"head_h": 0.0, "at_y": -1.0})
def _plaited_beard(cv, f, r):
    p, tone = _spots(cv, f), _tone(r)
    _crop(cv, f, r, p, tone)
    mask = _beard(cv, f, r, p, 1 + _step(f.open), 0.1)
    combed = np.floor(np.abs(p.X) + 0.5 * p.Y + 40) % 4 == 0
    combed &= (p.Y > 0.3 * f.ry) & (np.floor(p.Y) % 5 != 0)
    _lay(cv, f, mask, tone, combed if tone == "light" else None, soft=True)
    two, wide = r.chance("two", 0.4), r.pick("wide", (5, 7))
    n, sway = r.whole("rows", 5, 8), r.wave(1.4) - f.tilt
    y = _step(f.cy + f.ry + 1 + f.open)
    tie = r.pick("tie", ("tuft", "bow", "bead"))
    for s in (-1, 1) if two else (0,):
        path = [(_step(f.cx + s * 5 + sway * i / n), y + i) for i in range(n)]
        _plait(cv, path, tone, 5 if two else wide, tie)


@_worn("bushy_eyebrows", {"head_w": (0.2, 1.0), "head_h": (0.3, 1.0)}, also=("brows",))
def _bushy(cv, f, r):
    p, tone = _spots(cv, f), _tone(r, "black", "black", "grey")
    if r.chance("hair", 0.4):
        _crop(cv, f, r, p, tone)
    long, fat = r.real("long", 3.8, 5.2), r.real("fat", 1.5, 2.3)
    kind = r.pick("kind", ("tufted", "swept", "droopy"))
    for s, up, tilt in ((-1, f.raise_l, f.tilt_l), (1, f.raise_r, f.tilt_r)):
        x, y = f.at(15.5 + 6 * s, 13)
        y -= 4 + 2.2 * f.eye_size + 1.8 * up
        inner = x - s * long * 0.6, y + 1.6 * tilt
        end = x + s * long, y - 1.6 * tilt + {"tufted": 0, "swept": -3, "droopy": 2}[kind]
        brow = _rope(cv, (inner, (x, y - 1.5), end), fat, 0.8)
        if kind == "tufted":
            for i in range(3):
                a = x + s * (2.4 * i - 2.4)
                brow |= _rope(cv, ((a, y), (a, y - 1), (a + s * 1.5, y - 3 - i % 2)), 1.0, 0.4)
        f.keep &= ~_grow(brow)
        cv.px[_grow(brow) & f.head] = 0
        _lay(cv, f, brow, tone)
