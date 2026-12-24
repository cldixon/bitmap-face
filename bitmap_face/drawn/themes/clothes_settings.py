"""What is below, behind and around the face: clothes at the neck, and places to be in.

Most of these want a smaller head, pushed up or aside, to leave room for the
collar, the bath or the wall. Things behind the head are drawn on a spare canvas
and copied in only where the head is not (`_below`, `_around`).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from bitmap_face.drawn.kit import Pen, character, prop
from bitmap_face.face32 import SIZE
from bitmap_face.wide.space import _boundary

UP = {"head_w": (0.0, 0.4), "head_h": (0.0, 0.35), "at_y": (-1.0, -0.7)}
MID = {"head_w": (0.0, 0.25), "head_h": (0.0, 0.25), "at_y": (-0.3, 0.3)}

# -- helpers -----------------------------------------------------------------------


def _grow(mask: np.ndarray, n: int = 1) -> np.ndarray:
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def _region(points) -> np.ndarray:
    """The pixels of a polygon."""
    p = Pen(SIZE)
    p.poly(points, fill=1, edge=1)
    return p.px == 1


def _chin(f) -> tuple[float, int]:
    """The head's middle column and its lowest row."""
    return f.cx, math.floor(f.cy + f.ry)


def _below(cv, f, back) -> None:
    """Copy `back` in under the cheeks, wherever the head is not."""
    m = ~f.head & (cv._ys > f.cy + f.ry * 0.5)
    cv.px[m] = back.px[m]


def _around(cv, f, back) -> None:
    """Copy `back` in everywhere the head is not."""
    cv.px[~f.head] = back.px[~f.head]


def _cloth(cv, mask: np.ndarray, kind: str, edge: bool = True) -> None:
    """Fill a region with a flat tone or a small pattern."""
    x, y = cv._xs.astype(int), cv._ys.astype(int)
    grey = (x + y) % 2 == 0
    pattern = {
        "white": x < 0,
        "black": x >= 0,
        "grey": grey,
        "light": grey & (y % 2 == 0),
        "dark": grey | (y % 2 == 0),
        "stripes": (x + y) % 4 < 2,
        "bars": y % 3 == 0,
        "pins": x % 3 == 0,
        "dots": (x % 3 == 0) & (y % 3 == 0),
        "checks": (x // 2 + y // 2) % 2 == 0,
        "plaid": (x % 4 == 0) | (y % 4 == 0),
    }[kind]
    cv.px[mask] = pattern[mask]
    if edge:
        cv.px[_boundary(mask)] = 1


def _torso(cv, f, drop: int = 3, neck: float = 4.5) -> np.ndarray:
    """Neck and shoulders under the chin, outlined; the region is handed back."""
    x, y = _chin(f)
    m = _region([
        (x - neck, y - 5), (x + neck, y - 5), (x + neck, y + 1), (x + 17, y + 1 + drop),
        (x + 17, 34), (x - 17, 34), (x - 17, y + 1 + drop), (x - neck, y + 1),
    ])  # fmt: skip
    cv.shape(m)
    return m


def _string(cv, x: float, y: float, length: int, sway: float, ink: int = 1) -> None:
    """A hanging cord with a tip, on a cleared strip."""
    pts = [(x, y), (x + sway * 0.4, y + length / 2), (x + sway, y + length)]
    cv.line(pts, ink=1 - ink, thick=3)
    cv.line(pts, ink=ink)
    ex, ey = round(x + sway), round(y + length)
    for dy in (0, 1):
        cv.set(ex, ey + dy, ink)
        cv.set(ex + 1, ey + dy, ink)


def _mini_face(cv, f, x: int, y: int, rad: int) -> None:
    """Eyes and a mouth for a head a few pixels across, moved by the expression."""
    gap, ey = max(2, round(rad * 0.45)), y - max(1, round(rad * 0.25))
    for s, o in ((-1, f.open_l), (1, f.open_r)):
        ex = x + s * gap + (1 if s < 0 else 0) + round(f.gaze_x)
        if o < 0.25:
            cv.line([(ex - 1, ey), (ex + 1, ey)])
        else:
            cv.box(ex, ey - (1 if o > 0.55 else 0) + round(f.gaze_y * 0.6), ex, ey, fill=1)
    w, my = 1 + round(f.width + 0.2), y + max(2, round(rad * 0.45))
    if f.open > 0.3:
        cv.box(x - w + 1, my, x + w, my + round(1.4 * f.open), fill=1)
    else:
        c = round(1.4 * f.curve)
        cv.line([(x - w, my - c), (x - w + 1, my), (x + w, my), (x + w + 1, my - c)])


FINGERS = """
.##.##.##.
#..#..#..#
#..#..#..#
#..#..#..#
"""

# -- clothes -----------------------------------------------------------------------


def _collar(cv, x: float, y: int, wide: float = 5.0, long: int = 5) -> None:
    for s in (-1, 1):
        cv.poly([(x + s * (wide + 0.5), y - 1), (x + s * 0.5, y + 2), (x + s * 3.5, y + long)])


@prop("collar_and_tie", wants=UP)
def _collar_and_tie(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    body = _torso(back, f, r.whole("drop", 2, 4))
    if r.chance("jacket", 0.6):
        shirt = _region([(x - 6.5, y - 6), (x + 6.5, y - 6), (x + 0.5, y + 12), (x - 0.5, y + 12)])
        _cloth(back, body & ~shirt, r.pick("jacket cloth", ("black", "grey", "dark", "black")))
    lean = r.whole("lean", -2, 2) + round(r.wave(0.6))
    wide = r.pick("blade", (1.5, 2.5, 2.5, 3.5))
    blade = _region(
        [(x - 0.5, y + 3), (x + 0.5, y + 3), (x + wide + lean, 33), (x - wide + lean, 33)]
    )
    back.px[_grow(blade)] = 0
    _cloth(back, blade, r.pick("tie", ("black", "black", "stripes", "dots", "bars")))
    back.box(x - 1.5, y + 1, x + 1.5, y + 3, fill=1)
    _collar(back, x, y, long=r.whole("collar", 4, 6))
    _below(cv, f, back)


BOWS = (
    "##.....##\n####.####\n#########\n####.####\n##.....##",
    "##.....##\n#.##.##.#\n#...#...#\n#.##.##.#\n##.....##",
    ".##...##.\n####.####\n#########\n###.#.###\n##.....##\n#.......#",
    "#.....#\n###.###\n#######\n###.###\n#.....#",
    "###...###\n#.##.##.#\n#.#.#.#.#\n#.##.##.#\n###...###",
)


@prop("bow_tie", wants=UP)
def _bow_tie(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    body = _torso(back, f, r.whole("drop", 2, 4))
    style = r.pick("dress", ("tux", "shirt", "braces", "shirt"))
    if style == "tux":
        front = _region([(x - 7.5, y - 6), (x + 7.5, y - 6), (x + 1.5, y + 12), (x - 1.5, y + 12)])
        _cloth(back, body & ~front, "black")
    if style == "braces":
        for s in (-1, 1):
            back.line([(x + s * 6.5, y + 3), (x + s * 6.5, 31)], thick=2)
    for i in range(3):
        back.set(round(x), y + 7 + 3 * i, 1)
    _collar(back, x, y, wide=4.0, long=4)
    back.art(x, y + 3, r.pick("bow", BOWS), clear=1, anchor="centre")
    _below(cv, f, back)


@prop("turtleneck_over_mouth", replaces=("mouth",), wants=UP)
def _turtleneck_over_mouth(cv, f, r):
    back = Pen(SIZE)
    kind = r.pick("knit", ("pins", "pins", "bars", "grey", "black", "light"))
    _cloth(back, _torso(back, f, r.whole("drop", 2, 4), neck=7.5), kind)
    _below(cv, f, back)
    top = f.at(15.5, r.whole("pulled", 19, 21))[1] - round(f.open + max(f.curve, 0) * 0.6)
    sag = (np.abs(cv._xs - f.cx) < f.rx * 0.5).astype(int) * r.whole("sag", 0, 1)
    cover = _grow(f.head) & (cv._ys >= top + sag)
    _cloth(cv, cover, kind)
    roll = cover & (cv._ys <= top + sag + r.whole("roll", 2, 3))
    cv.shape(roll, fill=1 if kind == "black" and r.chance("dark roll") else 0)


def _tail(cv, x, y, s, r, kind):
    """One end of a scarf streaming out sideways, rippling along its length."""
    lift, amp = r.real("lift", 0.15, 0.6), r.real("amp", 1.0, 2.0)
    n = min(r.whole("long", 11, 17), math.floor(31 - x if s > 0 else x) - 1)
    path = [(math.floor(x) + s * i,
             y + round(-i * lift + amp * min(1, i / 5) * math.sin(2 * math.pi * (r.beat - i / 12))))
            for i in range(n)]  # fmt: skip
    strip = np.zeros((SIZE, SIZE), bool)
    for px, py in path:
        strip |= (cv._xs == px) & (np.abs(cv._ys - py) <= 2)
    cv.px[_grow(strip) & (cv._xs * s > x * s)] = 0
    cv.shape(strip, fill=int(kind == "black"))
    if kind == "striped":
        for i, (px, _) in enumerate(path):
            if i % 5 < 2:
                cv.px[strip & (cv._xs == px)] = 1
    px, py = path[-1]
    for j in (-2, 0, 2):  # the fringe
        cv.set(px + s, py + j, 1)


@prop("scarf_in_wind", wants={**UP, "at_x": (-1.0, 1.0)})
def _scarf_in_wind(cv, f, r):
    x, y = _chin(f)
    s = (1 if f.cx < 15.5 else -1) if abs(f.cx - 15.5) > 0.6 else r.side()
    kind = r.pick("scarf", ("black", "striped", "white", "striped"))
    half, deep = r.whole("half", 7, 9), r.whole("deep", 3, 4)
    wrap = _region([(x - half, y - 2), (x + half, y - 2), (x + half - 1, y + deep),
                    (x - half + 1, y + deep)])  # fmt: skip
    wrap &= ~cv.ellipse_mask(f.cx, f.cy, f.rx, f.ry - 1.5)
    cv.px[_grow(wrap)] = 0
    cv.shape(wrap, fill=int(kind == "black"))
    if kind == "striped":
        cv.px[wrap & (cv._xs.astype(int) % 4 < 2)] = 1
    if r.chance("stub", 0.6):  # the other end hangs in front
        bx, top = round(x) - s * (half - 3), y + deep
        low = min(31, top + r.whole("stub long", 3, 5))
        cv.box(bx - 2, top, bx + 2, low, fill=int(kind == "black"))
        if kind == "striped":
            cv.box(bx - 2, top + 2, bx + 2, top + 2, fill=1)
    _tail(cv, x + s * (half - 1), y, s, r, kind)


@prop("hood_up", under=True, replaces=("hat", "ears"), wants=MID)
def _hood_up(cv, f, r):
    x, y = _chin(f)
    hood = cv.ellipse_mask(f.cx, f.cy - 1, f.rx + 3.2, f.ry + 3.2)
    style = r.pick("style", ("plain", "peak", "ears", "plain"))
    if style == "peak":
        lean = r.whole("lean", -4, 4)
        top = f.cy - f.ry
        hood |= _region([(x - 6, top), (x + lean, top - 7), (x + 6, top)])
    if style == "ears":
        for s in (-1, 1):
            hood |= cv.ellipse_mask(x + s * (f.rx - 2), f.cy - f.ry - 1, 3.5, 3.5)
    body = _region([(x - 9, y - 4), (x + 9, y - 4), (x + 17, y + 3), (x + 17, 34), (x - 17, 34),
                    (x - 17, y + 3)])  # fmt: skip
    kind = r.pick("cloth", ("white", "black", "grey", "light", "dark"))
    _cloth(cv, hood | body, kind)
    ink = 0 if kind in ("black", "dark") else 1
    for s in (-1, 1):
        _string(cv, x + s * 2.5, y + 2, r.whole(f"cord{s}", 3, 5), r.wave(1.2, 0.25 * s), ink)


@prop("ruff_collar", wants=UP)
def _ruff_collar(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    _cloth(back, _torso(back, f, r.whole("drop", 1, 3)), r.pick("doublet", ("black", "grey")))
    step, layers = r.pick("pleats", (3, 4)), r.pick("layers", (1, 1, 2))
    rx, ry = f.rx + r.real("wide", 1.5, 4.0), r.real("tall", 6.5, 7.5)
    for grow in range(layers - 1, -1, -1):  # a white wheel, folded all along its rim
        ruff = back.ellipse_mask(x, y - 1, rx + grow, ry - 1.5 * (layers - 1) + 2 * grow)
        back.px[_grow(ruff)] = 0
        back.shape(ruff)
        for k in range(-5, 6):
            px = x + (k + 0.5 * grow) * step
            if abs(px - x) < rx - 1:
                fold = ruff & (back._ys > y - 1)
                lean = [(x + (px - x) * 0.6, y - 4), (px, y + ry + 2)]
                p = Pen(SIZE)
                p.line(lean)
                back.px[(p.px == 1) & fold] = 1
    m = ~f.head & (cv._ys > f.cy)
    cv.px[m] = back.px[m]


@prop("hoodie_strings", wants=UP)
def _hoodie_strings(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    kind = r.pick("cloth", ("white", "light", "black", "black"))
    ink = 0 if kind == "black" else 1
    _cloth(back, _torso(back, f, r.whole("drop", 3, 4)), kind)
    hood = back.ellipse_mask(x, y + 1, r.whole("hood", 9, 11), r.real("hood tall", 3.0, 3.6))
    back.px[_grow(hood)] = 0  # the hood, lying in a thick roll round the neck
    _cloth(back, hood, kind)
    back.px[back.ellipse_mask(x, y, 5.5, 2.5)] = ink
    if r.chance("zip", 0.4):
        for yy in range(y + 5, 32, 2):
            back.set(round(x), yy, ink)
    _below(cv, f, back)
    for s in (-1, 1):
        _string(cv, x + s * 3.5, y + 3, r.whole(f"cord{s}", 3, 5), r.wave(1.0, 0.2 * s), ink)


PENDANTS = (
    "#.#\n###\n.#.",
    ".#.\n#.#\n.#.",
    ".#.\n.#.\n###\n###",
    ".#.\n###\n.#.",
    "###\n#.#\n###",
)


@prop("bead_necklace", wants=UP)
def _bead_necklace(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    dress = r.pick("dress", ("black", "black", "white", "bars"))
    _cloth(back, _torso(back, f, r.whole("drop", 1, 2)), dress)
    wide, deep = r.whole("wide", 6, 9), r.whole("deep", 4, 5)
    size = r.pick("size", ("small", "big")) if dress == "black" else "chunky"
    bead = {"small": "##\n##", "big": ".#.\n###\n.#.", "chunky": ".##.\n####\n####\n.##."}[size]
    n = {"small": 9, "big": 7, "chunky": 5}[size]
    string = np.zeros_like(f.head)
    for i in range(n):
        a = math.pi * (i + 0.5) / n
        p = Pen(SIZE)
        p.art(x + wide * math.cos(a), y + deep * math.sin(a), bead, anchor="centre")
        string |= p.px == 1
    if r.chance("pendant") and size != "chunky" and y + deep + 3 < 31:
        p = Pen(SIZE)
        art = r.pick("pendant", PENDANTS)
        p.art(x + round(r.wave(0.7)), y + deep + 2, art, anchor="centre")
        string |= p.px == 1
    if dress != "black":
        back.px[_grow(string)] = 0
    back.px[string] = int(dress != "black")
    _below(cv, f, back)


@prop("cape_high_collar", under=True, replaces=("ears", "hat"), wants=MID)
def _cape_high_collar(cv, f, r):
    x, y = _chin(f)
    tip, flare = r.whole("tip", 0, 7), r.whole("flare", 4, 7)
    cape = np.zeros_like(f.head)
    for s in (-1, 1):
        cape |= _region([
            (x, y + 2), (x + s * (f.rx - 2), f.cy), (x + s * (f.rx + flare - 2), f.cy - 2 - tip),
            (x + s * (f.rx + flare), f.cy + 4), (x + s * (f.rx + 2), y + 1), (x + s * 18, y + 5),
            (x + s * 18, 34), (x, 34),
        ])  # fmt: skip
    lining = r.pick("lining", ("black", "black", "grey", "pins", "white"))
    _cloth(cv, cape, "black")
    if lining != "black":
        inner = cape & cv.ellipse_mask(x, f.cy + 2, f.rx + flare - 2.5, f.ry + 3) & (cv._ys < y)
        _cloth(cv, inner, lining, edge=False)
    sway = round(r.wave(0.8))
    cv.line([(x, y + 4), (x + sway, 31)], ink=0)
    for s in (-1, 1):
        cv.disc(x + s * 3.5, y + 3, 1.0, ink=0)
    if r.chance("chain"):
        cv.line([(x - 2.5, y + 3), (x + 2.5, y + 3)], ink=0)


@prop("dungarees", wants=UP)
def _dungarees(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    shirt = r.pick("shirt", ("white", "bars", "dots", "white"))
    _cloth(back, _torso(back, f, r.whole("drop", 2, 3)), shirt)
    kind = r.pick("denim", ("black", "black", "black", "white"))
    ink = 0 if kind == "black" else 1
    half, top = r.pick("bib", (5, 6)), y + r.whole("bib top", 3, 4)
    bib = _region([(x - half, top), (x + half, top), (x + half + 1, 34), (x - half - 1, 34)])
    straps = np.zeros_like(bib)
    for s in (-1, 1):
        a, b = x + s * (half - 1), x + s * (half + r.whole("splay", 1, 3))
        straps |= _region([(a - 1, top + 1), (a + 1, top + 1), (b + 1, y - 5), (b - 1, y - 5)])
    back.px[_grow(bib | straps)] = 0
    _cloth(back, bib | straps, kind)
    back.line([(x - half + 3, top), (x + half - 3, top)])
    lost = r.side("lost") if r.chance("button gone", 0.3) else 0
    for s in (-1, 1):
        if s != lost:
            back.disc(x + s * (half - 1), top + 1, 1.0, ink=1 - ink)
            back.set(round(x + s * (half - 1)), top + 1, ink)
    if r.chance("pocket", 0.5):
        back.box(x - 2, top + 3, x + 2, 33, fill=1 - ink, edge=ink)
    _below(cv, f, back)


KNOT = ".##.##.\n#..#..#\n.##.##.\n.#...#.\n#.....#"
SIDE_KNOT = "..#..\n.#.#.\n..#..\n.#.##\n#..#."


@prop("headscarf", replaces=("hat", "ears"), wants={**UP, "at_y": (-0.8, -0.3)})
def _headscarf(cv, f, r):
    x, y = _chin(f)
    kind = r.pick("cloth", ("dots", "black", "grey", "stripes", "white", "checks", "light"))
    wide = _grow(f.head, r.whole("puff", 1, 2))
    if r.chance("bandana", 0.35):
        face = cv.ellipse_mask(f.cx, f.cy + f.ry * 0.9, f.rx * 1.35, f.ry * 1.58)
        s = r.side()
        cv.art(f.cx + s * (f.rx + 1), f.cy - 1, SIDE_KNOT, flip=s < 0, clear=1, anchor="centre")
        _cloth(cv, wide & ~face, kind)
        return
    face = cv.ellipse_mask(f.cx, f.cy + 2, f.rx - r.real("tight", 2.0, 3.5), f.ry + 0.5)
    face &= cv._ys > f.cy - f.ry * r.real("brim", 0.6, 0.75)
    _cloth(cv, wide & ~face, kind)
    cv.art(x + r.whole("knot at", -1, 1), y + 2, KNOT, clear=1, anchor="centre")


# -- tucked in ---------------------------------------------------------------------


@prop("blanket_wrap", replaces=("hat", "ears"), wants={**MID, "at_y": (-0.6, 0.0)})
def _blanket_wrap(cv, f, r):
    x, y = _chin(f)
    blob = _grow(f.head, r.whole("thick", 3, 4))
    blob |= _region([(x - 9, f.cy), (x + 9, f.cy), (x + 18, 34), (x - 18, 34)])
    face = cv.ellipse_mask(f.cx, f.cy + 1, f.rx - r.real("tight", 1.5, 3.0), f.ry - 2)
    kind = r.pick("cloth", ("plaid", "checks", "bars", "dots", "light", "white", "grey"))
    _cloth(cv, blob & ~face, kind)
    s = r.side()
    fold = [(x - s * 7, y - 1), (x + s * 2, y + 3), (x + s * 14, 32)]
    cv.line([(px, py - 1) for px, py in fold], ink=0)
    cv.line([(px, py + 1) for px, py in fold], ink=0)
    cv.line(fold)


HAND = ".#.#.#.\n#.#.#.#\n#.....#"


@prop("in_bed", replaces=("hat", "ears"), wants={**MID, "at_y": (-0.9, -0.3)})
def _in_bed(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    wall = r.pick("wall", ("white", "light", "pins", "white", "grey"))
    _cloth(back, back._ys < 99, wall, edge=False)
    a, b = r.whole("pillow", 14, 16), f.ry + r.whole("plump", 0, 2)
    pillow = np.abs((back._xs - x) / a) ** 4 + np.abs((back._ys - f.cy) / b) ** 4 <= 1
    back.shape(pillow)
    for s in (-1, 1):
        back.line([(x + s * (a - 2), f.cy - b + 2), (x + s * (a - 4), f.cy - b + 4)])
    _around(cv, f, back)
    top = y - r.whole("pulled", 1, 3) + round(r.wave(0.7))
    cover = cv._ys >= top + (np.abs(cv._xs - x) > r.whole("bulge", 8, 12))
    _cloth(
        cv, cover, r.pick("quilt", ("checks", "plaid", "bars", "dots", "grey", "stripes")), False
    )
    turn = cover & (cv._ys <= top + r.whole("turn", 3, 4))
    cv.shape(turn)
    if r.chance("hands", 0.6):
        for s in (-1, 1):
            cv.art(x + s * r.whole("grip", 5, 7), top, HAND, clear=1, anchor="centre")


@prop("bubble_bath", wants={**UP, "at_y": (-0.8, -0.4)})
def _bubble_bath(cv, f, r):
    x, y = _chin(f)
    rim = min(27, y + r.whole("deep", 0, 1))
    cv.px[cv._ys >= rim] = 0
    side = r.whole("tub", 0, 2)
    tub = _region([(side, rim), (31 - side, rim), (28 - side, 34), (3 + side, 34)])
    _cloth(cv, tub, r.pick("enamel", ("black", "black", "grey", "bars")))
    foam = np.zeros_like(f.head)
    heap = r.whole("heap", 3, 7)
    for k, px in enumerate(range(r.whole("start", -1, 1), 34, 4)):
        lift = min(1.0, abs(px - x) / 14) ** 2 * heap
        rad = r.real(f"foam{k}", 2.0, 3.3)
        top = rim - lift + round(r.wave(0.5, px / 9))
        foam |= cv.ellipse_mask(px, top, rad, rad)
        foam |= (np.abs(cv._xs - px) <= rad) & (cv._ys >= top) & (cv._ys <= rim)
    cv.px[_grow(foam)] = 0
    cv.shape(foam)
    for k in range(8):  # small bubbles in the froth, well inside its edge
        px, py = r.whole(f"px{k}", 1, 30), rim - r.whole(f"py{k}", 0, 5)
        if foam[py - 2 : py + 3, max(0, px - 2) : px + 3].all():
            cv.art(px, py, ".#.\n#.#\n.#." if k % 2 else "#", anchor="centre", clear=1)
    if r.chance("on head", 0.4):  # a dollop on top
        puff = np.zeros_like(foam)
        for dx, up, rad in ((-3, 0, 2.2), (3, 0, 2.2), (0, 1, 3.0)):
            puff |= cv.ellipse_mask(x + dx, f.cy - f.ry + 2 - up, rad, rad)
        cv.shape(puff)
    for k in range(r.whole("bubbles", 1, 3)):
        bx, rad = r.pick(f"bx{k}", (2, 4, 27, 29)), r.pick(f"br{k}", (1.5, 2.3))
        by = (r.whole(f"by{k}", 0, 15) - round(r.beat * 16)) % 16 - 2
        if not _grow(f.head, 3)[max(0, by), bx] and by < rim - heap - 6:
            cv.oval(bx, by, rad, rad)


# -- peeking over and round things -------------------------------------------------


def _bricks(cv, top, r):
    tall, long = r.whole("course", 3, 4), r.pick("brick", (6, 8))
    shift = r.whole("shift", 0, 7)
    for yy in range(top, 32):
        row = (yy - top) // tall
        for xx in range(32):
            joint = (xx + shift + row % 2 * long // 2) % long == 0
            cv.set(xx, yy, int((yy - top) % tall == 0 or joint))


def _stones(cv, top, r):
    yy, row = top, 0
    while yy < 32:
        tall = r.whole(f"stone tall{row}", 3, 5)
        cv.line([(0, yy), (31, yy)])
        xx = r.whole(f"stone at{row}", 0, 5)
        while xx < 32:
            cv.line([(xx, yy), (xx, yy + tall)])
            xx += r.whole(f"stone{row}/{xx}", 4, 9)
        yy, row = yy + tall, row + 1


def _fence(cv, top, r):
    wide, off = r.whole("board", 5, 6), r.whole("off", 0, 5)
    cv.px[cv._ys >= top - 2] = 0
    for xx in range(-6, 38):
        k = (xx + off) % wide
        peak = top - 2 + abs(k - wide // 2) if k else top
        cv.set(xx, peak, 1)
        if k == 0:
            cv.line([(xx, top), (xx, 31)])
    rail = top + r.whole("rail", 5, 7)
    cv.box(-1, rail, 32, rail + 2, fill=0)
    for xx in range(-6, 38):
        if (xx + off) % wide == wide // 2:
            cv.set(xx, rail + 1, 1)


def _hedge(cv, top, r):
    m = cv._ys >= top + 1
    px = -1
    while px < 33:
        rad = r.real(f"leaf{px}", 2.0, 3.6)
        m |= cv.ellipse_mask(px, top + 1, rad, rad)
        px += round(rad) + 1
    _cloth(cv, m, r.pick("leaves", ("grey", "dark", "grey")))
    for k in range(6):
        cv.art(r.whole(f"lx{k}", 0, 29), top + 3 + r.whole(f"ly{k}", 0, 10), ".#.\n###", clear=1)


def _grip(cv, f, top, r, clear=1):
    """Hands hooked over an edge at `top`, either side of the nose."""
    hands = r.pick("hands", ((-1, 1), (-1, 1), (-1,), (1,), ()))
    for s in hands:
        cv.art(f.cx + s * round(f.rx * 0.62), top + 0.5, FINGERS, clear=clear, anchor="centre")


PEEK = {**MID, "at_y": (-0.8, 0.0)}


@prop("behind_wall", replaces=("mouth", "nose"), wants=PEEK)
def _behind_wall(cv, f, r):
    top = f.at(15.5, r.whole("height", 18, 20))[1]
    cv.px[cv._ys >= top] = 0
    style = r.pick("wall", ("brick", "brick", "stone", "fence", "hedge"))
    {"brick": _bricks, "stone": _stones, "fence": _fence, "hedge": _hedge}[style](cv, top, r)
    if style in ("brick", "stone") and r.chance("coping"):
        cv.box(-1, top - 1, 32, top + 1, fill=0)
    if style != "fence":
        _grip(cv, f, top, r)


CUP = "#####.\n#...###\n#...#.#\n#...###\n.###.."
CAKE = "..#..\n..#..\n#####\n#...#\n#####\n#...#\n#####"
BOWL = "#######\n#.....#\n.#...#.\n..###.."


@prop("peeking_over_table", replaces=("mouth", "nose"), wants=PEEK)
def _peeking_over_table(cv, f, r):
    top = f.at(15.5, r.whole("height", 19, 20))[1]
    cv.px[cv._ys >= top] = 0
    cv.line([(0, top), (31, top)])
    if r.chance("cloth", 0.6):
        hem, kind = (
            top + r.whole("hem", 5, 8),
            r.pick("cloth kind", ("checks", "white", "plaid", "light")),
        )
        tooth = r.pick("hem cut", (0, 2, 3))
        drop = hem + ((cv._xs.astype(int) % (2 * tooth) < tooth) if tooth else 0)
        _cloth(cv, (cv._ys > top) & (cv._ys <= drop), kind, edge=False)
        cv.px[(cv._ys > drop) & (cv._ys <= drop + 1)] = 1
        cv.px[cv._ys > drop + 1] = 1
        for s in (-1, 1):
            cv.box(15.5 + s * 11 - 1, hem + 3, 15.5 + s * 11 + 1, 33, fill=0, edge=None)
    else:
        cv.box(-1, top, 32, top + r.whole("slab", 2, 3), fill=0)
        for s in (-1, 1):
            cv.box(15.5 + s * 11 - 1.5, top + 3, 15.5 + s * 11 + 1.5, 33, fill=0)
    s = r.side()
    thing = r.pick("thing", (CUP, CAKE, BOWL, CUP))
    tall = thing.count("\n") + 1
    tx = f.cx + s * (f.rx - 1) - 3
    cv.art(tx, top - tall, thing, flip=s < 0, clear=1)
    if thing is not BOWL:
        for k in range(2):
            lift = round(r.beat * 3 + k * 1.5) % 3
            cv.set(round(tx + 2 + k + (lift % 2)), top - tall - 2 - lift, 1)
    cv.art(f.cx - s * round(f.rx * 0.6), top + 0.5, FINGERS, clear=1, anchor="centre")


DOOR_FINGERS = ".###\n#...\n.###\n#...\n.###\n#...\n.###\n#...\n.###"


@prop("peeking_round_door", wants={**MID, "at_x": (-1.0, 1.0)})
def _peeking_round_door(cv, f, r):
    s = r.side()
    edge = round(f.cx + s * r.whole("hide", 0, 3))
    door = s * (cv._xs - edge) >= 0
    kind = r.pick("door", ("panel", "planks", "black", "panel"))
    _cloth(cv, door, {"panel": "white", "planks": "pins", "black": "black"}[kind], edge=False)
    ink = 0 if kind == "black" else 1
    cv.line([(edge, 0), (edge, 31)])
    cv.line([(edge + s * 2, 0), (edge + s * 2, 31)], ink=ink)
    far = 31 if s > 0 else 0
    if kind == "panel":
        for y0, y1 in ((2, 13), (17, 29)):
            cv.box(edge + s * 5, y0, far - s * 2, y1, fill=None)
    knob_y = round(f.cy) + r.whole("knob", 3, 8)
    cv.disc(edge + s * 6, knob_y, 2.5, ink=1 - ink)
    cv.oval(edge + s * 6, knob_y, 1.5, 1.5, fill=ink, edge=ink)
    if r.chance("fingers", 0.7):
        y = _chin(f)[1] - r.whole("hold", 6, 9)
        cv.art(edge - 3 if s > 0 else edge, y, DOOR_FINGERS, flip=s < 0, clear=1)


@prop("crib_bars", wants=UP)
def _crib_bars(cv, f, r):
    back, (x, y) = Pen(SIZE), _chin(f)
    _torso(back, f, 3)
    _below(cv, f, back)
    rail = y - r.whole("rail", 0, 2)
    thick, gap = r.whole("thick", 2, 3), r.whole("gap", 6, 8)
    dark = int(r.chance("dark bars", 0.5))
    for xx in range(round(x) % gap + gap // 2 - gap, 34, gap):
        cv.box(xx - 2, rail, xx + 2, 33, fill=0, edge=None)
        cv.box(xx - 1, rail, xx + 1, 33, fill=dark)
    cv.box(-1, rail - 1, 32, rail + thick + 1, fill=0, edge=None)
    cv.box(-1, rail, 32, rail + thick, fill=dark)
    for s in (-1, 1):
        grip = x + s * r.whole("grip", 7, 9)
        cv.art(grip, rail + 1, FINGERS.strip(), clear=1, anchor="centre")


# -- out of doors ------------------------------------------------------------------

DAISY = ".#.#.\n#.#.#\n.###.\n#.#.#\n.#.#."
SEEDS = ".#.\n###\n###\n###\n.#."
BUG = ".##.\n#.##\n####\n.##."


@prop("long_grass", wants={**MID, "at_y": (-0.8, -0.3)})
def _long_grass(cv, f, r):
    low = f.at(15.5, r.whole("height", 29, 31))[1]
    xx, k, tips = r.whole("start", -1, 1), 0, []
    grass = cv._ys >= 30
    while xx < 34:
        away = min(1.0, abs(xx - f.cx) / 14)
        tip = low - round(away * away * r.real("rise", 7, 13)) - r.whole(f"jit{k}", 0, 3)
        lean = r.whole(f"lean{k}", -2, 2) + round(r.wave(1.0, xx / 40))
        tips.append((xx + lean, max(2, tip)))
        grass |= _region([(xx - 1.5, 33), tips[-1], (xx + 1.5, 33)])
        xx, k = xx + r.whole(f"step{k}", 4, 6), k + 1
    cv.px[_grow(grass)] = 0
    cv.px[grass] = 1
    side = [t for t in tips if abs(t[0] - f.cx) > 9 and 2 < t[0] < 29]
    if side and r.chance("thing", 0.75):
        tx, ty = r.pick("which", side)
        cv.art(tx, ty - 1, r.pick("thing", (DAISY, SEEDS, BUG, DAISY)), clear=1, anchor="centre")


BOAT = "..#..\n..##.\n..###\n.....\n#####\n.###."
WAVE = (0, -1, -1, 0, 1, 1)


def _swell(cv, y, shift, ink=1, dashed=False):
    for xx in range(32):
        if not dashed or (xx + 3 * y) % 12 < 7:
            cv.set(xx, y + WAVE[(xx + shift) % 6] // (2 if dashed else 1), ink)


@prop("neck_deep_water", wants={**UP, "at_y": (-0.8, -0.2), "at_x": (-0.6, 0.6)})
def _neck_deep_water(cv, f, r):
    x, y = _chin(f)
    line = y - r.whole("deep", 1, 3)
    style = r.pick("water", ("rings", "choppy", "dark", "rings"))
    shift = round(r.beat * 6)
    cv.px[cv._ys >= line - (style != "rings")] = 0
    if style == "rings":
        cv.line([(0, line), (31, line)])
        half = math.sqrt(max(1.0, 1 - ((line - f.cy) / f.ry) ** 2)) * f.rx
        for k in range(4):
            grow = 2 + 4 * k + round(r.beat * 4)
            cv.arc(x, line + 1, half + grow, 1.5 + grow * 0.45, 15, 165)
        cv.px[(cv._ys > line) & ((cv._xs.astype(int) + 2 * cv._ys.astype(int)) % 7 == 0)] = 0
    else:
        dark = style == "dark"
        if dark:
            cv.px[cv._ys > line] = 1
        _swell(cv, line, shift)
        for k, yy in enumerate(range(line + 3, 32, 3)):
            _swell(cv, yy, shift + 2 * k, ink=0 if dark else 1, dashed=True)
    if r.chance("boat", 0.3):
        bx = 3 if f.cx > 15.5 else 25
        cv.art(bx, line - 5 + WAVE[(bx + shift) % 6] // 2, BOAT, clear=1, flip=r.chance("sail"))


FLAKE = ".#.\n###\n.#."


def _falling(r, n: int, period: int, fall: int, sway: float = 0.0):
    """Where n things are on their way down: (x, y, index), wrapping every `period` rows."""
    for k in range(n):
        x0, y0 = r.whole(f"fx{k}", 0, 31), r.whole(f"fy{k}", 0, period - 1)
        for lap in range(-1, 32 // period + 1):
            yy = (y0 + round(r.beat * fall)) % period + lap * period
            yield x0 + round(r.wave(sway, k / 7)), yy, k


@prop("in_snow", replaces=("hat",), wants={**MID, "at_y": (0.0, 0.7)})
def _in_snow(cv, f, r):
    x, y = _chin(f)
    near = _grow(f.head, 2)
    for xx, yy, k in _falling(r, r.whole("flakes", 9, 16), 16, 16, sway=0.8):
        if 0 <= xx < 32 and 0 <= yy < 32 and not near[yy, xx]:
            cv.art(xx, yy, FLAKE if k % 4 == 0 else "#", anchor="centre")
    ph, deep = r.real("phase", 0, 6), r.real("cap", 0.66, 0.8)
    edge = f.cy - f.ry * deep + 1.3 * np.sin(cv._xs * r.real("lumps", 0.6, 1.1) + ph)
    cap = _grow(f.head, r.whole("thick", 1, 3)) & (cv._ys < edge)
    cv.shape(cap)
    top = min(y - r.whole("drift", 0, 3), 29)
    drift = cv._ys >= top + 1.5 * np.sin(cv._xs * 0.35 + ph) + 0.08 * (cv._xs - x) * r.side("slope")
    cv.shape(drift)
    cv.px[drift & (cv._ys == 31)] = 0
    for k in range(4):
        cv.set(r.whole(f"sx{k}", 1, 30), min(31, top + 3 + r.whole(f"sy{k}", 0, 3)), 1)


CLOUDS = (
    (
        "......####........\n.....######..##...\n..#########.####..\n.#################\n"
        "##################\n.################."
    ),
    (
        "..........#####.......\n....###..#######......\n...#############.###..\n"
        ".####################.\n######################\n.####################.\n"
        "...#####....#####....."
    ),
    "....###.......\n..######.###..\n.############.\n##############\n.############.",
)


@prop(
    "in_rain",
    replaces=("hat",),
    wants={**MID, "head_h": (0.0, 0.1), "at_x": (-0.9, 0.9), "at_y": (0.8, 1.0)},
)
def _in_rain(cv, f, r):
    near = _grow(f.head, 1)
    cloud, half, mid = np.zeros_like(near), 40, 15.5
    if r.chance("cloud", 0.7):
        art = r.pick("which", CLOUDS)
        half = art.index("\n") // 2 + 2
        mid = min(32 - half, max(half - 1, round(f.cx) + r.whole("off", -3, 3)))
        p = Pen(SIZE)
        p.art(mid, 3, art.replace(".", " "), flip=r.chance("flip"), anchor="centre")
        cloud = p.px == 1
    slant, long = r.pick("slant", (-1, 0, 1)), r.whole("long", 4, 5)
    fall = round(r.beat * 8)
    for i, col in enumerate(range(-17, 48, 3)):
        for lap in range(-1, 5):
            top = lap * 8 + (i * 5) % 8 + fall
            for yy in range(top, top + long):
                px = col + slant * (yy // 2)
                inside = 0 <= px < 32 and (6 if cloud.any() else 0) <= yy < 32
                if inside and abs(col + slant * 2 - mid) < half and not near[yy, px]:
                    cv.set(px, yy, 1)
    if cloud.any():
        cv.px[_grow(cloud)] = 0
        _cloth(cv, cloud, r.pick("tone", ("black", "black", "white", "light")))


@prop(
    "night_sky",
    under=True,
    replaces=("hat",),
    wants={**MID, "at_x": (-1.0, 1.0), "at_y": (-0.2, 1.0)},
)
def _night_sky(cv, f, r):
    cv.px[:] = 1
    for k in range(r.whole("stars", 9, 16)):
        sx, sy = r.whole(f"sx{k}", 0, 31), r.whole(f"sy{k}", 0, 31)
        big = k % 3 == 0 and (r.beat + r.real(f"tw{k}", 0, 1)) % 1 < 0.5
        cv.art(sx, sy, " . \n...\n . " if big else ".", anchor="centre")
    mx = 5 if f.cx > 15.5 else 26
    mx, my, rad = mx + r.whole("moon x", -1, 1), r.whole("moon y", 4, 7), r.real("moon", 3.5, 5.0)
    cv.disc(mx, my, rad + 1.5, ink=1)
    cv.disc(mx, my, rad, ink=0)
    phase = r.pick("phase", ("crescent", "crescent", "full", "gibbous"))
    s = r.side("lit")
    if phase == "full":
        cv.set(mx - 1, my - 1, 1)
        cv.set(mx + 1, my + 1, 1)
        cv.set(mx + 1, my - 2, 1)
    else:
        bite = rad * (0.45 if phase == "crescent" else 1.1)
        cv.disc(mx + s * bite, my - 1, rad * (0.95 if phase == "crescent" else 0.8), ink=1)
    if r.chance("shooting", 0.3):
        t = round(r.beat * 10)
        sx, sy = (26 if mx < 15 else 2) + t * (-1 if mx < 15 else 1) // 2, 1 + t // 2
        if r.beat < 0.6:
            cv.line([(sx, sy), (sx + (3 if mx < 15 else -3), sy - 2)], ink=0)


# -- framed ------------------------------------------------------------------------


@prop("porthole", replaces=("hat", "ears"),
      wants={"head_w": (0.0, 0.15), "head_h": (0.0, 0.15), "square": 0.0,
             "at_x": (-0.4, 0.4), "at_y": (-0.4, 0.4)})  # fmt: skip
def _porthole(cv, f, r):
    back = Pen(SIZE)
    band = r.real("band", 2.5, 3.5)
    outer = back.ellipse_mask(f.cx, f.cy, f.rx + 1.5 + band, f.ry + 1.5 + band)
    inner = back.ellipse_mask(f.cx, f.cy, f.rx + 1.5, f.ry + 1.5)
    hull = r.pick("hull", ("black", "grey", "white", "dark", "bars"))
    _cloth(back, ~outer, hull, edge=False)
    if hull == "white":
        for k in range(8):
            back.set(2 + 9 * (k % 4), 1 if k < 4 else 30, 1)
    back.shape(_grow(outer), fill=0, edge=None)
    back.shape(outer)
    back.px[inner] = 1  # the dark cabin behind
    n = r.pick("bolts", (6, 8, 12))
    for k in range(n):
        a = 2 * math.pi * (k + 0.5) / n
        back.set(round(f.cx + (f.rx + 1.5 + band / 2) * math.cos(a)),
                 round(f.cy + (f.ry + 1.5 + band / 2) * math.sin(a)), 1)  # fmt: skip
    _around(cv, f, back)


@prop(
    "picture_frame",
    replaces=("hat", "ears"),
    wants={"head_w": (0.0, 0.1), "head_h": (0.0, 0.15), "at_x": (-0.3, 0.3), "at_y": (-0.5, 0.2)},
)
def _picture_frame(cv, f, r):
    back = Pen(SIZE)
    _cloth(back, back._ys < 99, r.pick("ground", ("white", "light", "white", "grey")), edge=False)
    _cloth(back, _torso(back, f, r.whole("drop", 2, 4)), r.pick("coat", ("black", "white", "dark")))
    style = r.pick("frame", ("bold", "double", "oval", "wood", "corners"))
    rim = (np.minimum(back._xs, 31 - back._xs) < 3) | (np.minimum(back._ys, 31 - back._ys) < 3)
    if style == "oval":
        mat = ~back.ellipse_mask(f.cx, f.cy + 2, f.rx + 3, f.ry + 5)
        _cloth(back, mat, r.pick("mat", ("black", "white", "dark")))
        back.box(0, 0, 31, 31, fill=None)
    elif style == "bold":
        back.px[rim] = 1
        back.box(4, 4, 27, 27, fill=None) if r.chance("inner line") else None
    elif style == "wood":
        _cloth(back, rim, r.pick("grain", ("grey", "stripes", "dark")))
        back.px[_boundary(~rim)] = 1
    else:
        back.px[rim] = 0
        back.box(0, 0, 31, 31, fill=None)
        back.box(2, 2, 29, 29, fill=None)
        if style == "corners":
            for cx_, cy_ in ((1.5, 1.5), (29.5, 1.5), (1.5, 29.5), (29.5, 29.5)):
                back.box(cx_ - 2.5, cy_ - 2.5, cx_ + 2.5, cy_ + 2.5, fill=1)
                back.set(round(cx_ - 0.5), round(cy_ - 0.5), 0)
    _around(cv, f, back)


@prop(
    "stage_curtains",
    replaces=("hat",),
    wants={"head_w": (0.0, 0.1), "head_h": (0.0, 0.2), "at_x": (-0.4, 0.4), "at_y": (0.2, 0.8)},
)
def _stage_curtains(cv, f, r):
    back = Pen(SIZE)
    kind = r.pick("cloth", ("black", "white", "black"))
    ink = 0 if kind in ("black", "dark") else 1
    tie, open_ = r.whole("tie", 17, 23), r.whole("open", 4, 8)
    y = back._ys
    pull = np.where(
        y < tie, (y / tie) ** 2 * (15.5 - open_ - 3), 15.5 - open_ - 3 - (y - tie) * 0.25
    )
    dist = np.abs(back._xs - 15.5)
    drape = dist > open_ + pull
    _cloth(back, drape, kind)
    for k in (3, 7):
        back.px[drape & (np.abs(dist - open_ - pull - k) < 0.5)] = ink
    back.px[drape & (y == tie)] = ink
    drop = r.whole("valance", 3, 5)
    swag = drop + r.whole("swag", 1, 2) * (
        np.abs(np.sin(back._xs * math.pi / r.pick("swags", (8, 10.67, 16))))
    )
    val = y <= swag
    _cloth(back, val, "white" if kind != "white" else "black")
    back.px[val & (y == 1) & (back._xs % 2 == 0)] = int(kind != "white")
    if r.chance("lights", 0.6):
        for xx in range(3, 32, r.whole("lamp gap", 5, 7)):
            back.art(xx, 30, ".##.\n#..#\n####", clear=1, anchor="centre")
    _around(cv, f, back)


# -- whole pictures ----------------------------------------------------------------


@character("looking_out_of_tent")
def _looking_out_of_tent(cv, f, r):
    ax = 15 + r.whole("apex", -3, 3)
    top, base = r.whole("top", 1, 4), r.whole("base", 26, 28)
    kind = r.pick("canvas", ("black", "white", "pins", "grey", "white"))
    night = kind != "black" and r.chance("night", 0.4)
    if night:
        cv.px[:] = 1
        for k in range(8):
            cv.set(r.whole(f"sx{k}", 0, 31), r.whole(f"sy{k}", 0, 12), 0)
    tent = _region([(ax, top), (ax + 1, top), (ax + 18, base), (ax - 17, base)])
    cv.px[_grow(tent)] = 0
    _cloth(cv, tent, kind)
    half = r.whole("door", 6, 8)
    door = _region([(ax, top + 6), (ax + 1, top + 6), (ax + 1 + half, base), (ax - half, base)])
    dark = kind != "black"
    cv.shape(door, fill=int(dark), edge=1 if not dark else None)
    cv.px[_boundary(_grow(door)) & tent] = 0 if kind in ("black",) else 1
    cv.line([(0, base), (31, base)], ink=0 if night else 1)
    cv.px[cv._ys > base] = 0 if not night else cv.px[cv._ys > base]
    for xx in range(1, 32, 4):
        cv.set(xx + r.whole(f"tuft{xx}", 0, 2), base + 2, 0 if night else 1)
    rad = r.whole("head", 4, 5)
    hx, hy = (
        ax + round(f.turn_x * 1.5) + r.whole("lean out", -1, 1),
        base - rad - r.whole("up", 0, 2),
    )
    cv.oval(hx + 0.5, hy, rad + 0.5, rad, fill=0, edge=0 if dark else 1)
    if dark:
        cv.px[_boundary(_grow(cv.ellipse_mask(hx + 0.5, hy, rad + 0.5, rad))) & ~door] = 1
    _mini_face(cv, f, hx, hy, rad)
    if r.chance("flag", 0.5) and top > 2:
        flutter = round(r.wave(1.0))
        cv.line([(ax, top), (ax, top - 3)], ink=0 if night else 1)
        cv.line([(ax + 1, top - 3), (ax + 3, top - 3 + flutter)], ink=0 if night else 1)


PLAIN = SimpleNamespace(
    open_l=1.0, open_r=1.0, gaze_x=0.0, gaze_y=0.0, width=0.3, open=0.0, curve=0.0
)


def _bystander(cv, r, key, x, y, rad, look):
    tone = r.pick(f"tone{key}", ("black", "black", "grey", "dark", "black", "white"))
    m = cv.ellipse_mask(x + 0.5, y, rad + 0.5, rad) | _region(
        [(x - rad - 2, 34), (x - rad, y + rad + 1), (x + rad + 1, y + rad + 1), (x + rad + 3, 34)]
    )
    cv.px[_grow(m)] = 0
    _cloth(cv, m, tone)
    if tone == "white":
        who = SimpleNamespace(
            **{**vars(PLAIN), "gaze_x": look, "curve": r.real(f"mood{key}", -0.6, 0.6)}
        )
        _mini_face(cv, who, x, y, rad)


@character("in_a_crowd")
def _in_a_crowd(cv, f, r):
    mx = 15 + r.whole("where", -5, 5)
    for row, (y, rad, step) in enumerate(((5, 3, 8), (12, 4, 10), (19, 5, 13))):
        xx = r.whole(f"start{row}", -3, 2)
        while xx < 35:
            py = y + r.whole(f"bob{row}/{xx}", -1, 1)
            if not (row == 2 and abs(xx - mx) < 10):
                _bystander(cv, r, f"{row}/{xx}", xx, py, rad, 1 if xx < mx else -1)
            xx += step + r.whole(f"gap{row}/{xx}", -1, 1)
    rad = r.whole("me", 6, 7)
    y = 22 + r.whole("low", 0, 2) - round(max(f.open, 0) * 1)
    m = cv.ellipse_mask(mx + 0.5, y, rad + 0.5, rad) | _region(
        [
            (mx - rad - 3, 34),
            (mx - rad, y + rad + 1),
            (mx + rad + 1, y + rad + 1),
            (mx + rad + 4, 34),
        ]
    )
    cv.px[_grow(m, 2)] = 0
    cv.shape(m)
    cv.px[_boundary(cv.ellipse_mask(mx + 0.5, y, rad + 0.5, rad))] = 1
    _mini_face(cv, f, mx, y, rad)
