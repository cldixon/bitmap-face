"""
Mouths: ways of drawing one, and things held in it.

Every mouth here is built on `Lips`: a centre line that bends with `f.curve`,
leans with `f.skew` and the head's tilt, and parts by `f.open`. Things held in
the mouth hang from that line, so they wag when the face talks.
"""

from __future__ import annotations

import math

import numpy as np

from bitmap_face.drawn.kit import Pen, prop

MOUTH = ("mouth",)
SPAN = [i / 16 for i in range(-16, 17)]


class Lips:
    """Where the mouth is, how wide, and how it bends."""

    def __init__(self, f, wide=1.0, least=0.0, dx=0.0, dy=0.0, bend=2.6):
        x, y = f.at(15 + dx, 22 + dy)
        self.f, self.x, self.y, self.bend = f, x + 0.5 + round(2 * f.slide), y + 0.5, bend
        size = min(1.0, 0.45 + 0.55 * f.sx)
        self.hw = min(max((2.2 + 5 * f.width) * wide, least) * size, f.rx - 2.5)
        self.lean = 0.26 * f.tilt
        #: How far down it can go before it meets the chin.
        self.room = max(2.0, f.cy + f.ry - 2.0 - self.y)

    def at(self, t):
        """The centre line's height at t, -1 (left corner) to 1 (right corner)."""
        f = self.f
        bow = f.curve * self.bend * (0.5 - t * t)
        return self.y + bow - 1.6 * f.skew * t + t * self.hw * self.lean

    def spot(self, t, dy=0.0):
        return self.x + t * self.hw, self.at(t) + dy

    def line(self, cv, a=-1.0, b=1.0, dy=0.0, ink=1, thick=1):
        ts = [a + (b - a) * i / 24 for i in range(25)]
        cv.line([self.spot(t, dy) for t in ts], ink, thick)

    def gap(self, cv, up, down, round_=0.7):
        """The region from `up` above the line to `down` below it, closing at the corners."""
        t = (cv._xs - self.x) / self.hw
        bulge = np.clip(1 - t * t, 0, 1) ** round_
        mid = self.at(np.clip(t, -1, 1))
        inside = (cv._ys >= mid - up * bulge - 0.5) & (cv._ys <= mid + down * bulge + 0.5)
        return (np.abs(t) <= 1) & inside

    def band(self, cv, up, down):
        """The same, but square at the ends."""
        t = (cv._xs - self.x) / self.hw
        mid = np.floor(self.at(np.clip(t, -1, 1)) + 0.5)
        return (np.abs(t) <= 1) & (cv._ys >= mid - up) & (cv._ys <= mid + down)


def rim(mask):
    p = Pen(mask.shape[0])
    p.shape(mask, fill=None)
    return p.px == 1


def grow(mask, n=1):
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def rod(cv, p, q, thick=3.0, fill=0, edge=1, clear=1):
    """A straight bar from p to q, with paper round it. Returns its pixels."""
    (x0, y0), (x1, y1) = p, q
    n = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    along = (cv._xs - x0) * ux + (cv._ys - y0) * uy
    off = np.abs((cv._xs - x0) * uy - (cv._ys - y0) * ux)
    thick += 1.4 * min(abs(ux * uy) * 3, 1)  # a slanted bar needs more to stay hollow
    m = (along >= -0.5) & (along <= n + 0.5) & (off <= thick / 2)
    if clear:
        cv.px[grow(m, clear)] = 0
    cv.shape(m, fill, edge)
    return m


def talk(cv, f, r, lips, teeth=None):
    """An ordinary good mouth to hold things in. Returns how far the lower lip has dropped."""
    if f.open < 0.15:
        lips.line(cv)
        return 0.0
    down = min(1.0 + 4.5 * f.open, lips.room)
    m = lips.gap(cv, 0.5 + f.open, down)
    cv.fill(m)
    if r.chance("teeth", 0.6) if teeth is None else teeth:
        top = lips.at(np.clip((cv._xs - lips.x) / lips.hw, -1, 1)) - f.open
        cv.fill(m & ~rim(m) & (cv._ys <= top + 2), 0)
    return down


def roomy(f):
    """The side of the head with more room beside it (use with a wanted `at_x`)."""
    return -1 if f.at_x > 0 else 1


def bulge(cv, f, m):
    """Swell the head's outline by a region: cheeks, a jaw."""
    cv.px[m] = 0
    cv.px[rim(f.head | m) & grow(m, 1)] = 1


# -- mouths ------------------------------------------------------------------


@prop("full_lips", replaces=MOUTH)
def _full_lips(cv, f, r):
    p = Lips(f, wide=r.real("wide", 0.9, 1.2), least=r.real("least", 4.6, 6.2), bend=1.8)
    fat, dark = r.pick("fat", (2, 3)), r.chance("dark", 0.6)
    part = 4.5 * f.open if f.open > 0.15 else 0.0
    t = (cv._xs - p.x) / p.hw
    m = p.gap(cv, fat + 0.3 * part, fat + 0.7 * part + r.pick("pout", (0, 1)), 0.75)
    dip = (np.abs(cv._xs - p.x) < 1) & (cv._ys < p.at(0) - fat - 0.3 * part + 0.6)
    m &= ~dip  # in the middle of the upper lip
    cv.px[grow(m)] = 0
    cv.shape(m, int(dark))
    hole = p.gap(cv, 0.3 * part, 0.7 * part) & (np.abs(t) < 0.8)
    if part:
        cv.shape(hole, 1, 0 if dark else 1)
        if r.chance("teeth"):
            cv.fill(hole & (cv._ys < p.at(0) - 0.3 * part + 1.6), 0)
    else:
        p.line(cv, -0.75, 0.75, ink=0 if dark else 1)
    if dark and r.chance("gloss", 0.6):
        x, y = p.spot(0.35, fat - 0.6 + 0.7 * part)
        cv.set(round(x), round(y), 0)
    if r.chance("mole", 0.35):
        x, y = p.spot(1.2 * r.side("mole side"), -3)
        cv.set(round(x), round(y))


@prop("crooked_smirk", replaces=MOUTH)
def _crooked_smirk(cv, f, r):
    p, s = Lips(f, wide=0.95, least=4.5), r.side()
    lift = r.real("lift", 2.5, 4.0) * (0.7 + 0.5 * f.curve)

    def spot(u, dy=0.0):  # u: 0 at the flat corner, 1 at the raised one
        return p.x + s * p.hw * (2 * u - 1), p.y + 1.2 - lift * u**2.4 + dy

    cv.line([spot(i / 16) for i in range(17)], thick=r.pick("thick", (1, 1, 2)))
    if f.open > 0.15:
        us = [0.3 + 0.65 * i / 10 for i in range(11)]
        drop = 2 + 5 * f.open
        low = [spot(u, drop * math.sin(math.pi * (u - 0.3) / 0.7) ** 0.7) for u in us[::-1]]
        cv.poly([spot(u) for u in us] + low, fill=1)
        if r.chance("teeth", 0.7):
            cv.line([spot(u, 1) for u in us[2:-2]], ink=0)
    x, y = spot(1)
    x, y = round(x), round(y)
    if r.chance("dimple", 0.7):
        cv.line([(x + s, y - 2), (x + 2 * s, y - 1), (x + 2 * s, y), (x + s, y + 1)])
    if r.chance("crease", 0.4):
        cv.line([(round(p.x) - 1, round(p.y) + 4), (round(p.x) + 1, round(p.y) + 4)])


@prop("bitten_lip", replaces=MOUTH)
def _bitten_lip(cv, f, r):
    p, s = Lips(f, least=4.5), r.pick("where", (-0.45, 0.0, 0.45))
    gap = 3.2 * f.open
    if f.open > 0.15:
        cv.fill(p.gap(cv, 0.5, 1 + gap))
    else:
        p.line(cv)
    x, y = p.spot(s)
    x, y, n = math.floor(x), round(y), r.pick("teeth", (2, 2, 3))
    w, h = r.pick("tooth", (2, 3)), 2
    x -= (n * (w + 1)) // 2
    cv.art(x, y, "\n".join(["#" * (n * (w + 1) + 1)] + [("#" + "." * w) * n + "#"] * h))
    # the lip rolls up round the teeth
    low = y + h + 1 + round(gap * 0.6)
    cv.line([(x - 1, low - 1), (x, low), (x + n * (w + 1), low), (x + n * (w + 1) + 1, low - 1)])
    if r.chance("fold"):
        cv.line([(x + 2, low + 2), (x + n * (w + 1) - 2, low + 2)])


@prop("trembling_lip", replaces=MOUTH)
def _trembling_lip(cv, f, r):
    p, k = Lips(f, wide=1.15, least=6), r.pick("waves", (1.5, 2))
    size = r.real("size", 1.0, 1.5)

    def wave(t):
        return size * math.sin(math.pi * k * t + 2 * math.pi * r.beat)

    if f.open > 0.15:
        ts = SPAN[1:-1]
        top = [p.spot(t, 0.5 * wave(t)) for t in ts]
        low = [p.spot(t, wave(t) + (1 + 5 * f.open) * (1 - t * t) ** 0.6) for t in ts[::-1]]
        cv.poly(top + low, fill=1)
    else:
        cv.line([p.spot(t, wave(t)) for t in SPAN])
    y = p.at(0) + 3 + 5 * f.open
    if r.chance("pout", 0.7) and y < f.cy + f.ry - 2:
        cv.line([(p.x - 2, y), (p.x - 1, y + 1), (p.x + 1, y + 1), (p.x + 2, y)])
    if r.chance("creases", 0.6):
        for s in (-1, 1):
            x, y = p.spot(s * 1.0)
            cv.line([(x + 2 * s, y - 1), (x + 3 * s, y + 1)])


def _teeth(cv, m, x, step, gap_y=None):
    """Rule a region into teeth: paper, an edge, uprights every `step`."""
    cv.shape(m)
    cv.fill(m & ((np.floor(cv._xs - math.floor(x)) % step) == 0))
    if gap_y is not None:
        cv.fill(m & gap_y)


@prop("gritted_teeth", replaces=MOUTH)
def _gritted_teeth(cv, f, r):
    p = Lips(f, wide=r.real("wide", 1.0, 1.35), least=5.5)
    h = r.pick("height", (2, 3))
    part = round(3 * f.open)
    m = p.band(cv, h, h + part)
    t = (cv._xs - p.x) / p.hw
    m &= ~(
        (np.abs(cv._xs - p.x) > p.hw - 1)
        & (p.band(cv, h, h + part) != p.band(cv, h - 1, h - 1 + part))
    )
    mid = np.floor(p.at(np.clip(t, -1, 1)) + 0.5)
    _teeth(cv, m, p.x, r.pick("tooth", (3, 4)), (cv._ys >= mid) & (cv._ys <= mid + part))
    if r.chance("strain", 0.6):
        for s in (-1, 1):
            x, y = p.x + s * (p.hw + 2), p.at(s)
            cv.line([(x, y - 2), (x + s, y), (x, y + 2 + part)])


@prop("gap_tooth", replaces=MOUTH)
def _gap_tooth(cv, f, r):
    p = Lips(f, wide=1.15, least=5.5)
    m = p.gap(cv, 1.2, min(2.6 + 5 * f.open, p.room), 0.5)
    cv.fill(m)
    t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
    high = r.pick("tooth height", (2, 3))
    inner = m & ~rim(m)
    top = inner & (cv._ys <= p.at(t) - 1.2 + high + 0.3)
    cv.fill(top, 0)
    col = np.floor(cv._xs - math.floor(p.x))
    missing = r.pick("missing", ("middle", "one", "two", "chip"))
    a = {"middle": 0, "one": 3 * r.side(), "two": -4, "chip": 1}[missing]
    lost = (col >= a) & (col <= a + (0 if missing == "chip" else 1))
    if missing == "two":
        lost |= (col >= 4) & (col <= 5)
    if missing == "chip":
        lost &= cv._ys > p.y
        cv.fill(top & (col == 0))
    cv.fill(top & lost)
    if missing != "middle":
        cv.fill(top & (col % 3 == 0) & (missing != "chip"))
    if f.open > 0.6 and r.chance("tongue"):
        y = p.at(0) + min(2.6 + 5 * f.open, p.room)
        cv.fill(cv.ellipse_mask(p.x, y, p.hw * 0.5, 2) & inner, 0)


@prop("buck_teeth", replaces=MOUTH)
def _buck_teeth(cv, f, r):
    p = Lips(f, wide=r.real("wide", 0.9, 1.2), least=4.5)
    if f.open > 0.15:
        cv.fill(p.gap(cv, 0.5, min(1 + 5 * f.open, p.room)))
    else:
        p.line(cv)
    w, h = r.pick("tooth", ((2, 3), (3, 3), (3, 4), (2, 4)))
    x, y = math.floor(p.x) - w, math.floor(p.at(0) + 0.5)
    rows = ["#" * (2 * w + 3)] + ["#" + "." * w + "#" + "." * w + "#"] * h
    style = r.pick("style", ("square", "round", "apart"))
    if style == "round":
        rows.append(" " + "#" * w + " " + "#" * w + " ")
    elif style == "square":
        rows.append("#" * (2 * w + 3))
    else:
        rows = [q[: w + 1] + "# #" + q[w + 2 :] if i else q for i, q in enumerate(rows)]
        rows.append("#" * (w + 2) + " " + "#" * (w + 2))
        x -= 1
    cv.art(x, y, "\n".join(rows))


@prop("dental_braces", replaces=MOUTH)
def _dental_braces(cv, f, r):
    p = Lips(f, wide=1.3, least=6.5)
    part = round(3 * f.open)
    m = p.gap(cv, 2.2, 3 + part, 0.4)
    cv.shape(m, fill=1)
    t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
    mid = np.floor(p.at(t) + 0.5)
    inner = m & ~rim(m)
    rows = [(-1, 1)] if part else [(-2, 2)]
    if part and r.chance("both rows", 0.6):
        rows.append((part + 1, part + 3))
    col = np.floor(cv._xs - math.floor(p.x))
    step = r.pick("step", (3, 4))
    for a, b in rows:
        teeth = inner & (cv._ys >= mid + a) & (cv._ys <= mid + b)
        cv.fill(teeth, 0)
        wire = teeth & (cv._ys == mid + (a + b) // 2)
        cv.fill(wire & ((col % step != 0) | r.chance("full wire")))
        block = teeth & (np.abs(cv._ys - mid - (a + b) // 2) <= 1)
        cv.fill(block & (col % step == 1))


@prop("belly_laugh", replaces=MOUTH)
def _belly_laugh(cv, f, r):
    p = Lips(f, wide=r.real("wide", 1.3, 1.6), least=7, dy=-2)
    laugh = 0.5 + 0.5 * abs(math.sin(math.pi * r.beat))
    deep = min(p.room - 1, 2.5 + (4 + 5 * f.open) * (0.6 + 0.4 * laugh))
    m = p.gap(cv, 0.5, deep, 0.5)
    cv.px[grow(m)] = 0
    cv.fill(m)
    t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
    inner = m & ~rim(m)
    if r.chance("teeth", 0.7):
        cv.fill(inner & (cv._ys <= p.at(t) + 1.6), 0)
    y = p.at(0) + deep
    tongue = cv.ellipse_mask(p.x + r.pick("tongue", (-1, 0, 1)), y + 0.5, p.hw * 0.55, deep * 0.45)
    cv.fill(tongue & inner, 0)
    if r.chance("groove"):
        cv.line([(p.x - 0.5, y - deep * 0.3), (p.x - 0.5, y)])
    if r.chance("cheeks", 0.6):
        for s in (-1, 1):
            x, y = p.spot(s)
            cv.line([(x + s, y - 2), (x + 2 * s, y - 1)])


@prop("yelling", replaces=MOUTH)
def _yelling(cv, f, r):
    p = Lips(f, wide=r.real("wide", 0.75, 1.1), least=4.0, dy=-2, bend=1.5)
    shake = round(r.wave(0.7)) if f.open > 0.3 else 0
    deep = min(p.room - 1, 3 + 8 * f.open)
    m = p.gap(cv, 1 + f.open, deep, 0.35)
    cv.px[grow(m)] = 0
    cv.fill(m)
    t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
    inner = m & ~rim(m)
    cv.fill(inner & (cv._ys <= p.at(t) - 1 - f.open + 2.2), 0)
    x, y = math.floor(p.x), round(p.at(0) + 1.5)
    if deep > 6:
        if r.chance("uvula", 0.6):
            cv.art(x, y, "..\n..")
            cv.set(x + shake, y + 2, 0)
        tongue = cv.ellipse_mask(p.x, p.at(0) + deep, p.hw * 0.6, 2.2)
        cv.fill(tongue & inner, 0)
    if r.chance("shout lines", 0.7):
        for s in (-1, 1):
            u, v = p.spot(s)
            u += s * (3 + shake)
            for dy, slant in ((-1, -1), (2, 0), (5, 1)):
                cv.line([(u, v + dy), (u + 2 * s, v + dy + slant)])


@prop("sceptical_purse", replaces=MOUTH)
def _sceptical_purse(cv, f, r):
    s = r.side()
    p = Lips(f, wide=0.4, least=2.4, dx=r.pick("off", (2, 3, 4)) * s, bend=1.5)
    if f.open > 0.15:
        cv.oval(p.x, p.at(0), 1.6 + f.width, 1.2 + 2 * f.open, fill=1)
    elif r.chance("bunched"):
        x, y = p.spot(0)
        cv.art(x - 0.5, y, " ## \n#..#\n####\n#..#\n ## ", anchor="centre")
    else:
        p.line(cv, thick=2)
    # the cheek it is pushed into, and creases on the other side
    x, y = p.x + s * (p.hw + 3), p.at(0)
    cv.line([(x - s, y - 3), (x, y - 2), (x, y + 1), (x - s, y + 2)])
    if r.chance("creases", 0.7):
        x = p.x - s * (p.hw + 2)
        cv.line([(x, y - 2 - f.open), (x - s, y - 3 - f.open)])
        cv.line([(x, y + 2 + f.open), (x - s, y + 3 + f.open)])


@prop("puffed_cheeks", replaces=("mouth", "ears"), wants={"head_w": (0.0, 0.6)})
def _puffed_cheeks(cv, f, r):
    held = 1 - 0.6 * f.open  # talking lets the air out
    size = r.real("size", 4.2, 5.8)
    for s in (-1, 1):
        rr = size * held + (0.4 * r.wave() if r.chance("strain") else 0)
        x, y = f.at(15.5 + 12 * s, 21)
        x = min(max(x, rr), 31.5 - rr)
        bulge(cv, f, cv.ellipse_mask(x - 0.5, y, rr, rr * 0.95))
        x -= 0.5 + s * (rr * 0.75)
        if r.chance("creases", 0.7):
            cv.line([(x, y - 2), (x - s, y - 1), (x - s, y + 1), (x, y + 2)])
    p = Lips(f, wide=0.3, least=2.2, bend=2)
    if f.open > 0.15:
        cv.oval(p.x, p.at(0), 1.6, 1 + 1.6 * f.open, fill=1)
        if r.chance("puff", 0.6):
            y = p.at(0) + 4 + 2 * f.open
            cv.line([(p.x - 2, y + r.beat), (p.x - 3, y + 2 + r.beat)])
            cv.line([(p.x + 2, y + r.beat), (p.x + 3, y + 2 + r.beat)])
    elif r.chance("kiss"):
        cv.art(p.x, p.at(0), "# #\n ## \n# #".replace(" ## ", " # "), anchor="centre")
    else:
        p.line(cv, thick=r.pick("thick", (1, 2)))


NOTES = (
    "  ##\n  # \n  # \n### \n### ",
    " #####\n #   #\n #   #\n##  ##\n##  ##",
    "  #  \n  ## \n  # #\n  #  \n###  \n###  ",
)


@prop("whistled_tune", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.25), "at_x": (-1, 1)})
def _whistled_tune(cv, f, r):
    s = roomy(f)
    p = Lips(f, wide=0.3, dx=2 * s, bend=1.5)
    rr = 1.6 + 1.2 * f.open
    x, y = p.x, p.at(0)
    cv.oval(x, y, rr, rr, fill=int(f.open < 0.5))
    for t in (-1, 1):  # puckered
        cv.line([(x + t * (rr + 1.5), y - 1), (x + t * (rr + 2.5), y - 2 + f.curve)])
    edge = min(max(f.cx + s * (f.rx + 4), 4), 27)
    if r.chance("notes", 0.65):
        art = r.pick("note", NOTES)
        rise = r.beat * 6
        cv.art(edge, f.cy + 3 - rise, art, clear=1, anchor="centre")
        if r.chance("second"):
            cv.art(edge, f.cy + 13 - rise * 0.5, NOTES[0], clear=1, anchor="centre")
    else:
        n = r.pick("puffs", (2, 3))
        for i in range(n):
            u = x + s * (rr + 3 + 1.5 * r.beat)
            v = y + (i - (n - 1) / 2) * 3
            cv.box(u, v - 1, u + s * 5, v + 1, edge=None)
            long = 3 + (i * 2 + r.whole("long", 0, 2)) % 4
            cv.line([(u, v), (u + s * long, v + (i - (n - 1) / 2))])


@prop("drooling", replaces=MOUTH)
def _drooling(cv, f, r):
    p, s = Lips(f, wide=0.95, least=4.5, dy=-1.0), r.side()
    slack = 1.5 + 4 * f.open
    down = min(slack, p.room)
    if f.open > 0.15 or r.chance("slack", 0.4):
        m = p.gap(cv, 0.5, down)
        cv.fill(m)
        if r.chance("tongue") and down > 3:
            tongue = cv.ellipse_mask(p.x, p.at(0) + down, p.hw * 0.6, 2)
            cv.fill(tongue & m & ~rim(m), 0)
    else:
        down = 0
        p.line(cv)
    x, y = p.spot(0.6 * s, 1 + 0.75 * down)
    x, y = round(x), round(y)
    n = r.whole("long", 2, 4) + round(3 * (0.5 - 0.5 * math.cos(2 * math.pi * r.beat)))
    if r.chance("heavy", 0.6):
        drip = [" #.#"] * n + ["#...#", "#...#", " ###"]
        cv.art(x - 1, y, "\n".join(drip))
    else:
        cv.line([(x, y), (x, y + n)])
        cv.art(x, y + n + 2, " # \n#.#\n###", anchor="centre")


@prop("dimpled_grin", replaces=MOUTH)
def _dimpled_grin(cv, f, r):
    p = Lips(f, wide=1.15, least=5.5, bend=3.2)
    if f.open > 0.15:
        m = p.gap(cv, 0.5, min(1.5 + 5 * f.open, p.room))
        cv.fill(m)
        t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
        cv.fill(m & ~rim(m) & (cv._ys <= p.at(t) + 1.6), 0)
    else:
        p.line(cv, thick=r.pick("thick", (1, 2)))
    kind = r.pick("dimple", ("arc", "double", "dot", "one"))
    for s in (-1, 1):
        x, y = p.spot(s)
        x, y = round(x + 2 * s), round(y)
        if kind == "dot":
            cv.box(x, y - 1, x + s, y, fill=1)
        elif kind != "one" or s == r.side():
            cv.line([(x - s, y - 3), (x, y - 2), (x, y + 1), (x - s, y + 2)])
            if kind == "double":
                cv.line([(x + 2 * s, y - 2), (x + 2 * s, y + 1)])
    if r.chance("cleft", 0.5):
        y = f.cy + f.ry - 3
        cv.line([(p.x, y), (p.x, y + 1)])


@prop("dropped_jaw", replaces=("mouth", "ears"), wants={"head_h": (0.0, 0.4), "at_y": (-1, -0.8)})
def _dropped_jaw(cv, f, r):
    p = Lips(f, wide=1.1, least=5.5, bend=1.5)
    w = math.floor(p.hw) + 0.5
    drop = round((29 - f.cy - f.ry) * min(1.0, 0.15 + 1.2 * f.open))
    top, floor = round(p.at(0)), round(f.cy + f.ry) + drop
    x0, x1 = p.x - w, p.x + w
    if r.chance("hinged", 0.4):  # a wooden jaw that slides
        if f.open > 0.15:
            cv.box(x0, top + drop, x1, floor + 1)
            cv.box(x0, top, x1, top + drop, fill=1)
            if drop > 3:
                cv.box(x0 + 1, top + 1, x1 - 1, top + 2, fill=0, edge=None)
            cv.line([(p.x - 1.5, floor - 1), (p.x + 1.5, floor - 1)])
        else:
            p.line(cv)
        for s in (-1, 1):
            cv.line([p.spot(s), (p.x + s * w, floor)])
        return
    chin = cv.ellipse_mask(p.x, floor - 4, w + 2.5, 5.5)
    neck = (np.abs(cv._xs - p.x) <= w + 2) & (cv._ys > p.y) & (cv._ys < floor - 4)
    if drop:
        bulge(cv, f, (chin | neck) & (cv._ys > p.y))
    m = p.gap(cv, 1, max(1.0, floor - 3 - p.at(0)), 0.4)
    cv.fill(m)
    t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
    inner = m & ~rim(m)
    if r.chance("teeth", 0.7):
        cv.fill(inner & (cv._ys <= p.at(t) + 1), 0)
    tongue = cv.ellipse_mask(p.x, floor - 3, p.hw * 0.6, 3 + drop * 0.2)
    cv.fill(tongue & inner, 0)


@prop("underbite", replaces=MOUTH)
def _underbite(cv, f, r):
    p = Lips(f, wide=r.real("wide", 1.2, 1.5), least=6, bend=1.8)
    drop = round(3 * f.open)
    if drop:
        cv.fill(p.gap(cv, 0.5, 1 + drop, 0.4))
    else:
        p.line(cv)
    kind = r.pick("teeth", ("tusks", "row", "fang"))
    if kind == "row":
        x, y = p.spot(0, drop - 1)
        n = r.pick("count", (2, 3))
        art = "#" + "###" * n + "\n" + ("#.." * n + "#\n") * 2 + "#" * (3 * n + 1)
        cv.art(x, y, art, anchor="centre")
    else:
        tusk = r.pick("tusk", (" # \n#.#\n#.#\n#.#", "  # \n #.#\n#..#\n#..#"))
        for s in (-1, 1) if kind == "tusks" else (r.side(),):
            x, y = p.spot(0.6 * s, min(drop, 1) - 1.5)
            cv.art(x, y, tusk, flip=s < 0, anchor="centre")
    y = p.at(0) + drop + 4
    if y < f.cy + f.ry - 1:  # the lip that sticks out
        cv.line([(p.x - 4, y - 1), (p.x - 2, y), (p.x + 2, y), (p.x + 4, y - 1)])


@prop("zipped_shut", replaces=MOUTH)
def _zipped_shut(cv, f, r):
    p, s = Lips(f, wide=1.4, least=7.5), r.side()
    m = p.band(cv, 2, 2)
    cv.px[grow(m)] = 0
    done = 0.85 - 1.5 * f.open  # where the slider is: everything past it has come open
    mid = np.floor(p.at(np.clip((cv._xs - p.x) / p.hw, -1, 1)) + 0.5)
    col = np.floor(cv._xs - math.floor(p.x))
    even, dy = col % 2 == 0, cv._ys - mid
    shut = m & (s * (cv._xs - p.x) / p.hw <= done)
    kind = r.pick("teeth", ("ladder", "comb"))
    if kind == "ladder":
        cv.fill(shut & ((dy == 0) | (even & (np.abs(dy) == 1))))
    else:
        cv.fill(shut & ((dy == 0) | ((col % 4 == 0) & (dy == -1)) | ((col % 4 == 2) & (dy == 1))))
    if f.open > 0.15:
        u = s * (cv._xs - p.x) / p.hw
        wide = np.clip((u - done) / 0.5, 0, 1) * (1 + 2.5 * f.open)
        hole = (u > done) & (u <= 1) & (np.abs(dy) <= wide)
        cv.shape(hole, 1)
        fringe = grow(hole) & ~hole & (col % 2 == 0)
        cv.fill(fringe)
    x, y = p.spot(s * done)
    pull = r.pick("pull", ("###\n#.#\n###\n # \n#.#\n#.#\n###", "###\n###\n # \n # \n # \n###"))
    cv.art(round(x) - 1 + round(r.wave(0.6)), round(y) - 1, pull, clear=1)


@prop("chewing", replaces=("mouth", "ears"), wants={"head_w": (0.1, 0.8)})
def _chewing(cv, f, r):
    s, chew = r.side(), r.wave()
    rr = r.real("mouthful", 3.6, 5.2)
    x, y = f.at(15.5 + 11 * s, 21)
    x = min(max(x, rr), 31 - rr)
    bulge(cv, f, cv.ellipse_mask(x, y + 0.8 * chew, rr + 0.5, rr))
    cv.arc(
        x - s * 1.0, y + 0.8 * chew, rr * 0.8, rr * 0.7, 120 if s > 0 else -60, 240 if s > 0 else 60
    )
    p = Lips(f, wide=0.8, least=4, dx=-2 * s)
    y1 = p.at(0) + 0.8 * chew
    if f.open > 0.15:
        cv.fill(p.gap(cv, 0.5, 1 + 4 * f.open))
        n = r.whole("crumbs", 2, 4)
        for i in range(n):
            u = p.x - s * (2 + 2 * i)
            v = y1 + 5 + (i * 2 + 4 * r.beat) % 5
            cv.box(u, v, u + (i % 2), v, fill=1)
    else:
        cv.line([(p.x + t * p.hw, p.at(t) + 0.9 * chew * (1 - t * t)) for t in SPAN])
        x = p.x - s * (p.hw + 1)
        cv.line([(x, y1 - 1), (x - s, y1), (x, y1 + 1)])


@prop("bubblegum_bubble", replaces=("mouth", "extras"))
def _bubblegum_bubble(cv, f, r):
    p, s = Lips(f, wide=0.9, least=4), r.pick("lean", (-1, 0, 1))
    blow = 0.5 - 0.5 * math.cos(2 * math.pi * r.beat)
    p.line(cv)
    rr = r.pick("size", (4.5, 6, 7.5)) * (0.65 + 0.3 * blow + 0.25 * f.open)
    x, y = p.x + s * (rr * 0.4), p.at(0) + rr * 0.45
    y = min(y, 31.5 - rr)
    m = cv.ellipse_mask(x, y, rr, rr)
    cv.px[grow(m)] = 0
    style = r.pick("style", ("clear", "dark", "tone"))
    cv.shape(m, int(style == "dark"))
    if style == "tone":
        cv.shade(
            m & ~rim(m) & ~cv.ellipse_mask(x - rr * 0.3, y - rr * 0.3, rr * 0.7, rr * 0.7), 0.5
        )
    ink = 0 if style == "dark" else 1
    if rr > 3.4:
        a = rr - 2.2
        cv.arc(x, y, a, a, 180, 265, ink=ink)
        cv.set(round(x + a * 0.6), round(y + a * 0.6), ink)


BLOOMS = (
    "  ## ### \n ####.###\n##.##..##\n##..###.#\n#.##.##.#\n##.#####.\n ##...## \n  #####  ",
    "  ## ##  \n #..#..# \n#..###..#\n#.#.#.#.#\n#.##.##.#\n #.###.# \n  #...#  \n   ###   ",
    "  ####   \n #....## \n#.###..##\n#.#.#.#.#\n#..##.#.#\n ##..#.# \n  ####   ",
)


@prop("rose_in_teeth", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.7)})
def _rose_in_teeth(cv, f, r):
    s = r.side()
    p = Lips(f, wide=0.95, least=4.5)
    down = talk(cv, f, r, p, teeth=True)
    droop = 0.08 + 0.12 * f.open
    y = p.at(0) + (1 if down else 0)

    def stem(u):
        return p.x + s * u, y + u * droop + s * u * p.lean

    a, b = -(p.hw + r.real("tail", 2, 4)), p.hw + r.real("reach", 3, 5)
    line = [stem(a + (b - a) * i / 20) for i in range(21)]
    cv.line([(u, v - 1) for u, v in line], ink=0)
    cv.line([(u, v + 1) for u, v in line], ink=0)
    cv.line(line)
    leaf = r.pick("leaf", (" ##\n###\n## ", " ###\n#..#\n### "))
    u, v = stem(a + 2)
    cv.art(u, v + 2, leaf, flip=s < 0, anchor="centre")
    if r.chance("two leaves"):
        u, v = stem(-p.hw * 0.3)
        cv.set(round(u), round(v) - 1)
        cv.set(round(u) - s, round(v) - 2)
    u, v = stem(b)
    u = min(max(u, 4), 27)
    cv.art(u, v, r.pick("bloom", BLOOMS), flip=s < 0, clear=1, anchor="centre")


@prop("pencil_in_mouth", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.8)})
def _pencil_in_mouth(cv, f, r):
    s = r.side()
    p = Lips(f, wide=0.95, least=4.5)
    talk(cv, f, r, p)
    if r.chance("across", 0.45):  # bitten like a bit
        n, slope = r.real("long", 9, 12), 0.1 * r.pick("lean", (-1, 0, 1)) + p.lean
        a = (p.x - s * n, p.at(0) - s * n * slope)
        b = (p.x + s * n, p.at(0) + s * n * slope)
    else:  # out of one corner, wagging
        n = r.real("long", 10, 14)
        angle = math.radians(r.real("angle", -5, 30) + 25 * f.open - 12 * f.curve)
        a = p.spot(0.35 * s, 0.5)
        b = (a[0] + s * n * math.cos(angle), a[1] + n * math.sin(angle))
    n = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / n, (b[1] - a[1]) / n
    m = rod(cv, a, b, 3.2, fill=int(r.chance("dark", 0.3)))
    along = (cv._xs - a[0]) * ux + (cv._ys - a[1]) * uy
    if r.chance("point out", 0.6):
        tip = m & (along > n - 3)
        off = np.abs((cv._xs - a[0]) * uy - (cv._ys - a[1]) * ux)
        cv.fill(tip, 0)
        cv.fill(tip & (off <= 0.6))
        cv.fill(m & (np.abs(along - n + 3.5) < 0.6))
    else:  # the rubber end
        cv.fill(m & (along > n - 1.6))
        cv.fill(m & (np.abs(along - n + 3) < 0.7), 0)
        cv.fill(m & (np.abs(along - n + 4.2) < 0.6))


@prop(
    "drink_and_straw",
    replaces=("mouth", "extras"),
    wants={"head_w": (0.0, 0.5), "head_h": (0.0, 0.5), "at_x": (-1, 1), "at_y": (-1, -0.7)},
)
def _drink_and_straw(cv, f, r):
    s = roomy(f)
    p = Lips(f, wide=0.6, least=3, dx=s, bend=2)
    if f.open > 0.3:
        cv.oval(p.x, p.at(0), p.hw * 0.7, 1 + 1.8 * f.open, fill=1)
    else:
        p.line(cv)
    x, y = p.spot(0.4 * s)
    cx = min(max(f.cx + s * (f.rx + 1), 5), 26)
    kind = r.pick("cup", ("tumbler", "carton", "coconut", "tall"))
    top = {"tumbler": 22, "carton": 21, "coconut": 23, "tall": 18}[kind]
    if kind == "coconut":
        body = cv.ellipse_mask(cx, 27, 5.2, 5.2) & (cv._ys >= top)
    elif kind == "carton":
        body = (np.abs(cv._xs - cx) <= 4) & (cv._ys >= top)
    else:
        half = 4.4 if kind == "tumbler" else 3.4
        body = (np.abs(cv._xs - cx) <= half - (cv._ys - top) * 0.13) & (cv._ys >= top)
    bend = (cx + s * r.pick("bend", (-1, 0)), y - 1)
    path = [(x, y), bend, (cx, top)]
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        cv.line([(u + dx, v + dy) for u, v in path[1:]], ink=0)
    cv.line([(x, y), (bend[0], y - 1)])
    cv.line(path[1:], thick=r.pick("straw", (1, 2)))
    cv.px[grow(body)] = 0
    cv.line([(cx, top - 1), (cx, top - 1)])
    cv.shape(body)
    inner = body & ~rim(body)
    level = top + 2 + round(3 * r.beat)
    if kind == "carton":
        cv.box(cx - 2, top + 3, cx + 2, top + 7, fill=int(r.chance("label")))
        cv.line([(cx - 4, top + 1), (cx + 4, top + 1)])
    elif kind == "coconut":
        cv.shade(inner & (cv._ys > top + 1), 0.75)
    elif r.chance("fizz"):
        cv.fill(inner & (cv._ys >= level))
        for i in range(3):
            u, v = cx - 2 + 2 * i, 30 - (3 * i + 6 * r.beat) % 7
            if v > level:
                cv.set(round(u), round(v), 0)
    else:
        cv.shade(inner & (cv._ys >= level), 0.5)


@prop("thermometer", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.6)})
def _thermometer(cv, f, r):
    s = r.side()
    p = Lips(f, wide=0.9, least=4, dx=-2 * s)
    talk(cv, f, r, p, teeth=False)
    fat, x, y = r.chance("fat", 0.5), *p.spot(0.3 * s, 0.5 + f.open)
    angle = math.radians(r.pick("angle", (-25, 0, 20)) + 20 * f.open - 10 * f.curve)
    if fat or abs(angle) < 0.12:
        angle = 0.0
    a, n = (round(x), round(y)), r.whole("long", 11, 14)
    b = (a[0] + s * n * math.cos(angle), a[1] + n * math.sin(angle))
    if not fat:  # a slim glass one with a round bulb at the far end
        cv.px[grow(cv.ellipse_mask(*b, 2.3, 2.3))] = 0
        rod(cv, a, b, 3.2)
        cv.disc(*b, 2.3)
        cv.set(round(b[0]), round(b[1]) - 1, 0)
        return
    rod(cv, a, b, 5.0)
    heat = r.real("heat", 0.35, 0.8) + 0.08 * r.wave()
    cv.line([a, (a[0] + (b[0] - a[0]) * heat, a[1])])
    if r.chance("round end", 0.6):
        for dy in (-2, 2):
            cv.set(round(b[0]), round(b[1]) + dy, 0)


BUBBLES = (" # \n#.#\n # ", " ## \n#..#\n#..#\n ## ")


@prop("foamy_toothbrush", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.6)})
def _foamy_toothbrush(cv, f, r):
    s = r.side()
    p = Lips(f, wide=1.1, least=5.5, dy=-1, bend=2)
    down = min(2 + 3 * f.open, p.room)
    m = p.gap(cv, 1.5, down, 0.5)
    cv.fill(m)
    if f.open > 0.15 or r.chance("grin"):
        t = np.clip((cv._xs - p.x) / p.hw, -1, 1)
        cv.fill(m & ~rim(m) & (cv._ys <= p.at(t) + 0.6), 0)
    # a few bubbles of foam at the far corner, one of them floating off
    n, rise = r.whole("bubbles", 2, 3), round(2 * r.beat)
    spots = ((-0.95, 0.5, 1), (-0.35, down + 2.5, 0), (-1.45, 3 - rise, 0))
    for (t, dy, kind), flip in zip(spots[:n], (False, True, False)):
        x, y = p.spot(t * s, dy)
        cv.art(
            x, y, BUBBLES[kind if not flip else r.whole("small", 0, 1)], clear=1, anchor="centre"
        )
    u, v = round(p.x - 2 * s + r.wave(1.5)), round(p.at(0) + 1)
    end, fall = u + s * r.whole("long", 13, 16), r.pick("slant", (-2, 0, 2))
    thick = r.pick("handle", (1, 2, 2))
    for dy in (-1, thick):
        cv.line([(u, v + dy), (u + 7 * s, v + dy), (end, v + fall + dy)], ink=0)
    cv.line([(u, v), (u + 7 * s, v), (end, v + fall)])
    if thick == 2:
        cv.line([(u, v + 1), (u + 7 * s, v + 1), (end, v + 1 + fall)])
    bristle = r.pick("bristles", ("#######\n#.#.#.#\n#.#.#.#", "#.#.#\n#.#.#\n#####"))
    w = bristle.index("\n")
    cv.art(u if s > 0 else u - w + 1, v - 3, bristle, clear=1)
    cv.line([(u, v), (u + 7 * s, v)])


TOAST = (
    """\
  #######
 #.......#
#.........#
#.........#
 #.......#
 #.......#
 #.......#
 #.......#
 #########""",
    """\
 #### ####
#....#....#
#.........#
 #.......#
 #.......#
 #.......#
 #.......#
 #########""",
    """\
###########
#.........#
 #.......#
  #.....#
   #...#
    #.#
     #""",
)


@prop(
    "toast_in_mouth",
    replaces=("mouth", "extras"),
    wants={"head_h": (0.0, 0.8), "at_y": (-1, -0.6)},
)
def _toast_in_mouth(cv, f, r):
    p, s = Lips(f, wide=1.2, least=7, dy=-2), r.side()
    down = talk(cv, f, r, p, teeth=True)
    x, y = p.x + s * r.pick("off", (0, 1, 2)), round(p.at(0) + max(0.0, down - 1))
    cv.art(x - 5, y, r.pick("slice", TOAST), clear=1)
    if not down:
        p.line(cv)
    top = r.pick("spread", ("butter", "crumb", "plain", "tone"))
    if top == "butter":
        cv.art(x, y + 3, "####\n#..#\n####", anchor="centre")
    elif top == "tone":
        cv.shade(cv.ellipse_mask(x, y + 4, 2.6, 2.2), 0.5)
    elif top == "crumb":
        for u, v in ((-2, 3), (1, 2), (0, 5), (2, 4)):
            cv.set(round(x + u * s), y + v)
    for i in range(r.whole("crumbs falling", 0, 2)):
        cv.set(round(x + s * (7 + i)), round(y + 4 + (6 * r.beat + 3 * i) % 7))


COIL = " ##### \n#.....#\n#.###.#\n#.#.#.#\n#...#.#\n ###..#"


@prop(
    "party_blower", replaces=("mouth", "extras"), wants={"head_w": (0.0, 0.3), "at_x": (-1, -0.75)}
)
def _party_blower(cv, f, r):
    """A striped paper horn that rolls out as it is blown, and when the face talks."""
    p = Lips(f, wide=0.6, least=3, dx=2, bend=2)
    p.line(cv, -1, 0.2)
    x, y = (round(v) for v in p.spot(0.3))
    cv.disc(x - 1, y, 1 + 1.4 * f.open)  # lips round the mouthpiece
    blow = max(0.5 - 0.5 * math.cos(2 * math.pi * r.beat), min(1.0, 1.6 * f.open))
    room = 25 - x
    n = round(min(room, 3 + r.real("long", 0.6, 1.0) * room * blow))
    end = x + 2 + n
    # it flares from the mouthpiece to the roll
    horn = [(x + 2, y - 1), (end, y - 2), (end, y + 2), (x + 2, y + 1)]
    cv.poly([(x + 1, y - 3), (end + 1, y - 4), (end + 1, y + 4), (x + 1, y + 3)], edge=None)
    cv.poly(horn)
    stripe, kind = r.pick("stripe", (2, 3)), r.pick("paper", ("bars", "bars", "dots"))
    inside = (cv._xs > x + 2) & (cv._xs < end) & (np.abs(cv._ys - y) <= 1)
    if kind == "dots":
        cv.shade(inside & (np.abs(cv._ys - y) < 1 + (cv._xs > x + n / 2)), 0.5)
    else:
        cv.px[inside & ((cv._xs - end) % stripe == 0)] = 1
    cv.box(x, y - 1, x + 2, y + 1, fill=1)
    # what is not blown out yet stays rolled up at the end
    cv.art(end - 1, y - 4 + (blow > 0.8), COIL, clear=1)


@prop("mouth_on_the_cheek", replaces=MOUTH, wants={"head_w": (0.1, 0.9)})
def _mouth_on_the_cheek(cv, f, r):
    """In profile: two lips swell out of the head's outline at one side."""
    s = r.side()
    y = f.at(15.5, 22)[1]
    row = np.nonzero(f.head[min(31, y)])[0]
    x = int(row.max() if s > 0 else row.min())
    part = round(4.5 * f.open) if f.open > 0.15 else 0
    up, low = part // 2, part - part // 2
    big, small = r.pick("lips", ((2.2, 2.2), (2.6, 1.8), (1.8, 2.6)))
    top = cv.ellipse_mask(x + s * 0.5, y - 2 - up, big, 2.2)
    bottom = cv.ellipse_mask(x + s * 0.5 - s * r.whole("chin in", 0, 1), y + 2 + low, small, 2.2)
    lips = top | bottom
    near = grow(lips, 1)
    cv.px[near & ~f.head | lips] = 0
    cv.px[rim(f.head | lips) & near] = 1
    # the mouth itself runs back into the face from between them
    n, smile = r.whole("deep", 5, 9) * min(1.0, f.sx + 0.2), -2.4 * f.curve
    back = [(x - s * n * i / 8, y - up + smile * (i / 8) ** 1.5) for i in range(9)]
    if not part:
        cv.line([(x + s, y), *back])
        return
    under = [(u, v + part * (1 - i / 8)) for i, (u, v) in enumerate(back)]
    cv.poly(back + under[::-1], fill=1)
    if r.chance("teeth") and part > 2:
        cv.box(x - s * n * 0.6, y - up + 1, x - s, y - up + 1, edge=None)


@prop("noodle_slurp", replaces=("mouth", "extras"), wants={"at_y": (-1, -0.4), "head_h": (0, 0.6)})
def _noodle_slurp(cv, f, r):
    p = Lips(f, wide=0.7, least=4, dy=-1, bend=1.8)
    n, gap = r.pick("strands", (2, 3, 4)), 2
    if f.open > 0.15:
        cv.fill(p.gap(cv, 1, 1 + 3 * f.open, 0.5))
    else:
        p.line(cv, thick=2)
    x0, y0 = p.x - gap * (n - 1) / 2, p.at(0) + 1 + 2 * f.open
    end = 31 if r.chance("bowl", 0.6) else r.whole("end", 26, 30)
    cv.box(x0 - 2, y0, x0 + gap * (n - 1) + 2, end, edge=None)
    size, turns = r.pick("wiggle", (0.6, 1.1)), r.pick("wave", (6, 8))
    for i in range(n):
        stop = end - (0 if end == 31 else (i * 5) % 4)
        cv.line([
            (x0 + gap * i + size * math.sin(2 * math.pi * (y / turns + r.beat)), y)
            for y in np.arange(math.floor(y0), stop + 1)
        ])  # fmt: skip
    if end == 31:
        w = r.whole("bowl width", 6, 9)
        bowl = cv.ellipse_mask(p.x, 27, w, 6) & (cv._ys >= 27)
        cv.px[grow(bowl)] = 0
        cv.shape(bowl, int(r.chance("dark bowl")))
        for i in range(n):
            cv.set(round(x0 + gap * i + size * math.sin(2 * math.pi * (26 / turns + r.beat))), 26)


@prop("taped_mouth", replaces=MOUTH)
def _taped_mouth(cv, f, r):
    p = Lips(f, wide=1.25, least=6.5, bend=2)
    talking = f.open > 0.15
    if r.chance("cross", 0.4):
        # the mouth works away behind the tape
        q = Lips(f, wide=0.8, least=4, bend=2)
        if talking:
            cv.fill(q.gap(cv, 1 + f.open, min(1 + 4 * f.open, q.room)))
        else:
            q.line(cv)
        w, h = p.hw * 0.75, 3.4 + 1.5 * f.open
        c = p.at(0) + 1.5 * f.open
        for a in (-1, 1):
            rod(cv, (p.x - w, c - a * h + a * f.curve), (p.x + w, c + a * h - a * f.curve), 2.6)
        return
    puff = 4.5 * f.open if talking else 0.0  # it strains when it tries to talk
    m = p.band(cv, 2, 2) | p.gap(cv, 2 + 0.6 * puff, 2 + puff, 0.8) & (cv._ys < f.cy + f.ry - 1)
    cv.px[grow(m)] = 0
    cv.shape(m)
    for s in (-1, 1):  # torn ends
        x, y = p.spot(s)
        x = math.floor(p.x + s * p.hw + (0.5 if s < 0 else 0))
        for dy in (-1, 1):
            cv.set(x, round(y) + dy, 0)
            cv.set(x - s, round(y) + dy)
    kind = r.pick("on it", ("tone", "lips", "creases"))
    inside = m & ~rim(m)
    if talking:  # the mouth shows through, as a shadow
        q = Lips(f, wide=0.7, least=3.5, bend=2)
        cv.shade(q.gap(cv, 0.5 * puff, puff - 0.5) & inside, 0.5)
    elif kind == "tone":
        cv.shade(inside, 0.25)
    elif kind == "lips":  # a mouth inked on the tape
        p.line(cv, -0.55, 0.55)
    else:
        for t in (-0.4, 0.3):
            x, y = p.spot(t)
            cv.line([(x, y - 1), (x + 1, y + 1)])
