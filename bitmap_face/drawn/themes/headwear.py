"""
Things worn on the head: hats, helmets, wraps, and what merely balances there.

A hat is drawn upright on its own `Layer`, whose middle (0, 0) is where the brim
crosses the forehead, then turned with the head by whole-pixel shears, so its
lines stay clean at any tilt.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from bitmap_face.drawn.kit import Pen, prop
from bitmap_face.wide import space
from bitmap_face.wide.space import _boundary

OX, OY, BIG = 27.5, 34, 56
#: What a layer holds besides ink and paper; tone becomes dots only once in place.
CLEAR, HALF, LIGHT = 2, 3, 4
WORN = {"head_h": (0.0, 0.2), "at_y": (0.8, 1.0), "head_w": (0.0, 1.0)}
WIDE = WORN | {"head_w": (0.0, 0.3), "at_x": (-0.4, 0.4)}
PERCHED = WORN | {"head_h": (0.0, 0.1), "at_y": 1.0}
ON = ("hat", "brows")  # `Layer.put` draws the brows itself, under the brim
LEANS = (0.0, 0.0, 0.0, 0.12, -0.12, 0.25, -0.25)


class Layer(Pen):
    """A see-through sheet with (0, 0) at the middle of a hat's lower edge; up is negative.

    Whole hats are symmetric about x = 0, so pixels sit at x = ..., -0.5, 0.5, ...
    """

    def __init__(self, f, sit: float = 4.5, lean: float = 0.0, slip: float = 0.0) -> None:
        super().__init__(BIG)
        self.px[:] = CLEAR
        self.stamps = []
        self._xs, self._ys = self._xs - OX, self._ys - OY
        self.f, self.angle = f, min(max(f.tilt * 0.32 + lean, -0.22), 0.22)
        x, y = f.at(15.5 + slip, sit)
        self.x = x - round(f.turn_x * 1.6)
        self.y = y - round(f.turn_y * 1.2)
        row = f.head[min(max(self.y, 0), 31)]
        #: half the head's width where the hat sits
        self.w = max(row.sum() / 2, 7.0)

    def line(self, points, ink: int = 1, thick: int = 1) -> None:
        super().line([(x + OX, y + OY) for x, y in points], ink, thick)

    def art(self, x, y, text, flip=False, clear=0, anchor="centre") -> None:
        """Kept upright and whole when the hat turns: only its place is turned."""
        self.stamps.append((x, y, text, flip, clear, anchor))

    def lathe(self, *profile: tuple[float, float], x: float = 0.0, skew: float = 0.0):
        """The region with half-width w at height y, for (y, w) from the top down."""
        ys, ws = zip(*profile)
        half = np.interp(self._ys, ys, ws)
        rows = (self._ys >= ys[0]) & (self._ys <= ys[-1])
        return rows & (np.abs(self._xs - x - skew * self._ys) <= half)

    def dome(self, w: float, tall: float, y: float = 0, power: float = 2.2, x: float = 0.0):
        u, v = np.abs(self._xs - x) / (w + 0.2), np.abs(self._ys - y) / (tall + 0.3)
        return (u**power + v**power <= 1) & (self._ys <= y)

    def put(self, cv: Pen, crop: bool = True) -> None:
        """Onto the picture. `crop` takes away the part of the head above the brim."""
        s = math.sin(self.angle)
        x, y = cv._xs - self.x + 0.5, cv._ys - self.y
        y = y - np.floor(s * x + 0.5)
        x = x + np.floor(s * y + 0.5)
        i = np.clip((y + OY).astype(int), 0, BIG - 1)
        j = np.clip((x + OX).astype(int), 0, BIG - 1)
        mine = self.px[i, j]
        if crop:
            cv.px[self.f.head & (y < 0)] = 0
            self._brows(cv, y)
        shadow = np.zeros_like(mine, bool)
        shadow[1:] = mine[:-1] != CLEAR
        cv.px[shadow & self.f.head & ~_boundary(self.f.head)] = 0
        cv.px[mine < CLEAR] = mine[mine < CLEAR]
        cv.shade(mine == HALF, 0.5)
        cv.shade(mine == LIGHT, 0.25)

        for u, v, *art in self.stamps:
            across, up = u + 0.5 - v * s, v + u * s
            cv.art(self.x - 0.5 + across - 0.5, self.y + up, *art)

    def _brows(self, cv: Pen, y: np.ndarray) -> None:
        """The face's brows, each moved down whole to clear the brim, or left out."""
        both = Pen(cv.size)
        space._brows(both, SimpleNamespace(**vars(self.f)), self.f._layout)
        for side in (cv._xs < self.x, cv._xs >= self.x):
            brow = (both.px == 1) & side
            down = 2 - int(y[brow].min()) if brow.any() else 9
            if down <= 3:
                cv.px[np.roll(brow, max(down, 0), 0)] = 1


def hat(f, r, sit: float = 4.5, low: float = 0.12, lean: bool = True) -> Layer:
    """A layer for a hat, now and then too big and down over the eyes."""
    if r.chance("too_big", low):
        sit = r.pick("how_big", (8.5, 11.5))
    return Layer(f, sit, r.pick("lean", LEANS) if lean else 0.0, r.pick("slip", (-1, 0, 0, 1)))


def perch(f, r, lean: bool = True) -> Layer:
    """A layer whose (0, 0) is the crown of the head, for things balanced on it."""
    h = Layer(f, 0.5, r.pick("lean", (0, 0, 0.15, -0.15)) if lean else 0.0)
    column = f.head[:, min(max(h.x, 0), 31)]
    h.y = int(column.argmax()) if column.any() else h.y
    return h


def cloth(h: Layer, mask: np.ndarray, kind: str) -> None:
    """Fill a region with a material, keeping its outline."""
    h.shape(mask, 1 if kind == "solid" else 0)
    inner = mask & ~_boundary(mask)
    x, y = (h._xs + OX).astype(int), h._ys.astype(int) + OY
    if kind == "tone":
        h.px[inner] = HALF
    elif kind == "light":
        h.px[inner] = LIGHT
    elif kind == "stripes":
        h.px[inner & (x % 3 == 0)] = 1
    elif kind == "hoops":
        h.px[inner & (y % 3 == 0)] = 1
    elif kind == "dots":
        h.px[inner & (y % 3 == 0) & ((x + (y // 3) % 2 * 2) % 4 == 0)] = 1
    elif kind == "check":
        h.px[inner & ((x // 2 + y // 2) % 2 == 0)] = 1


DAISY = " ## \n#..#\n#..#\n ## "
BLOSSOM = " ### \n#####\n##.##\n#####\n ### "
BUD = " # \n###\n # "


def hair(cv: Pen, f, r) -> None:
    """Now and then some hair showing under the hat."""
    kind = r.pick("hair", ("none", "none", "none", "sides", "long", "wisps"))
    if kind == "none":
        return
    u = np.abs(cv._xs - f.cx) / f.rx
    if kind == "wisps":
        for s in (-1, 1):
            x, y = f.at(15.5 + s * 13, 11)
            for k in range(3):
                cv.line([(x - s, y + 2 * k), (x + s * 2, y + 2 * k + 1)])
        return
    end = f.cy + (0.0 if kind == "sides" else 0.5) * f.ry
    locks = f.head & (u > 0.82) & (cv._ys < end)
    cv.px[locks] = 1


@prop("chef_hat", replaces=ON, wants=WORN)
def _chef(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0)
    w = h.w - r.whole("snug", 0, 1)
    kind = r.pick("kind", ("cloud", "cloud", "toque", "flop"))
    band = r.whole("band", 2, 4)
    if kind == "toque":
        body = h.lathe((-10, w), (-9, w + 1.5), (-band, w - 1))
        h.shape(body)
        for x in range(-int(w) + 2, int(w), 3):
            h.line([(x * 1.15 + 0.5, -8), (x + 0.5, -band - 1)])
    else:
        side = r.side("flop") * (3 if kind == "flop" else 0)
        puff = np.zeros_like(h.px, bool)
        for x, y, n in ((-0.62, -6, 3.2), (0, -7, 3.6), (0.62, -6, 3.2)):
            puff |= h.ellipse_mask(x * w + side, y + abs(side) * 0.3 * (x * side > 0), n + 1, n)
        puff |= h.lathe((-6, w), (-band, w - 1))
        h.shape(puff)
        for x in (-0.35, 0.3):
            h.line([(x * w + side * 0.6, -6), (x * w * 0.9, -band - 2)])
    h.shape(h.lathe((-band, w), (0, w)))
    h.put(cv)


@prop("sun_hat", replaces=ON, wants=WIDE)
def _sun(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0)
    w, tall = h.w - 1.5, r.whole("tall", 6, 8)
    brim = h.ellipse_mask(0, -0.5, w + r.whole("wide", 5, 7), r.real("dip", 2.6, 3.4))
    straw = r.pick("straw", ("plain", "light", "tone", "hoops"))
    cloth(h, h.dome(w, tall, -2, 2.6), straw)
    cloth(h, brim, "plain" if straw == "hoops" else straw)
    ribbon = h.lathe((-4, w), (-3, w))
    h.px[ribbon] = 1
    s = r.side("trim")
    trim = r.pick("trim", ("none", "flower", "bow", "tail"))
    if trim == "flower":
        h.art(s * w * 0.6, -4, DAISY, clear=1)
    elif trim == "bow":
        h.art(s * w * 0.6, -4, "#   #\n## ##\n#####\n## ##\n#   #", clear=1)
    elif trim == "tail":
        sway = round(r.wave(1.2))
        h.line([(s * w, -2), (s * (w + 3), 3), (s * (w + 3) + sway, 6)], thick=2)
    h.put(cv)


@prop("bowler", replaces=ON, wants=WORN)
def _bowler(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r)
    w = h.w - 1
    dark = r.chance("dark", 0.75)
    crown = h.dome(w, r.whole("tall", 7, 9), 0, 2.5)
    cloth(h, crown, "solid" if dark else r.pick("cloth", ("plain", "tone")))
    h.px[h.lathe((-3, w), (-3, w))] = 0
    if dark:
        h.line([(-w * 0.55, -5), (-w * 0.3, -6)], ink=0)
    else:
        h.px[h.lathe((-2, w), (0, w))] = 1
    n = int(w) + r.whole("brim", 2, 3) + 0.5
    h.px[h.lathe((0, n - 1), (1, n - 2))] = 1
    for s in (-1, 1):
        h.line([(s * n, -1), (s * n, 0)])
    h.put(cv)


@prop("fez", replaces=("hat",), wants=WORN)
def _fez(cv, f, r):
    h = hat(f, r, 3.0, low=0.0)
    w = max(h.w * r.real("snug", 0.6, 0.75), 5.0)
    tall, s = r.whole("tall", 6, 8), r.side("tassel")
    top = w * r.real("taper", 0.7, 0.85)
    kind = r.pick("cloth", ("solid", "solid", "solid", "tone", "plain"))
    cloth(h, h.lathe((-tall, top), (0, w)), kind)
    if kind != "solid":
        h.px[h.lathe((-2, w), (-1, w))] = 1
    # the cord leaves the button on top and hangs clear of the side, black on paper
    x, drop = s * (w + 2.5), r.whole("drop", 2, 4)
    sway = round(r.wave(1.0))
    h.line([(0, -tall - 1), (s * top, -tall - 1), (x, -tall + 1), (x + sway, -tall + drop)])
    h.art(x + sway, -tall + drop + 2, "###\n###\n###\n# #", clear=1)
    h.put(cv, crop=False)


@prop("beret", replaces=ON, wants=WORN)
def _beret(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 4.0, low=0.0)
    s, w = r.side(), h.w
    flop = r.real("flop", 1.5, 3.5)
    body = h.ellipse_mask(s * flop, -4, w + 1.5, r.real("puff", 3.6, 4.8))
    body |= h.lathe((-4, w), (-1, w - 1))
    kind = r.pick("cloth", ("solid", "solid", "tone", "plain", "check"))
    cloth(h, body & (h._ys < 0), kind)
    h.shape(h.lathe((-1, w - 1), (0, w - 1)), fill=1 if kind != "solid" else 0)
    h.line([(s * (flop - 1), -9), (s * (flop - 2), -11)])
    if kind == "solid":
        h.line([(-s * (w * 0.4), -6), (s * w * 0.1, -7)], ink=0)
    h.put(cv)


@prop("hard_hat", replaces=ON, wants=WORN)
def _hard(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r)
    w, tall, s = h.w, r.whole("tall", 8, 10), r.side("peak")
    dark = r.chance("dark", 0.3)
    h.shape(h.dome(w, tall, 0, 2.3), 1 if dark else 0)
    ink = 0 if dark else 1
    ridge = r.pick("ridge", ("one", "three", "lamp"))
    if ridge == "lamp":
        h.art(0, -5, " #### \n#....#\n#.#..#\n#....#\n#....#\n #### ", clear=1)
        for a in (-1, 1) if r.beat < 0.5 or r.chance("steady") else ():
            h.line([(a * 5, -7), (a * 7, -9)], ink)
            h.line([(a * 5, -4), (a * 7, -4)], ink)
    else:
        h.box(-1.5, -tall - 1, 1.5, -2, 1 - ink, ink)
        if ridge == "three":
            for a in (-1, 1):
                h.line([(a * w * 0.5, -tall + 2), (a * w * 0.6, -3)], ink)
    h.box(-w - 1, -1, w + 1, 1, 0)
    if r.chance("has_peak"):
        h.box(0, -1, s * (w + 4), 1, 1)
    h.put(cv)


@prop("wizard_hat", replaces=ON, wants=WIDE)
def _wizard(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.5)
    w, s = h.w - 2, r.side()
    dark, tall = r.chance("dark", 0.55), r.whole("tall", 10, 12)
    bend = s * r.pick("bend", (0, 3, 6, 9))
    t = np.clip(-h._ys / tall, 0, 1)
    middle = bend * t**2 + r.wave(0.7) * t**3 * (abs(bend) > 5)
    cone = (np.abs(h._xs - middle) <= w * (1 - t) + 0.6) & (h._ys >= -tall) & (h._ys < 0)
    h.shape(cone, int(dark))
    if abs(bend) > 5:
        h.art(bend + s, -tall + 1, " ## \n####\n####\n ## ")
    if r.chance("star", 0.6):
        h.art(bend * 0.15, -4, BUD.replace("#", "." if dark else "#"))
    brim = h.ellipse_mask(0, 0, w + r.whole("wide", 4, 6), 1.9)
    h.shape(brim, int(dark))
    if dark:
        h.px[h.lathe((-2, w + 1), (-2, w + 1))] = 0
    h.put(cv)


SKULL = " ... \n.#.#.\n.....\n .#. "
BADGES = {
    "skull": SKULL,
    "cross": ".   .\n . . \n  .  \n . . \n.   .",
    "eye": "  .  \n .#. \n..#..\n .#. \n  .  ",
    "heart": ".. ..\n.....\n ... \n  .  ",
}


@prop("pirate_hat", replaces=ON, wants=WORN)
def _pirate(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0)
    w = h.w + r.whole("wide", 2, 3)
    if r.chance("three_corners", 0.35):
        top = [(-w, -4), (-w * 0.5, -6), (0, -10), (w * 0.5, -6), (w, -4)]
        h.poly([*top, (w * 0.7, 0), (-w * 0.7, 0)], 1)
    else:
        up = r.whole("up", 8, 10)
        body = h.dome(w * 0.72, up, 0, 2.0)
        for s in (-1, 1):
            body |= h.ellipse_mask(s * w * 0.72, -2, w * 0.3 + 1, 2.4)
        h.shape(body, 1)
    h.px[h.lathe((-1, w * 0.75), (-1, w * 0.75))] = 0
    h.art(0, -5, BADGES[r.pick("badge", tuple(BADGES))])
    if r.chance("feather", 0.3):
        s = r.side("feather_side")
        h.line([(s * w * 0.6, -4), (s * w * 0.9, -9), (s * w * 1.1, -10)], thick=2)
    h.put(cv)


@prop("cowboy_hat", replaces=ON, wants=WIDE)
def _cowboy(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0)
    w = h.w - 1
    kind = r.pick("cloth", ("solid", "plain", "tone", "light"))
    n, up = w + r.whole("wide", 4, 6), r.whole("curl", 3, 5)
    tall = r.whole("tall", 8, 10)
    crown = h.lathe((-tall, w - 2.5), (-1, w))
    crown &= h._ys >= -tall + 2.2 * (1 - np.abs(h._xs) / 2.5)
    cloth(h, crown, kind)
    band = h.lathe((-3, w), (-2, w))
    h.px[band] = 0 if kind == "solid" else 1
    rim = 2.0 * (np.abs(h._xs) / w) ** 2 * up / 5
    wide = np.abs(h._xs) <= n
    cloth(
        h,
        wide & (h._ys >= -1 - rim) & (h._ys <= 1.5 - rim),
        "solid" if kind in ("solid", "tone") else "plain",
    )
    if r.chance("star", 0.3):
        h.art(0, -6, BUD.replace("#", "." if kind == "solid" else "#"), clear=int(kind != "solid"))
    h.put(cv)


@prop("sailor_cap", replaces=ON, wants=WIDE)
def _sailor(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 4.5, low=0.08)
    w = h.w
    if r.chance("ribboned", 0.5):
        h.oval(0, -6, w + 2, 2.8)
        h.shape(h.lathe((-4, w), (0, w - 1)), 1)
        h.oval(0, -8.5, 2.6, 1.6, 1)
        s = r.side("ribbon")
        sway = r.wave(1.0)
        h.line([(s * w, -2), (s * (w + 4), -1), (s * (w + 5), 2 + sway)], thick=2)
        h.line([(s * w, -1), (s * (w + 2), 2), (s * (w + 2) + sway, 5)], thick=2)
    else:
        h.shape(h.dome(w - 1.5, r.whole("tall", 7, 9), 0, 2.6))
        h.shape(h.lathe((-4, w + 1), (0, w)))
        for x in range(-int(w), int(w) + 1, r.whole("stitch", 3, 4)):
            h.line([(x + 0.5, -2), (x + 0.5, -2)])
    h.put(cv)


@prop("graduation_cap", replaces=ON, wants=WIDE)
def _graduation(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 4.5, low=0.0, lean=False)
    w, s, dark = h.w, r.side("tassel"), r.chance("dark", 0.8)
    h.shape(h.lathe((-4, w - 1), (0, w - 1)), 1 if dark else 0)
    if not dark:
        h.px[h.lathe((-1, w - 1), (0, w - 1))] = 1
    n, d = w + r.whole("wide", 2, 4), r.whole("deep", 2, 3)
    board = np.abs(h._xs) / (n + 0.5) + np.abs(h._ys + 7) / (d + 0.5) <= 1
    h.px[np.roll(board, 1, 0)] = 0
    if dark:
        h.px[board] = 1
    else:
        cloth(h, board, "tone")
    x, sway = s * (n - 2), r.wave(1.4)
    h.line([(-0.5, -8), (0.5, -8)], 0)
    h.line([(x, -6), (x + sway, 0)])
    h.art(x + sway, 3, "###\n###\n# #", clear=1)
    h.put(cv)


@prop("flower_crown", replaces=("hat",), wants=WORN)
def _flowers(cv, f, r):
    h = Layer(f, r.pick("sit", (3.0, 4.0, 5.0)), r.pick("lean", LEANS))
    w, dip = h.w, r.pick("dip", (-2.0, 2.0))
    n = r.pick("count", (3, 5, 5))
    xs = [w * (2 * i / (n - 1) - 1) for i in range(n)]
    arc = [(x, dip * (1 - (x / w) ** 2)) for x in np.linspace(-w, w, 15)]
    h.line(arc, thick=2)
    mix = r.pick("mix", ((BLOSSOM, BUD), (DAISY, BUD), (BLOSSOM, DAISY), (DAISY, DAISY)))
    for i, x in enumerate(xs):
        big = (i % 2 == (n // 2) % 2) if n > 3 else True
        h.art(x, dip * (1 - (x / w) ** 2), mix[0 if big else 1], clear=1)
    h.put(cv, crop=False)


@prop("bandana", replaces=ON, wants=WORN)
def _bandana(cv, f, r):
    h = hat(f, r, 5.0, low=0.05)
    w, s = h.w, r.side()
    kind = r.pick("cloth", ("dots", "solid", "stripes", "check", "plain"))
    if r.chance("band_only", 0.35):
        h.shape(h.lathe((-3, w - 0.5), (0, w)), 0 if kind == "plain" else 1)
        crop = False
    else:
        cloth(h, h.dome(w, r.whole("tall", 6, 7), -1, 2.4), kind)
        h.shape(h.lathe((-2, w), (0, w)), 1 if kind != "solid" else 0)
        crop = True
    flap = r.wave(1.3)
    for dy in (2, 6):
        end = (s * (w + 5), dy + flap)
        h.poly([(s * w, -1), end, (s * (w + 3), dy + 2 + flap)], 1)
    h.art(s * w, -1, "###\n###\n###", clear=1)
    h.put(cv, crop=crop)


@prop("shower_cap", replaces=ON, wants=WORN)
def _shower(cv, f, r):
    h = hat(f, r, 5.0)
    w = h.w
    puff = h.ellipse_mask(0, -4, w + 1.5, r.real("puff", 5, 6.4)) & (h._ys <= 0)
    cloth(h, puff, r.pick("cloth", ("dots", "dots", "plain", "light")))
    frill = h.lathe((-1, w + 1), (1, w + 1)) & ((h._ys < 1) | ((h._xs + OX) % 4 >= 2))
    h.shape(frill, 0)
    h.put(cv)
    s = r.side("bubbles")
    for k in range(r.whole("bubbles_n", 0, 3)):
        t = (r.beat + k / 3) % 1.0
        x = min(max(f.cx + s * (f.rx - 1 + 2 * (k % 2)), 2), 29)
        n = 1.6 + (k % 2) * 0.8
        cv.oval(x, f.cy + 9 - 12 * t, n, n)


@prop("propeller_cap", replaces=ON, wants=WORN)
def _propeller(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0, low=0.08)
    w, tall, s = h.w - 0.5, 6, r.side("peak")
    dome = h.dome(w, tall, 0, 2.3)
    h.shape(dome)
    kind = r.pick("panels", ("wedges", "lines", "dark"))
    if kind == "dark":
        h.px[dome] = 1
    elif kind == "wedges":
        h.px[dome & (np.abs(h._xs) > w * 0.35 * (1 + 0.1 * h._ys))] = 1
    else:
        for x in (-w * 0.4, w * 0.4):
            h.line([(x * 0.5, -tall), (x, -3), (x * 1.1, 0)])
    h.box(0, 0, s * (w + 4), 1, 1)
    h.line([(0, -tall - 3), (0, -tall)])
    reach = max(abs(math.cos(2 * math.pi * (r.beat + r.real("phase", 0, 1)))) * 7, 1.5)
    for k in (-1, 1):
        h.oval(k * (reach / 2 + 0.5), -tall - 3, reach / 2 + 0.6, 1.5, int(k > 0))
    h.put(cv)


@prop("nightcap", replaces=ON, wants=WIDE | {"at_x": (-0.6, 0.6)})
def _nightcap(cv, f, r):
    h = hat(f, r, 5.0, low=0.2)
    s = 1 if f.at_x < 0 else -1 if f.at_x > 0 else r.side()
    w, sway = h.w, r.wave(1.2)
    long = r.whole("long", 0, 5)
    tip = (s * (w + 4) + sway, -1 + long)
    kind = r.pick("cloth", ("hoops", "stripes", "plain", "solid", "tone", "dots"))
    body = np.zeros_like(h.px, bool)
    for t in np.linspace(0, 1, 24):
        a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
        x = b * s * w * 0.75 + c * tip[0]
        y = a * -1 + b * -13 + c * tip[1]
        n = w * (1 - t) ** 1.2 + 1.2
        body |= h.ellipse_mask(x, y, n, min(n, 3.5))
    cloth(h, body & (h._ys < 0) | body & (s * h._xs > w), kind)
    h.shape(h.lathe((-3, w + 0.5), (0, w + 0.5)), 1 if kind == "plain" else 0)
    h.art(*tip, " ### \n#...#\n#...#\n#...#\n ### " if kind != "plain" else
          " ## \n####\n####\n ## ")  # fmt: skip
    h.put(cv)


@prop("bucket_hat", replaces=ON, wants=WIDE)
def _bucket(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.5, low=0.25)
    w, tall = h.w - 1, r.whole("tall", 8, 9)
    kind = r.pick("cloth", ("plain", "tone", "solid", "check", "dots", "light"))
    cloth(h, h.lathe((-tall, w - 3), (-tall + 1, w - 2), (-2, w)), kind)
    brim = h.lathe((-3, w), (1, w + r.whole("wide", 2, 4)))
    cloth(h, brim, "plain" if kind in ("check", "dots") else kind)
    if kind == "solid":
        h.px[h.lathe((-3, w), (-3, w))] = 0
    elif kind == "plain":
        h.px[h.lathe((-5, w - 1), (-4, w))] = 1
    h.put(cv)


@prop("towel_turban", replaces=ON, wants=WORN)
def _towel(cv, f, r):
    h = hat(f, r, 5.0, low=0.05)
    w, s = h.w, r.side()
    kind = r.pick("cloth", ("plain", "plain", "plain", "light"))
    knot = r.pick("knot", ("twist", "twist", "tuck", "tall"))
    tall = 9 if knot == "tall" else 7
    if knot == "twist":  # the twisted end, flopped to one side on top
        cloth(h, h.ellipse_mask(s * 3, -tall - 1, 4.2, 3.0), kind)
    cloth(h, h.dome(w + 0.5, tall, 0, 2.4), kind)
    # one wrap line, and a second only where there is room for it
    h.line([(s * (w - 1), -1), (s * w * 0.2, -3), (-s * w * 0.55, -tall + 1.5)])
    if knot == "tall":
        h.line([(-s * (w - 1), -2), (-s * w * 0.2, -5), (s * w * 0.3, -tall + 1)])
    if knot == "tuck":
        h.art(-s * (w - 2), -2, "####\n#..#\n#.# \n##  ", flip=s < 0, clear=1)
    h.put(cv)
    if r.chance("drips", 0.5):
        x, y = f.at(15.5 + s * 12, 9)
        fall = (r.beat * 1.0) % 1.0
        cv.art(x - 1, y + 1 + round(9 * fall), " # \n###\n###\n # "[: 11 if fall > 0.2 else 7])


@prop("jester_hat", replaces=ON, wants=WIDE)
def _jester(cv, f, r):
    h = hat(f, r, 5.0, low=0.05)
    w = h.w
    flip = r.side("dark_side")
    for s in (-1, 1):
        sway = r.wave(1.0, 0.25 * (s > 0))
        tip = (s * (w + 4), -3 + sway)
        horn = [
            (0, -1),
            (0, -9),
            (s * w * 0.6, -9),
            (s * w, -8),
            tip,
            (s * w * 0.8, -4),
            (s * w, -1),
        ]
        h.poly(horn, int(s == flip))
        h.art(tip[0], tip[1] + 1, " ## \n#..#\n#..#\n ## ", clear=0)
    if r.chance("third", 0.5):
        h.poly([(-3.5, -4), (0, -11), (3.5, -4)], 0)
        h.art(0, -11, "##\n##")
    h.shape(h.lathe((-2, w), (0, w)), 0)
    if r.chance("zigzag"):
        for x in np.arange(-w + 1, w, 3):
            h.line([(x, -1), (x, -1)])
    h.put(cv)


@prop("ushanka", replaces=ON, wants=WORN | {"head_w": (0.0, 0.6)})
def _ushanka(cv, f, r):
    h = hat(f, r, 5.0, low=0.1)
    w = h.w
    kind = r.pick("cloth", ("solid", "plain", "tone"))
    cloth(h, h.dome(w, 8, -2, 3), kind)
    down = r.chance("flaps_down", 0.7)
    fur = {"solid": "plain", "tone": "solid"}.get(kind) or r.pick("fur", ("light", "tone", "solid"))
    if down:
        for s in (-1, 1):
            sway = round(r.wave(0.8, 0.5 * (s > 0)))
            flap = h.ellipse_mask(s * (w + 1.5) + sway, 4, 2.8, r.whole("flap", 6, 8))
            cloth(h, flap & (h._ys >= -3), fur)
    cloth(h, h.lathe((-6, w - 1), (-5, w + 0.5), (-1, w + 0.5), (0, w - 0.5)), fur)
    if not down:
        for s in (-1, 1):
            cloth(h, h.ellipse_mask(s * (w - 1), -7, 2.6, 4), fur)
    if r.chance("badge", 0.4):
        h.art(0, -3, BUD, clear=1)
    h.put(cv)


@prop("ride_helmet", replaces=("hat", "ears"), wants={"head_w": (0.0, 0.6), "head_h": (0.0, 0.5)})
def _ride(cv, f, r):
    shell = cv.ellipse_mask(f.cx, f.cy - 0.5, f.rx + 1.6, f.ry + 1.6)
    x, y = f.at(15.5, 15)
    x = f.cx + (x - 0.5 - f.cx) * 0.6
    low = f.at(15.5, 28)[1] if r.chance("chin_bar", 0.4) else 99
    u = np.abs(cv._xs - x) / (f.rx * 0.8)
    window = (u**4 + np.clip((y - cv._ys) / (8 * f.sy), 0, 9) ** 4 <= 1) & (cv._ys < low)
    kind = r.pick("paint", ("dark", "dark", "stripe", "plain", "halves"))
    body = shell & ~window
    cv.shape(body, int(kind == "dark"))
    if kind == "stripe":
        cv.px[body & (np.abs(cv._xs - f.cx) < 2)] = 1
    elif kind == "halves":
        cv.px[body & (cv._xs * r.side() > f.cx * r.side())] = 1
    elif kind == "dark":
        cv.arc(f.cx, f.cy, f.rx - 2, f.ry - 1.5, 215, 240, ink=0)
    brow_y = y - 8 * f.sy
    if r.chance("visor_up", 0.6):
        visor = cv.ellipse_mask(x, brow_y - 1, f.rx * 0.95, 2.6)
        cv.shape(visor, 0)
        cv.line([(x - 3, brow_y), (x - 1, brow_y - 2)])


@prop("knight_helmet", replaces=("hat", "ears", "brows"), wants=WORN | {"head_w": (0.0, 0.5)})
def _knight(cv, f, r):
    h = Layer(f, 5.0)
    w, s = h.w + 1, r.side("plume_side")
    if r.chance("plume", 0.75):
        wave = r.wave(1.0)
        plume = h.poly
        plume([(0, -9), (s * 4, -12), (s * (w + 1), -11), (s * (w + 5), -5 + wave),
               (s * (w + 4), 1 + wave), (s * (w + 1), -5), (s * 3, -7)], r.whole("plume_ink", 0, 1))  # fmt: skip
    dark = r.chance("dark", 0.3)
    h.shape(h.dome(w, 9, 0, 2.4), int(dark))
    for k in (-1, 1):
        cheek = h.lathe((-1, 2.2), (9, 1.8), (13, 0.8), x=k * (w + 0.5))
        h.shape(cheek, int(dark))
    lift = r.pick("lift", (0, 0, 1, 2))
    visor = h.lathe(
        (-6 - lift, w - 2), (-4 - lift, w + 1.5), (-1 - lift, w + 1.5), (0 - lift, w - 1)
    )
    h.shape(visor, 0)
    if r.chance("slits"):
        for x in np.arange(-int(w) + 2.5, w - 1, 3):
            h.line([(x, -4 - lift), (x, -2 - lift)])
    else:
        h.line([(-w + 2, -3 - lift), (-1.5, -3 - lift)])
        h.line([(1.5, -3 - lift), (w - 2, -3 - lift)])
    for k in (-1, 1):
        h.art(k * (w + 0.5), 0, "##\n##")
    h.put(cv)


@prop("diver_helmet", replaces=("hat", "ears"),
      wants={"head_w": (0.0, 0.1), "head_h": (0.0, 0.1), "at_x": (-0.2, 0.2), "at_y": (-0.3, 0.0),
             "square": 0.0, "jaw": 0.0})  # fmt: skip
def _diver(cv, f, r):
    dark = r.chance("dark", 0.55)
    away = cv.ellipse_mask(f.cx, f.cy, f.rx + 0.4, f.ry + 0.4)
    y = f.cy + f.ry
    collar = (np.abs(cv._xs - f.cx) <= 11 + (cv._ys - y)) & (cv._ys >= y) & (cv._ys < y + 6)
    cv.shape(collar & ~away, 0)
    for x in range(-9, 10, 6):
        cv.box(f.cx + x - 0.5, y + 3, f.cx + x + 0.5, y + 4, 1)
    shell = cv.ellipse_mask(f.cx, f.cy, f.rx + 3.6, f.ry + 3.4) & ~away
    cv.px[shell] = int(dark)
    cv.px[_boundary(shell | away) & shell] = 1
    bolts = r.pick("bolts", (6, 8))
    for i in range(bolts):
        a = 2 * math.pi * (i + 0.5) / bolts
        x, v = f.cx + math.cos(a) * (f.rx + 2), f.cy + math.sin(a) * (f.ry + 2)
        cv.set(round(x), round(v), 0 if dark else 1)
    s = r.side("bubbles")
    for k in range(2):
        t = (r.beat + k / 2) % 1.0
        n = (1.6, 1.1)[k]
        cv.oval(29 if s > 0 else 2, 8 - 9 * t, n + 1, n + 1, 0, None)
        cv.oval(29 if s > 0 else 2, 8 - 9 * t, n, n)


@prop(
    "space_helmet",
    replaces=("hat",),
    under=True,
    wants={"head_w": (0.0, 0.1), "head_h": (0.0, 0.1), "at_x": (-0.3, 0.3), "at_y": (-0.2, 0.2)},
)
def _space(cv, f, r):
    x = 15.5 + round((f.cx - 15.5) / 2)
    base = 26
    pack = r.pick("suit", ("round", "square", "ribbed"))
    if pack == "round":
        cv.oval(x, 33, 14, 7)
    elif pack == "square":
        cv.box(x - 12, base + 1, x + 12, 34)
    else:
        for k in range(4):
            cv.box(x - 9 - 2 * k, base + 2 * k, x + 9 + 2 * k, base + 2 * k + 2)
    if r.chance("aerial", 0.6):
        s = r.side("aerial_side")
        up = r.beat < 0.5
        cv.line([(x + s * 12, 10), (x + s * 14, 2)])
        cv.disc(x + s * 14, 2, 1.6 if up else 0.8)
    glass = cv.ellipse_mask(x, 15, 15.4, 15.4) & (cv._ys <= base + 2)
    cv.shape(glass)
    s = r.side("glint")
    cv.arc(x, 15, 13, 13, 215 if s < 0 else 300, 240 if s < 0 else 325)
    cv.box(x - 11, base + 1, x + 11, base + 3, r.whole("ring", 0, 1))


NEST = "#  ##   ##   # \n ####.###.######\n###.###.###.### \n ##.##.###.#### \n  ###########   "
BIRDS = (
    "  ###  \n #...# \n##.#..#\n #....##\n #....#\n  ####",
    " ###   \n##.##  \n ######\n ##### \n  ### ",
)


@prop("bird_nest", replaces=("hat",), wants=PERCHED)
def _nest(cv, f, r):
    h = perch(f, r)
    s, hop = r.side(), round(abs(r.wave(1.4)))
    sitter = r.pick("sitter", ("round", "dark", "eggs", "chicks"))
    if sitter in ("round", "dark"):
        h.art(s, -5 - hop, BIRDS[sitter == "dark"], flip=s > 0)
    elif sitter == "eggs":
        for x in (-4, 0.5, 4.5):
            h.art(x, -4, " ## \n#..#\n#..#\n#..#")
    else:
        for i, x in enumerate((-4, 4)):
            up = round(r.wave(1.2, i / 2))
            h.art(x, -5 - up, "# # \n#.# \n### \n##.#\n####\n####", flip=i == 1)
    h.art(0, 0, NEST, clear=0)
    for k in (-1, 1):
        h.line([(k * 7, 1), (k * 10, 0 + k)])
    h.put(cv, crop=False)


APPLES = (
    "    ##  \n   #    \n ## ### \n#..#...#\n#.#....#\n#......#\n#......#\n #....# \n  #### ",
    "    ##  \n   #    \n ### ### \n#########\n##.######\n##.######\n#########\n ####### \n  ## ## ",
)


@prop("apple_balance", replaces=("hat",), wants=PERCHED)
def _apple(cv, f, r):
    h = perch(f, r, lean=False)
    fruit = r.pick("fruit", ("apple", "dark", "pear", "orange", "egg"))
    x = round(r.wave(1.3)) + r.whole("off", -2, 2)
    if fruit in ("apple", "dark"):
        h.art(x, -3, APPLES[fruit == "dark"], flip=r.chance("flip"))
    elif fruit == "pear":
        h.art(x, -4, "   #  \n  ##  \n #..# \n #..# \n#....#\n#.#..#\n#....#\n #### ")
    elif fruit == "orange":
        h.oval(x, -3, 4, 4)
        h.shade(h.ellipse_mask(x + 0.5, -2.5, 2.6, 2.6), 0.25)
        h.line([(x, -8), (x + 3, -9)], thick=2)
    else:
        h.oval(x, -4, 3.2, 4.4)
        h.line([(x - 1, -6), (x - 1.5, -5)])
    h.put(cv, crop=False)
    if r.chance("arrow", 0.25) and fruit in ("apple", "dark"):
        y, s = h.y - 3, r.side("arrow_side")
        cv.line([(h.x + s * 6, y), (h.x + s * 14, y)])
        cv.line([(h.x + s * 12, y - 2), (h.x + s * 14, y), (h.x + s * 12, y + 2)])


@prop("ice_bag", replaces=("hat",), wants=PERCHED | {"head_w": (0.0, 0.4)})
def _ice(cv, f, r):
    h = perch(f, r)
    n, s = r.real("size", 6, 8), r.side()
    x = s * r.whole("off", 0, 3)
    bag = h.ellipse_mask(x, -2, n + 1, 4.2)
    h.shape(bag)
    kind = r.pick("cloth", ("cubes", "check", "water"))
    if kind == "cubes":
        for dx, dy in ((-4, -2), (0, -4), (3, -1)):
            h.art(x + dx, dy, "###\n#.#\n###")
    elif kind == "check":
        cloth(h, bag, "check")
    else:
        h.px[bag & (h._ys > -2 + 0.4 * (h._xs - x) * r.wave(1.0) / 3)] = HALF
        h.px[_boundary(bag)] = 1
    h.art(x, -7, "#####\n#####\n #.# ")
    h.put(cv, crop=False)
    for k in range(r.whole("drips", 1, 2)):
        t = (r.beat + k / 2) % 1.0
        x = min(max(f.cx + (s if k else -s) * (f.rx + 2.5), 2), 29)
        cv.art(x - 1, f.cy - 6 + 14 * t, " # \n#.#\n###" if n > 7 else " # \n###\n###")


@prop("pot_helmet", replaces=ON, wants=WIDE)
def _pot(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0, low=0.3)
    w, s, tall = h.w, r.side(), r.whole("tall", 7, 9)
    kind = r.pick("kind", ("pan", "pan", "colander", "bucket"))
    dark = kind == "pan" and r.chance("dark", 0.6)
    if kind == "bucket":
        h.shape(h.lathe((-tall - 1, w - 2.5), (0, w + 0.5)))
        h.line([(-w, 0), (-w - 1, 5), (-w + 2, 9)] if s < 0 else [(w, 0), (w + 1, 5), (w - 2, 9)])
        h.line([(-w + 1, -3), (w - 1, -3)])
    elif kind == "colander":
        body = h.dome(w, tall, 0, 2.4)
        h.shape(body)
        x, y = (h._xs + OX).astype(int), h._ys.astype(int)
        h.px[body & (y % 2 == 0) & ((x + y // 2) % 3 == 0) & (y < -1)] = 1
        for k in (-1, 1):
            h.art(k * (w + 2), -1, "####\n#..#\n####")
    else:
        h.shape(h.lathe((-tall, w - 1), (-tall + 1, w), (0, w)), int(dark))
        h.box(s * w, -4, s * (w + 7), -2, int(not dark))
        if dark:
            h.line([(-w + 2, -tall + 2), (-w + 2, -3)], 0)
    h.shape(h.lathe((-1, w + 1), (1, w + 1)), 0)
    h.put(cv)


@prop("book_stack", replaces=("hat",), wants=PERCHED)
def _books(cv, f, r):
    h = perch(f, r, lean=False)
    n = r.whole("books", 2, 3)
    y = 1
    for k in range(n):
        w, thick = r.real(f"w{k}", 6, 10), r.whole(f"t{k}", 2, 3) + (n == 2)
        x = r.whole(f"x{k}", -2, 2) + round(r.wave(0.9, 0.1 * k) * k * 0.7)
        s, dark = r.side(f"s{k}"), r.chance(f"d{k}", 0.4)
        h.box(x - w, y - thick, x + w, y, int(dark))
        if dark:
            h.line([(x + s * (w - 3), y - thick + 1), (x + s * (w - 3), y - 1)], 0)
        else:
            h.box(x + s * w, y - thick, x + s * (w - 2), y, 1)
            if thick > 2:
                h.line([(x - s * (w - 2), y - thick // 2 - 0.5), (x, y - thick // 2 - 0.5)])
        y -= thick + (1 if dark else 0)
    h.put(cv, crop=False)


CATS = (
    (
        " #   #         \n"
        " ## ##  ####   \n"
        " ############# \n"
        "############## \n"
        "#..#..#########\n"
        "###.###########\n"
        " ############# \n"
        "  ############ "
    ),
    (
        " #   #         \n"
        " ## ##  ####   \n"
        " #.#.###....## \n"
        "#.......#....# \n"
        "#.#...#.#.....#\n"
        "#...#...#.....#\n"
        " #.....#......#\n"
        "  ############ "
    ),
    (
        " #   #         \n"
        " ## ##  ####   \n"
        " #.#.###....## \n"
        "#.......#....# \n"
        "#.##.##.#.....#\n"
        "#...#...#.....#\n"
        " #.....#......#\n"
        "  ############ "
    ),
)


@prop("cat_nap", replaces=("hat",), wants=PERCHED)
def _cat(cv, f, r):
    """A cat curled up on the head, its tail hanging down and swinging."""
    h = perch(f, r, lean=False)
    s, kind = r.side(), r.whole("kind", 0, 2)
    sway = r.wave(1.6)
    n = f.rx
    h.line([(s * 5, 0), (s * n * 0.7, 2), (s * n, 6), (s * n + sway, 11)], thick=2)
    h.art(0, -3, CATS[kind], flip=s < 0)
    h.put(cv, crop=False)
    if r.chance("snores"):
        up = round(2 * r.beat)
        cv.art(h.x - s * 11 - 2, h.y - 5 - up, "####\n  #\n #\n####")


@prop("aviator_cap", replaces=ON, wants=WORN | {"head_w": (0.0, 0.6)})
def _aviator(cv, f, r):
    h = hat(f, r, 5.0, low=0.0)
    w, dark = h.w, r.chance("dark", 0.65)
    for s in (-1, 1):
        flap = h.lathe((-2, 2.5), (6, 2.4), (9, 1.2), x=s * (w + 1.5))
        h.shape(flap, int(dark))
    h.shape(h.dome(w + 0.5, 8, 0, 2.4), int(dark))
    lens = r.pick(
        "lens", (" #### \n#....#\n#.#..#\n#....#\n #### ", "######\n#....#\n#.#..#\n ####")
    )
    h.box(-w, -4, w, -3, int(not dark))
    for s in (-1, 1):
        h.art(s * 3.5, -3.5, lens, clear=int(dark))
    h.put(cv)
    if r.chance("strap"):
        s = r.side("strap_side")
        x, y = f.at(15.5 + s * 12, 24)
        cv.line([(x, y - 2), (x + s * 2, y + 2 + r.wave(1.0))], thick=2)


@prop("paper_hat", replaces=ON, wants=WORN)
def _paper(cv, f, r):
    hair(cv, f, r)
    h = hat(f, r, 5.0)
    w = h.w + 1
    tall = r.whole("tall", 9, 11)
    h.poly([(-w, 0), (0, -tall), (w, 0)], 0)
    if r.chance("newsprint", 0.6):
        h.line([(-w * 0.25, -5), (w * 0.3, -5)])
        h.line([(-w * 0.1, -7), (w * 0.1, -7)])
    else:
        h.line([(0, -tall), (0, -3)])
    h.shape(h.lathe((-3, w), (0, w + 1)), 0)
    h.line([(-w * 0.4, 0), (-w * 0.4 + 2, -3)])
    h.put(cv)
