"""
Whole characters that are not people: animals, weather, crockery, monsters.

Every one is a body drawn by hand from its own dice, and then the same small set
of features (`Act.eyes`, `Act.mouth`), which take their ink from what is under
them, so that a face works on a black cat as well as on a white one.
"""

import itertools
import math

import numpy as np

from bitmap_face.drawn.kit import character
from bitmap_face.wide import space

CAT_MOUTHS = (
    "#      #\n#  ##  #\n ##  ## ",
    "   ##   \n#  ##  #\n ##  ## ",
    "   ##   \n ##  ## \n#      #",
)


def _near(v: float) -> int:
    return math.floor(v + 0.5)


class Act:
    """One character on its canvas: where it stands, how it leans, and its features."""

    def __init__(self, cv, f, r, hw: float, hh: float):
        self.cv, self.f, self.r = cv, f, r
        self.kx, self.ky = 0.3 + 0.7 * f.sx, 0.3 + 0.7 * f.sy
        self.x = 15.5 + _near(f.at_x * max(0.0, 15.5 - hw * self.kx))
        self.y = 15.5 + _near(f.at_y * max(0.0, 15.5 - hh * self.ky))
        self.fx, self.fy = _near(f.turn_x * 2 * self.kx), _near(f.turn_y * 1.4 * self.ky)
        self.slope, self.base = 0.0, 31.0
        #: Where the eyes end, below and towards the middle: a wide smile must not run into them.
        self.low, self.inner = -9.0, 99.0
        #: Half the width of the head, which big eyes must stay inside.
        self.room = 16.0
        #: Brows stay below `roof`, open mouths above `floor`.
        self.roof, self.floor = 0.0, 31.0

    # -- regions ---------------------------------------------------------------

    def ell(self, dx, y, rx, ry):
        return self.cv.ellipse_mask(self.x + dx, y, rx, ry)

    def slab(self, dx, y, rx, ry, n=5.0):
        """A box with round corners; a bigger `n` is squarer."""
        u, v = np.abs(self.cv._xs - self.x - dx) / rx, np.abs(self.cv._ys - y) / ry
        return u**n + v**n <= 1

    def wedge(self, dx, y0, w0, y1, w1, lean=0.0):
        """Half-width w0 at y0 to w1 at y1; `lean` slides the y0 end sideways."""
        t = (self.cv._ys - y0) / (y1 - y0)
        mid = self.x + dx + lean * (1 - t)
        return (t >= 0) & (t <= 1) & (np.abs(self.cv._xs - mid) <= w0 + (w1 - w0) * t)

    # -- marks -----------------------------------------------------------------

    def put(self, text, dx, y, side=1, clear=0):
        """Art drawn for the right-hand side, its middle `dx` out from ours; `side` -1 mirrors."""
        rows = text.strip("\n").split("\n")
        w = max(map(len, rows))
        left = _near(self.x + dx - (w - 1) / 2)
        if side < 0:
            left = _near(2 * self.x - left - (w - 1))
        self.cv.art(left, y, text, flip=side < 0, clear=clear)

    def both(self, text, dx, y, clear=0):
        for s in (-1, 1):
            self.put(text, dx, y, s, clear)

    def lean(self, base=31.0):
        """Tip what is drawn so far, row by row, about `base`. Features go on after this."""
        px, tilt = self.cv.px, self.f.tilt * 0.16
        cols = np.nonzero(px.any(0))[0]
        if abs(tilt) < 0.02 or not len(cols):
            return
        room = cols[0] if tilt < 0 else 31 - cols[-1]
        reach = max(base - np.nonzero(px.any(1))[0][0], 1)
        self.slope, self.base = math.copysign(min(abs(tilt), (room + 1.5) / reach), tilt), base
        for y in range(32):
            d = self.dx(y)
            row = np.zeros(32, np.uint8)
            row[max(d, 0) : 32 + min(d, 0)] = px[y, max(-d, 0) : 32 - max(d, 0)]
            px[y] = row

    def dx(self, y) -> int:
        return _near(self.slope * (self.base - y))

    def mid(self, y) -> float:
        """The middle of the features at a height."""
        return self.x + self.fx + self.dx(y)

    def dark(self, x, y, rx=1.6, ry=1.6) -> bool:
        m = self.cv.ellipse_mask(x, y, rx, ry)
        return bool(m.any()) and self.cv.px[m].mean() > 0.62

    def bend(self, x, half, fn, ink=1, thick=1):
        """A line y = fn(t), t -1..1 across `half` either side of x, the same on both sides."""
        cols = [x + d for d in np.arange(-half, half + 0.01)]
        ys = [_near(fn((c - x) / max(half, 0.5))) for c in cols]
        for i, (c, y) in enumerate(zip(cols, ys)):
            near = [ys[j] for j in (i - 1, i + 1) if 0 <= j < len(ys)]
            low = max([y, *(n - 1 for n in near)])
            for yy in range(y, low + thick):
                self.cv.set(_near(c), yy, ink)

    # -- features --------------------------------------------------------------

    def eyes(self, y, gap, kinds=("bead", "tall", "shiny", "white"), grow=0, brows=True):
        """Both eyes with their brows, tears and blush."""
        f, r = self.f, self.r
        kind = r.pick("eyes", kinds)
        w, h = {"bead": (2, 3), "tall": (2, 5), "shiny": (4, 5), "white": (5, 6)}[kind]
        big = int(f.eye_size > 0.5) + grow
        w, h = w + big, h + big
        w = max(1, min(w, int(2 * (self.room - 1 - gap))))
        gap = max(gap, w / 2 + 0.5)
        gap = math.floor(gap) + 0.5 if w % 2 else _near(gap)
        y = _near(y + self.fy) - (kind == "tall")
        self.low, self.inner = y + h / 2, gap - w / 2
        for s, o, up, tilt in (
            (-1, f.open_l, f.raise_l, f.tilt_l),
            (1, f.open_r, f.raise_r, f.tilt_r),
        ):
            ex, ey = self.mid(y) + s * gap, y + _near(s * f.tilt * 0.8)
            ink = 0 if self.dark(ex, ey) else 1
            self.eye(ex, ey, w, h, o, s, kind, ink, gap)
            if (
                brows
                and f.brow_style != "none"
                and (abs(up) + abs(tilt) > 0.3 or r.chance("brow", 0.3))
            ):
                top = max(ey - h / 2 - 1.6 - 1.6 * up, self.roof + self.fy)
                thick = 2 if f.brow_style == "thick" else 1
                half = max(w / 2 - 0.5, 1) + (1 if w % 2 else 0.5)
                over, k = top - thick + 1, 1.5 * tilt * s
                self.bend(ex, half, lambda t, over=over, k=k: over - k * t, ink, thick)
            if f.tears >= 0.5:
                y0 = _near(ey + h / 2 + 1 + 3 * r.beat)
                self.cv.art(_near(ex + s) - 1, y0, " # \n#.#\n # " if ink else " . \n...\n . ")
            elif f.blush >= 0.5:
                for k in (0, 1, 2):
                    self.cv.set(_near(ex + s * (w / 2 + k)), _near(ey + h / 2 + 1 + k % 2), ink)

    def eye(self, ex, ey, w, h, o, side, kind="bead", ink=1, gap=9.0):
        cv, f = self.cv, self.f
        if (
            f.eye_style in ("star", "heart", "cross", "spiral")
            and o > 0.35
            and (w > 1 and 3 <= gap <= self.room - 3)
        ):
            art = np.where(space.EYE_ART[f.eye_style][0] == 1, 1, -1)
            art = np.where(art == 1, ink, -1).astype(np.int8)
            space._stamp(cv, _near(ex - art.shape[1] / 2 + 0.5), _near(ey) - 2, art)
            return
        tall = _near(h * min(1.0, 0.15 + o * 1.1)) if o > 0.12 else 0
        if tall < 2:
            half = max(w / 2 - 0.5, 1) + (0.5 if w % 2 == 0 and w < 3 else 0)
            half = min(half + 1 if w < 4 else half, gap - 1)
            self.bend(ex, half, lambda t: ey + 0.5 - f.closed_curve * 1.7 * (1 - t * t), ink)
            return
        cy = ey if tall % 2 else ey - 0.5
        gx, gy = f.gaze_x, f.gaze_y
        if kind != "white":
            ex, cy = ex + _near(gx * 1.3), cy + _near(gy * 0.9)
        u, v = (cv._xs - ex) / (w / 2), (cv._ys - cy) / (tall / 2)
        inner = np.clip(-side * u, -1, 1)
        top = -1 + 0.8 * f.lid_top + 0.55 * f.lid_tilt * inner
        m = (u * u + v * v <= 1.02) & (v >= top) & (v <= 1 - 0.7 * f.lid_bottom)
        if not m.any():
            m = (np.abs(u) <= 1) & (np.abs(cv._ys - ey) < 0.6)
        if kind == "shiny" and not ink:
            kind = "white"
        if kind != "white":
            cv.px[m] = ink
            if kind == "shiny" and tall > 3:
                cv.set(_near(ex - w / 2 + 1.5), _near(cy - tall / 2 + 1.5), 1 - ink)
            return
        cv.shape(m, 0, 1 if ink else None)
        pw = 0.6 if w <= 5 else 1.0 if w == 6 else 1.5
        px = ex + _near(gx * (w / 2 - pw))
        py = cy + _near(gy * max(tall / 2 - 1.5, 0))
        cv.px[cv.ellipse_mask(px, py, pw + 0.1, max(1.1, pw)) & m] = 1

    def ball(self, ex, ey, rad, o, side, tilt=0.0, pupil=1.6):
        """A big round eyeball: the lid comes down over it, and the cheek comes up in a smile."""
        cv, f = self.cv, self.f
        m = cv.ellipse_mask(ex, ey, rad, rad)
        cv.shape(m, 0, 1)
        if o < 0.15:
            self.bend(ex, rad - 1.5 if rad > 3 else 1, lambda t: ey + 0.5
                      - f.closed_curve * 1.4 * (1 - t * t))  # fmt: skip
            return
        reach = max(rad - pupil - 0.6, 0)
        px, py = ex + _near(f.gaze_x * reach), ey + _near(f.gaze_y * reach * 0.8)
        cv.px[cv.ellipse_mask(px, py, pupil, pupil) & m] = 1
        if pupil > 2.2:
            cv.set(_near(px - pupil / 2), _near(py - pupil / 2), 0)
        lid = (
            ey
            - rad
            + 2 * rad * max(0.62 - o, 0)
            - 0.6
            - rad * 0.4 * tilt * side * (cv._xs - ex) / rad
        )
        cv.px[m & (cv._ys < lid)] = 1
        cv.px[m & (cv._ys > ey + rad * (1.25 - 0.8 * max(f.curve, 0)))] = 1

    def mouth(self, y, half=4.0, kinds=("plain", "tooth", "tongue"), deep=6.0):
        """The mouth: a bent line, or a hole when it is open."""
        cv, f = self.cv, self.f
        kind = self.r.pick("mouth", kinds)
        y = y + self.fy
        x = self.mid(y)
        ink = 0 if self.dark(x, y, 2.2, 1.2) else 1
        hw = _near(half * (0.6 + 0.7 * f.width) * (0.6 + 0.4 * self.kx) - 0.5) + 0.5
        hw = max(hw, 1.5)
        bend = min(3.4, 0.9 + hw * 0.55) * f.curve
        if hw > self.inner - 1.5 and bend > 0:
            y += int(y - bend / 2 < self.low + 1.5 and y + bend / 2 + 1.5 < self.floor)
            bend = min(bend, max(1.0, 2 * (y - self.low - 1.5)))

        def centre(t):
            return y + bend * (0.5 - t * t) - f.skew * 1.3 * t + f.tilt * 0.8 * t

        if kind == "cat" and f.open < 0.2:
            step = 0 if f.curve > 0.45 else 1 if f.curve > -0.2 else 2
            art = CAT_MOUTHS[step]
            top = _near(y) - 1
            cv.art(_near(x - 3.5), top, art if ink else art.replace("#", "."))
            return
        if f.open < 0.2:
            self.bend(x, hw, centre, ink)
            if kind == "fangs":
                for s in (-1, 1):
                    fx = x + s * max(hw - 1, 0.5)
                    cv.art(_near(fx), _near(centre(s * 0.6)) + 1, "#\n#" if ink else ".\n.")
            return
        hw = max(1.5, hw - (1 if f.width < 0.4 else 0))
        depth = 1.5 + deep * f.open * (0.6 + 0.4 * self.ky)
        t = np.clip((cv._xs - x) / hw, -1, 1)
        bulge = np.clip(1 - (0.92 * t) ** 2, 0, 1) ** 0.5
        up = centre(t) - depth * (0.35 - 0.2 * f.curve) * bulge
        low = centre(t) + depth * (0.65 + 0.1 * f.curve) * bulge
        m = (np.abs(cv._xs - x) <= hw) & (cv._ys >= up - 0.4) & (cv._ys <= low + 0.4)
        m &= cv._ys <= self.floor + self.fy
        if not m.any():
            return self.bend(x, hw, centre, ink)
        cv.px[m] = ink
        inside = m & ~space._boundary(m)
        if kind == "tooth":
            cv.px[inside & (cv._ys <= up + 1.8)] = 1 - ink
        elif kind == "tongue" and depth > 3:
            y1 = np.nonzero(m)[0].max()
            cv.px[inside & cv.ellipse_mask(x, y1 - 0.5, max(1.4, hw * 0.6), 1.8)] = 1 - ink
        elif kind == "fangs":
            fang = np.abs(np.abs(cv._xs - x) - max(hw - 1.5, 0.5)) < 0.6
            cv.px[inside & fang & (cv._ys <= up + 2.8)] = 1 - ink


def _droop(f) -> float:
    """0 when well, towards 1 when sad: for ears, leaves and petals."""
    return min(1.0, max(0.0, -f.curve))


# -- animals ------------------------------------------------------------------------


def _seat(a, y, w, dark, paws=True):
    """A small sitting body under a head, from y down to the ground."""
    cv = a.cv
    m = a.wedge(0, y - 3, w * 0.6, 28, w) | a.ell(0, 27, w + 0.6, 4)
    m &= cv._ys <= 30.4
    cv.shape(m, dark, 1)
    if paws:
        a.both(" ##\n#..#\n####" if not dark else "    \n .. \n####", 2.5, 28)


@character("cat")
def _cat(cv, f, r):
    sit = r.chance("sit", 0.45)
    a = Act(cv, f, r, 13, 13)
    coat = r.pick("coat", ("white", "black", "tabby", "patch", "white"))
    dark = int(coat == "black")
    rx, ry = (9 * a.kx + 0.7, 7.6 * a.ky + 0.4) if sit else (11.5 * a.kx, 9 * a.ky)
    y = 12.5 if sit else a.y + 3
    if sit:
        s, sway = r.side("tail"), _near(r.wave(1.6))
        x = a.x + s * 6
        cv.line([(x, 28), (x + s * 5, 27), (x + s * 7, 23), (x + s * 6 + sway, 18)], thick=2)
        _seat(a, y + ry, 6, dark)
    tall, wide = r.whole("ear", 4, 6), r.real("earw", 3.2, 4.4)
    ears = a.ell(0, y, rx, ry)
    for s in (-1, 1):
        flat = 3 * _droop(f)
        base = y - ry * 0.35
        ears |= a.wedge(s * (rx - wide), base - ry * 0.45 - tall + flat, 0.5, base, wide,
                        s * (1.5 + flat))  # fmt: skip
    cv.shape(ears, dark, 1)
    if coat == "patch":
        half = (cv._xs - a.x) * r.side("patch") > 1.2
        cv.px[ears & half & (cv._ys < y + 0.5)] = 1
    elif coat == "tabby":
        top = _near(y - ry)
        a.put("#.#\n#.#\n#.#", 0, top + 1)
        a.both("##\n..\n##" if rx < 9 else "###\n...\n###", rx - 2, _near(y + 1))
    a.lean()
    a.room, a.roof, a.floor = rx, y - ry + 1, y + ry - 1.4
    a.eyes(y - 1, rx * 0.44, ("bead", "tall", "white", "shiny"), brows=not dark)
    ny = _near(y + 1.6 + a.fy)
    x = a.mid(ny)
    ink = "." if dark else "#"
    cv.art(_near(x - 0.5), ny, ink * 2)
    a.mouth(ny + 2 - a.fy, 3.4, ("cat", "cat", "plain", "tongue"), 4)
    perk = _near(f.curve * 1.4)
    for s in (-1, 1):
        for k in (0, 1):
            x0 = a.mid(y) + s * (rx - 0.5)
            y0 = _near(y + 1.5 + 2 * k)
            cv.line([(_near(x0), y0), (_near(x0 + s * 4), y0 + k - perk)])


@character("puppy")
def _puppy(cv, f, r):
    sit = r.chance("sit", 0.4)
    a = Act(cv, f, r, 13, 13)
    dark = int(r.chance("dark", 0.2))
    rx, ry = (8.4 * a.kx + 0.6, 8.4 * a.ky) if sit else (9.6 * a.kx, 11 * a.ky)
    y = 12.0 if sit else a.y
    if sit:
        s = r.side("tail")
        x, up = a.x + s * 6, _near(r.wave(2) * (0.4 + max(f.curve, 0)))
        cv.line([(x, 28), (x + s * 4, 25), (x + s * 6, 21 + up)], thick=2)
        _seat(a, y + ry, 6, dark)
    head = a.slab(0, y, rx, ry, 2.6)
    cv.shape(head, dark, 1)
    if not dark and r.chance("spot", 0.6):
        s = r.side("spot side")
        cv.px[head & a.ell(s * rx * 0.5, y - ry * 0.3, rx * 0.46, ry * 0.5)] = 1
    long, ear = r.real("long", 0.5, 0.85), r.pick("ear", (1, 1, 0))
    for s in (-1, 1):
        hop = _near(r.wave(1, 0.25 * s) * max(f.curve, 0))
        ey = y - ry * 0.45 + ry * long * 0.6 - hop
        m = a.ell(s * (rx + 0.6), ey, 3.0, ry * long)
        if not ear and s == r.side("up"):
            m = a.wedge(s * (rx - 2), y - ry - 3 - hop, 1, y - ry * 0.4, 3, s * 2)
        grown = a.ell(s * (rx + 0.6), ey, 4, ry * long + 1)
        cv.px[grown & head] = 0 if not dark else 1
        cv.shape(m, 0 if dark else ear, 1)
    a.lean()
    a.room, a.roof, a.floor = rx - 1, y - ry + 1, y + ry - 1.4
    a.eyes(y - ry * 0.25, rx * 0.42, ("bead", "shiny", "tall"))
    ny = _near(y + ry * 0.14 + a.fy)
    x = a.mid(ny)
    muzzle = cv.ellipse_mask(x, ny + ry * 0.36, rx * 0.62, ry * 0.42)
    cv.px[muzzle & a.slab(a.dx(ny), y, rx - 1.5, ry - 1.5, 2.6)] = 0
    cv.art(_near(x - 1.5), ny, "####\n####\n ## " if ry > 6 else "####\n ## ")
    my = ny + (5 if ry > 6 else 3)
    a.mouth(my - a.fy, 3.4, ("cat", "plain", "tongue"), 5)
    if f.curve > 0.4 and r.chance("lick", 0.5):
        cv.art(_near(x - 1.5), _near(my) + 1, "#..#\n#..#\n ## ", clear=0)


@character("rabbit")
def _rabbit(cv, f, r):
    a = Act(cv, f, r, 10, 15)
    dark = int(r.chance("dark", 0.25))
    long = r.whole("long", 10, 13)
    rx, ry = 9 * a.kx + 0.5, 8 * a.ky
    y = 31 - ry + _near(-r.real("up", 0, 2))
    m = a.slab(0, y, rx, ry, 2.3)
    ears = np.zeros_like(m)
    lop = r.pick("lop", (0, 0, -1, 1))
    for s in (-1, 1):
        w = r.real("earw", 2.1, 3.1)
        sag = _droop(f)
        top = y - ry - long + 3
        if s == lop or sag > 0.6:
            ear = a.wedge(s * rx * 0.45, top + 5, w, y - ry * 0.5, w * 0.8, s * 1.5)
            ear |= a.ell(s * (rx * 0.45 + 4), top + 6.5, 4, w)
        else:
            twitch = _near(r.wave(0.8, 0.2 * s)) + 2 * sag * s * s
            ear = a.ell(s * (rx * 0.42 + 0.6), top + long / 2 + twitch, w, long / 2 + 1.5)
        ears |= ear
        cv.shape(ear, dark, 1)
        inner = a.ell(s * (rx * 0.42 + 0.6), top + long / 2 + 1, 0.6, long / 2 - 2)
        if s != lop and sag <= 0.6:
            cv.px[inner] = 1 - dark
    cv.shape(m, dark, 1)
    a.lean()
    a.eyes(y - 1.5, rx * 0.5, ("bead", "tall", "shiny", "white"))
    ny = _near(y + 1.5 + a.fy)
    x = a.mid(ny)
    cv.art(_near(x - 1.5), ny, "####\n ## ".replace("#", "." if dark else "#"))
    a.room, a.floor = rx, y + ry - 1.5
    a.mouth(y + 4, 3.2, ("cat", "plain"), 3)
    if f.open < 0.2 and ry > 7 and r.chance("teeth", 0.6):
        cv.art(_near(x - 1.5), _near(y + 5 + a.fy), "#..#\n#..#\n ## ")


@character("owl")
def _owl(cv, f, r):
    a = Act(cv, f, r, 11, 15)
    dark = int(r.chance("dark", 0.3))
    rx, ry = 10 * a.kx + 0.4, 12.5 * a.ky
    y = 28.5 - ry
    m = a.slab(0, y, rx, ry, 2.6)
    for s in (-1, 1):
        tip = y - ry - r.real("tuft", 0, 2) + 2 * _droop(f)
        m |= a.wedge(s * (rx - 3), tip, 0.5, y - ry * 0.5, 3, s * 2.5)
    cv.shape(m, dark, 1)
    lift = _near(r.wave(1)) if f.open > 0.3 else 0
    for s in (-1, 1):
        wing = a.ell(s * (rx - 0.5), y + ry * 0.42 - lift, 2.6, ry * 0.46)
        cv.shape(wing, 1 - dark, 1)
    ink = "." if dark else "#"
    chest = r.pick("chest", ("# #\n #", "#", "##"))
    for j in range(2):
        for d in (-3, 0, 3) if j == 0 else (-1.5, 1.5):
            a.put(chest.replace("#", ink), d, _near(y + ry * 0.45 + 3 * j))
    cv.line([(a.x - rx - 3, 29), (a.x + rx + 3, 29)], thick=2)
    a.both("# #\n# #", 3, 28)
    a.lean()
    ey, big = _near(y - ry * 0.36 + a.fy), max(3.5, 4.5 * a.kx)
    for s, o, tilt in ((-1, f.open_l, f.tilt_l), (1, f.open_r, f.tilt_r)):
        ex = a.mid(ey) + s * (math.floor(big) + 0.5)
        a.ball(ex, ey, big, o, s, tilt, r.real("pupil", 1.5, 2.6))
    x, by = a.mid(ey), _near(ey + 2)
    cv.art(_near(x - 1.5), by, "####\n#..#\n ## ", clear=1)
    if f.open >= 0.2:
        n = 1 + _near(2 * f.open)
        cv.art(_near(x - 1.5), by + 2, "####\n" * n + " ## ")


@character("frog")
def _frog(cv, f, r):
    a = Act(cv, f, r, 14, 11)
    dark = int(r.chance("dark", 0.25))
    rx, ry = 13 * a.kx, 8 * a.ky
    y = a.y + 3
    puff = r.wave(0.9)
    if r.chance("legs", 0.6):
        for s in (-1, 1):
            cv.shape(a.ell(s * (rx - 2), y + ry - 1, 4, 4), dark, 1)
            a.put("######\n# # #", rx - 2, _near(y + ry + 1), s)
    m = a.ell(0, y, rx, ry + puff * 0.5)
    er = r.real("bump", 3.6, 4.8)
    gap = _near(rx * r.real("gap", 0.42, 0.62) + 0.5) + 0.0
    ey = _near(y - ry - 0.4)
    for s in (-1, 1):
        m |= a.ell(s * gap, ey, er, er)
    cv.shape(m, dark, 1)
    if not dark:
        for i in range(r.whole("spots", 0, 3)):
            a.put(
                "##\n##",
                r.pick(f"sx{i}", (-8, -5, 6, 9)) * a.kx,
                _near(y + r.whole(f"sy{i}", -3, 0)),
            )
    a.lean()
    for s, o in ((-1, f.open_l), (1, f.open_r)):
        ex = a.x + a.dx(ey) + s * gap
        a.eye(ex, ey, 4 + (er > 4.2) * 2, 5, o, s, r.pick("eyes", ("white", "shiny", "bead")),
              1 - dark)  # fmt: skip
        tilt = f.tilt_l if s < 0 else f.tilt_r
        if abs(tilt) > 0.3:
            a.bend(ex, 3.5, lambda t, k=1.5 * tilt * s: ey - er + 0.4 - k * t, 1 - dark)
    a.both("#" if not dark else ".", 1, _near(y - 2))
    a.room, a.floor = rx, y + ry - 1.5
    a.mouth(y + 2, 8.5, ("plain", "tongue", "plain"), 6)


@character("bear")
def _bear(cv, f, r):
    a = Act(cv, f, r, 13, 13)
    dark = int(r.chance("dark", 0.4))
    rx, ry = 11.5 * a.kx, r.real("tall", 9.5, 11) * a.ky
    y = min(a.y + 2, 31 - ry)
    er, out = r.real("ear", 2.8, 4.4), r.real("out", 0.68, 0.84)
    for s in (-1, 1):
        ear = a.ell(s * rx * out, y - ry * 0.74, er, er)
        cv.shape(ear, dark, 1)
        core = a.ell(s * rx * out, y - ry * 0.74, er - 1.8, er - 1.8)
        cv.px[core] = 1 - dark
    cv.shape(a.slab(0, y, rx, ry, 2.4), dark, 1)
    a.lean()
    a.room = rx
    a.eyes(y - ry * 0.22, rx * 0.44, ("bead", "bead", "shiny", "white"))
    ny = _near(y + ry * 0.18 + a.fy)
    x = a.mid(ny)
    snout = cv.ellipse_mask(x, ny + ry * 0.3, rx * 0.54, ry * 0.44)
    cv.shape(snout & cv.mask(lambda _, v: v < y + ry - 0.6), 0, 1)
    nose = r.pick("nose", (" ## \n####\n ## ", "####\n####\n ## ", "#..#\n####\n ## "))
    cv.art(_near(x - 1.5), ny - 1, nose)
    a.floor = y + ry - 2 - a.fy
    a.mouth(ny + 3.4 - a.fy, 3.0, ("plain", "cat", "tongue"), 3.4)


@character("fish")
def _fish(cv, f, r):
    a = Act(cv, f, r, 15, 11)
    s = r.side()
    rx, ry = 11 * a.kx, r.real("fat", 8.5, 11) * a.ky
    y = a.y + _near(r.wave(0.8))
    dark = int(r.chance("dark", 0.25))
    swing = r.wave(1.6)
    tail = a.x - s * rx * 0.7
    reach, fan = tail - s * 7.5, r.real("fan", 4, 7)
    cv.poly([(tail, y), (reach, y - fan + swing), (reach + s * 2.5, y), (reach, y + fan + swing)],
            dark, 1)  # fmt: skip
    fin = r.whole("fin", 3, 5)
    cv.poly([(a.x - s * 4, y - ry + 3), (a.x - s * 6, y - ry - fin + 2), (a.x + s * 4, y - ry + 1)],
            1, 1)  # fmt: skip
    body = a.ell(s * 2, y, rx, ry)
    cv.shape(body, dark, 1)
    skin = r.pick("skin", ("stripes", "scales", "plain", "dots"))
    back = body & ((cv._xs - a.x) * s < -2.5)
    if skin == "stripes":
        cv.px[back & (np.floor((cv._xs - a.x + 0.5) / 2) % 2 == 0)] ^= 1
    elif skin == "scales":
        cv.shade(back, 0.5)
    elif skin == "dots":
        cv.px[back & ((cv._xs + 2 * np.floor(cv._ys / 2)) % 4 < 1) & (cv._ys % 2 < 1)] ^= 1
    cv.shape(body, None, 1)
    a.lean(y + ry)
    a.x += s * (_near(rx * 0.3) + 1)
    a.room, a.roof, a.floor = rx * 0.75, y - ry + 2, y + ry * 0.85
    a.eyes(y - ry * 0.2, 3.5, ("white", "tall", "white"))
    a.mouth(y + ry * 0.45, 3.0, ("plain", "tooth"), 4)
    bx = a.x + s * (rx * 0.6 + 2)
    for i in range(r.whole("bubbles", 0, 3)):
        rise = (r.beat + i / 3) % 1
        top = _near(y - 2 - rise * 13)
        cv.art(_near(min(max(bx + (i % 2), 0), 28)), top, " # \n# #\n # " if i % 2 else "##\n##")


@character("mouse")
def _mouse(cv, f, r):
    a = Act(cv, f, r, 15, 13)
    rx, ry = 9.5 * a.kx + 0.5, 10 * a.ky
    y = min(a.y + 4, 30 - ry)
    er = r.real("ear", 4.6, 6.2) * (0.5 + 0.5 * a.kx)
    tone = r.pick("tone", (0.5, 0.25, 0.0))
    for d in (-1, 1):
        ex, ey = d * (rx + er * 0.18), y - ry * 0.7 + 2 * _droop(f)
        cv.shape(a.ell(ex, ey, er, er), 0, 1)
        core = a.ell(ex, ey, er - 2, er - 2)
        if tone:
            cv.shade(core, tone)
    cheek = a.ell(0, y - 1, rx, ry - 1) | a.wedge(0, y, rx, y + ry, 2.6)
    cv.shape(cheek, 0, 1)
    a.lean()
    a.room, a.roof = rx, y - ry + 2
    a.eyes(y - 2, rx * 0.48, ("bead", "shiny", "tall"))
    ny = _near(y + ry * 0.3 + a.fy)
    x = a.mid(ny)
    a.floor = y + ry - 1.5 - a.fy
    a.mouth(ny + 2.6 - a.fy, 2.4, ("plain", "tongue"), 3)
    cv.art(_near(x - 1.5), ny - 1, " ## \n####\n ## " if r.chance("big nose") else "####\n ## ")
    for d in (-1, 1):
        for k in (-1, 1):
            side = a.x + a.dx(ny) + d * (rx + (2.6 - rx) * (ny + k - y) / ry + 1.5)
            cv.line([(_near(side), ny + k), (_near(side + d * 4), ny + 2 * k - _near(f.curve))])


@character("elephant")
def _elephant(cv, f, r):
    a = Act(cv, f, r, 15, 13)
    dark = 0
    rx, ry = 8.6 * a.kx + 0.5, 9.5 * a.ky
    y = a.y - 2
    flap = r.wave(0.9)
    ear, low = r.real("ear", 5, 6) * a.kx, r.real("low", 0, 3)
    for s in (-1, 1):
        m = a.ell(s * (rx + ear * 0.45 + flap), y - 1 + low + 2 * _droop(f), ear, ry * 0.9)
        cv.shape(m, dark, 1)
        core = a.ell(s * (rx + ear * 0.5 + flap), y + low + 2 * _droop(f), ear - 2.2, ry * 0.9 - 3)
        if r.chance("tone", 0.6) and not dark:
            cv.shade(core, 0.5)
    head = a.slab(0, y, rx, ry, 2.5)
    cv.px[a.slab(0, y, rx + 1, ry + 1, 2.5)] = 0 if not dark else 1
    cv.shape(head, dark, 1)
    a.lean()
    a.room = rx
    a.roof = y - ry + 1
    a.eyes(y - 3, rx * 0.6, ("bead", "bead", "white"))
    s = r.side("trunk")
    ny = y - 1 + a.fy
    x = a.mid(ny)
    a.floor = y + ry - 3
    a.mouth(y + ry * 0.42, min(6.5, rx - 2.5), ("plain", "tongue"), 3.0)
    _trunk(cv, r, x, ny, s, min(y + ry + 5, 29.5), f.curve + 0.25 * r.wave(1))


def _trunk(cv, r, x, y, s, end, curl):
    """A slim trunk down the middle; the corners of the mouth show either side of it."""
    lift = 4.5 * min(max(curl, -0.3), 1.0)
    path = [(x, y), (x, end - 3), (x + s * 1.5, end), (x + s * 5, end - lift)]
    ink = np.zeros((32, 32), bool)
    for (x0, y0), (x1, y1) in itertools.pairwise(path):
        for t in np.linspace(0, 1, 9):
            ink |= cv.ellipse_mask(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 1.7, 1.7)
    halo = ink.copy()
    halo[:, 1:] |= ink[:, :-1]
    halo[:, :-1] |= ink[:, 1:]
    cv.px[halo & (cv._ys > y + 2)] = 0
    cv.shape(ink, 0, 1)
    cv.px[ink & (np.abs(cv._ys - y) < 1.8) & (np.abs(cv._xs - x) < 1.2)] = 0
    if r.chance("wrinkles", 0.6):
        for k in (5, 8):
            if y + k < end - 3:
                cv.set(_near(x), _near(y + k), 1)


@character("snail")
def _snail(cv, f, r):
    a = Act(cv, f, r, 15.5, 13)
    s = r.side()
    base = 30
    crawl = _near(r.wave(0.8))
    big = r.real("shell", 6.4, 8.2)
    neck = r.whole("neck", 0, 3)
    hx, hy = a.x + s * 7, 22 - neck * a.ky
    foot = cv.ellipse_mask(a.x, base - 1, 15, 2.6) & (cv._ys <= base)
    head = cv.ellipse_mask(hx, hy, 6, 5.4) | (
        (np.abs(cv._xs - hx) < 4.2) & (cv._ys > hy) & (cv._ys <= base))  # fmt: skip
    cv.shape(foot | head, 0, 1)
    sx, sy = hx - s * (6.2 + big), base - 1 - big
    shell = cv.ellipse_mask(sx, sy, big, big)
    cv.px[cv.ellipse_mask(sx, sy, big + 1, big + 1)] = 0
    dark = int(r.chance("dark", 0.35))
    cv.shape(shell, dark, 1)
    turns = [(sx + s * t * big * math.cos(8 * t + 0.6), sy + t * big * math.sin(8 * t + 0.6))
             for t in np.linspace(0.08, 0.98, 60)]  # fmt: skip
    cv.line(turns, 1 - dark)
    if dark:
        cv.shape(shell, None, 1)
    er = r.pick("eye", (2.6, 3.5))
    for d, o, tilt in ((-1, f.open_l, f.tilt_l), (1, f.open_r, f.tilt_r)):
        ey = _near(hy - 9 + 2 * _droop(f) + d * f.tilt + crawl * d * 0.6)
        ex = hx + _near(a.fx * 0.5) + d * (er + 0.5 if er > 3 else 3.5)
        ex = _near(ex - 0.5) + 0.5 if er > 3 else _near(ex)
        cv.line([(hx + d * 2.5, hy - 4), (ex, ey + 2)], thick=2)
        a.ball(ex, ey, er, o, d, tilt, 1.2 if er > 3 else 0.8)
    a.x = hx
    a.slope = 0
    a.room = 6
    a.mouth(hy + 1, 3.2, ("plain", "tongue", "tooth"), 4)


# -- made things --------------------------------------------------------------------


@character("robot")
def _robot(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    rx, ry = r.real("wide", 9, 11.4) * a.kx, 8.6 * a.ky
    y = 6.5 + ry
    dark = int(r.chance("dark", 0.25))
    neck = _near(y + ry)
    body = a.slab(0, 30, rx * 0.72, 30 - neck - 1.4, 6)
    cv.px[a.slab(0, neck, 2.6, 3)] = 1
    cv.shape(body, 1 - dark if r.chance("suit") else 0, 1)
    if not a.dark(a.x, 29):
        a.put(r.pick("panel", ("# #\n   \n###", "####\n#..#\n####", "#.#.#")), 0, neck + 3)
    wave = _near(r.wave(1.5))
    for s in (-1, 1):
        up = f.curve > 0.4 and s == r.side("arm")
        x0, x1 = a.x + s * rx * 0.7, a.x + s * (rx + 1)
        hand = neck - 1 + wave if up else 29
        cv.line([(x0, neck + 2), (x1, neck + 3), (x1, hand)], thick=2)
    ant = r.pick("antenna", ("ball", "pair", "coil", "dish"))
    top = _near(y - ry)
    blink = "####\n####" if r.beat < 0.5 else "####\n#..#\n#..#\n####"
    if ant == "ball":
        a.put(" ## \n" + blink[:9] + "\n ## \n ## \n ## ", 0, top - 5)
    elif ant == "pair":
        a.both("###\n###\n #\n#", rx * 0.55, top - 4)
    elif ant == "coil":
        a.put("####\n   #\n####\n#\n####", 0, top - 5)
    else:
        a.put("#    #\n#    #\n ####\n  ##\n  ##", 0, top - 5)
    cv.shape(a.slab(0, y, rx + 1.8, 3, 6), 1, 1)
    shape = r.pick("shape", ("dome", "bucket", "drum"))
    if shape == "dome":
        head = a.ell(0, y + 1, rx, ry + 1.4) & (cv._ys <= y + 1) | a.slab(
            0, y + ry / 2, rx, ry / 2, 9
        )
    elif shape == "bucket":
        head = a.wedge(0, top, rx * 0.62, neck, rx)
    else:
        head = a.slab(0, y, rx, ry, 2.7)
    cv.shape(head, dark, 1)
    if not dark and shape != "drum":
        a.both("#", rx - 2, neck - 2)
        a.both("#", rx - 4, neck - 2)
    a.lean()
    ink = 1 - dark
    ey, gap = _near(y - ry * 0.25 + a.fy), math.floor(rx * 0.4) + 0.5
    square = r.chance("square", 0.6)
    for s, o, tilt, up in ((-1, f.open_l, f.tilt_l, f.raise_l), (1, f.open_r, f.tilt_r, f.raise_r)):
        ex = a.mid(ey) + s * gap
        if not square:
            a.eye(ex, ey, 5, 5, o, s, "white", ink, gap)
        else:
            h = _near(2.4 * o)
            pane = (np.abs(cv._xs - ex) < 2.6) & (np.abs(cv._ys - ey) <= h)
            cv.shape(pane, 0, 1 if ink else None)
            if h:
                gx, gy = _near(f.gaze_x), _near(f.gaze_y * (h > 1))
                cv.px[(np.abs(cv._xs - ex - gx) < 1.1) & (np.abs(cv._ys - ey - gy) < h - 0.4)] = 1
        if abs(tilt) + abs(up) > 0.3:
            a.bend(ex, 2.5, lambda t, y=ey - 4.3 - up, k=1.3 * tilt * s: y - k * t, ink)
    my, x = _near(y + ry * 0.48 + a.fy), a.mid(y)
    if r.chance("grille", 0.6):
        hw, h = _near(3 + 2 * f.width * a.kx) + 0.5, 1 + _near(1.6 * f.open)
        u = cv._xs - x
        sag = np.floor(f.curve * 1.4 * (1 - 2 * (u / hw) ** 2) + 0.5)
        m = (np.abs(u) <= hw) & (np.abs(cv._ys - my - sag) <= h)
        cv.shape(m, 0, 1)
        cv.px[m & (np.floor(np.abs(u)) % 2 == 0)] = 1
    else:
        a.mouth(my - a.fy, 4, ("plain", "tooth"), 4)


def _steam(cv, r, x, top, n=2, gap=5):
    """Wisps that climb and curl, one pixel a step."""
    for i in range(n):
        x0 = x + (i - (n - 1) / 2) * gap
        for y in range(max(0, top - 6), top):
            if (y + i) % 7 != 0:
                cv.set(_near(x0 + 1.1 * math.sin(y * 0.95 + i * 2 + 2 * math.pi * r.beat)), y)


@character("teapot")
def _teapot(cv, f, r):
    a = Act(cv, f, r, 15, 12)
    s = r.side("spout")
    rx, ry = 9.6 * a.kx, r.real("tall", 8, 9.6) * a.ky
    y = 29 - ry
    dark = int(r.chance("dark", 0.3))
    hx = a.x - s * (rx + 0.6)
    cv.oval(hx, y - 1, 4.4, 5.4, 0, 1)
    cv.oval(hx, y - 1, 2.6, 3.6, 0, 1)
    sx = a.x + s * rx * 0.7
    cv.poly([(sx, y + 4), (sx + s * 5, y), (sx + s * 6, y - 6), (sx + s * 9, y - 7),
             (sx + s * 8, y + 1), (sx, y + 7)], dark, 1)  # fmt: skip
    cv.shape(a.ell(0, y, rx, ry), dark, 1)
    cv.px[a.slab(0, 30, rx * 0.55, 0.9)] = 1
    hop = _near(abs(r.wave(1.6))) if f.open > 0.4 else 0
    top = _near(y - ry) - hop
    cv.shape(a.slab(0, top + 1, rx * 0.56, 1.8, 3), 1 - dark, 1)
    a.put(r.pick("knob", (" ## \n####\n ## ", "##\n##", "######\n ####")), 0, top - 3)
    if not dark:
        band = r.pick("band", ("none", "dots", "wave"))
        if band != "none":
            for k in np.arange(-6.5, 7, 2 if band == "dots" else 1):
                yy = _near(y + ry * 0.76) + (int(abs(k)) % 2 if band == "wave" else 0)
                if abs(k) < rx * 0.6:
                    cv.set(_near(a.x + k), yy)
    a.lean()
    _steam(cv, r, a.x + s * (rx * 0.7 + 7) + a.dx(5), _near(y - 9), 1)
    a.room, a.roof, a.floor = rx, y - ry + 4, y + ry - 2
    a.eyes(y - 1.5, rx * 0.4, ("bead", "tall", "white", "shiny"))
    a.mouth(y + ry * 0.4, 3.6, ("plain", "tongue", "tooth"), 4)


@character("mug")
def _mug(cv, f, r):
    a = Act(cv, f, r, 13, 13)
    s = r.side("handle")
    a.x -= s * 2
    rx, y0, y1 = 9 * a.kx, 11.0 + _near(3 * (1 - a.ky) * 3), 29.0
    y, ry = (y0 + y1) / 2, (y1 - y0) / 2 + 0.4
    dark = int(r.chance("dark", 0.3))
    n = r.pick("ear", (2.4, 5.0))
    cv.shape(a.slab(s * rx, y, 5.6, ry * 0.62, n), 0, 1)
    cv.shape(a.slab(s * rx, y, 3.4, ry * 0.62 - 2, n), 0, 1)
    cup = a.wedge(0, y0, rx, y1, rx - r.pick("taper", (0, 0, 2)))
    cv.shape(cup | a.slab(0, y1 - 1, rx - 1.6, 2), dark, 1)
    rim = a.ell(0, y0, rx + 0.2, 2.4)
    cv.shape(rim, 0, 1)
    cv.px[a.ell(0, y0 + 0.6, rx - 1.6, 1.3)] = 1
    if not dark:
        trim = r.pick("trim", ("none", "band", "check"))
        yy = _near(y1 - 2)
        for k in np.arange(-rx + 2.5, rx - 2):
            for j in range(2):
                on = trim == "band" and j == 1 or trim == "check" and (_near(k) // 2 + j) % 2
                if on:
                    cv.set(_near(a.x + k), yy + j)
    a.lean()
    extra = r.pick("extra", ("steam", "steam", "bag", "straw"))
    x = a.x + a.dx(y0)
    if extra == "steam":
        _steam(cv, r, x, _near(y0 - 3), r.whole("wisps", 2, 3), 5)
    elif extra == "straw":
        cv.line([(x - s * 3, y0), (x - s * 6, y0 - 8), (x - s * 9, y0 - 9)], thick=2)
    else:
        x2, sway = x - s * 5, _near(r.wave(0.8))
        cv.line([(x2, y0 + 1), (x2 - s * 3, y0 + 1), (x2 - s * 4 + sway, y0 + 5)], 1)
        cv.art(_near(x2 - s * 4 + sway) - 2, _near(y0) + 5, "#####\n#...#\n#...#\n#####", clear=1)
        _steam(cv, r, x, _near(y0 - 3), 2, 6)
    a.room, a.roof, a.floor = rx, y0 + 3.5, y1 - 2
    a.eyes(y + 0.5, rx * 0.46, ("bead", "tall", "white", "shiny"))
    a.mouth(y + 5, 3.6, ("plain", "tongue", "tooth"), 4)


@character("toast")
def _toast(cv, f, r):
    a = Act(cv, f, r, 13, 14)
    rx, ry = 11 * a.kx, 12 * a.ky
    y = min(a.y, 28 - ry)
    hop = _near(abs(r.wave(1.4)) * max(f.curve, 0))
    y -= hop
    loaf = a.slab(0, y + 2, rx - 1.4, ry - 2, 8)
    lobes = r.pick("lobes", ("two", "one"))
    if lobes == "two":
        for s in (-1, 1):
            loaf |= a.ell(s * rx * 0.44, y - ry * 0.52, rx * 0.58, ry * 0.46)
    else:
        loaf |= a.slab(0, y - ry * 0.55, rx, ry * 0.42, 2.4)
    top = r.pick("top", ("plain", "butter", "jam", "bite"))
    legs = r.chance("legs", 0.6)
    if legs:
        swing = _near(r.wave(1))
        for s in (-1, 1):
            x = a.x + s * 4
            cv.line([(x, y + ry - 1), (x, 30)])
            cv.line([(x, 30), (x + s * 2, 30)])
            cv.line([(a.x + s * (rx - 2), y + 2), (a.x + s * (rx + 2), y + 5),
                     (a.x + s * (rx + 3), y + 3 + swing * s - _near(3 * f.curve))])  # fmt: skip
    if top == "bite":
        s = r.side("bite side")
        for dx, dy in ((1, 0), (-2, -3), (2.4, 3.4)):
            loaf &= ~a.ell(s * (rx + dx), y - ry * 0.72 + dy, 2.5, 2.5)
    depth = r.pick("crust", (1, 2, 2))
    crumb = loaf.copy()
    for _ in range(depth):
        crumb &= ~space._boundary(crumb)
    cv.px[loaf] = 1
    if r.chance("pale", 0.35):
        cv.shade(loaf & ~space._boundary(loaf), 0.5)
    cv.px[crumb] = 0
    if top == "butter":
        x = a.x + r.side("pat side") * 2
        cv.poly(
            [(x - 4, y - ry + 3), (x + 2, y - ry + 1), (x + 5, y - ry + 4), (x - 1, y - ry + 6)]
        )
    elif top == "jam":
        wob = np.abs((cv._xs + r.whole("jam", 0, 5)) % 6 - 3)
        cv.px[crumb & (cv._ys < y - ry * 0.62 + wob)] = 1
    a.lean()
    a.room, a.roof, a.floor = rx - 2, y - ry * 0.5, y + ry - 3
    a.eyes(y - 0.5, rx * 0.42, ("bead", "tall", "shiny", "white"))
    a.mouth(y + 5, 4, ("plain", "tongue", "tooth"), 5)
    if a.f.blush < 0.5 and r.chance("cheek", 0.4):
        for s in (-1, 1):
            cv.art(_near(a.mid(y) + s * (rx - 4) - 0.5), _near(y + 3 + a.fy), "##")


@character("egg")
def _egg(cv, f, r):
    a = Act(cv, f, r, 11, 15)
    kind = r.pick("kind", ("cup", "hatch", "fried", "cup"))
    if kind == "fried":
        rx, ry = 15.6 * a.kx, 13.6 * a.ky
        u, v = cv._xs - a.x, cv._ys - a.y
        ang = np.arctan2(v / ry, u / rx) + r.real("spin", 0, 6)
        wob = 0.9 + 0.07 * np.sin(3 * ang) + 0.05 * np.sin(5 * ang + 0.3 * r.wave(1))
        cv.shape((u / rx) ** 2 + (v / ry) ** 2 <= wob**2, 0, 1)
        yolk = a.ell(0, a.y, 8 * a.kx, 7.4 * a.ky)
        cv.shape(yolk, 0, 1)
        a.room, y = 8 * a.kx, a.y
    else:
        rx, ry = 8.6 * a.kx + 0.4, 12 * a.ky
        y = 30 - ry if kind == "hatch" else 26 - ry
        shell = a.ell(0, y, rx, ry) & (cv._ys >= y) | a.ell(0, y, rx, ry * 1.08) & (cv._ys < y)
        cv.shape(shell, 0, 1)
        a.room = rx
        zig = np.abs((cv._xs - a.x + 0.5) % 4 - 2)
        if kind == "cup":
            bowl = a.ell(0, y + ry * 0.35, rx + 1.6, ry * 0.78) & (cv._ys > y + ry * 0.5)
            foot = a.wedge(0, 25, 1.6, 30, 5.4)
            cv.shape(foot | bowl, int(r.chance("cup", 0.6)), 1)
            if r.chance("spots", 0.5):
                for i in range(5):
                    a.put("#", r.real(f"u{i}", -5, 5), _near(y - ry * 0.8 + i))
        else:
            gape = 1 + _near(2 * f.open + abs(r.wave(0.6)))
            crack = _near(y - ry * 0.42)
            lid = shell & (cv._ys < crack + zig - 1)
            under = shell & (cv._ys >= crack + zig - 1)
            cv.px[shell] = 0
            cv.shape(under, 0, 1)
            up = np.roll(lid, (-gape, r.side("tip") * (gape > 1)), (0, 1))
            cv.px[up | np.roll(up, 1, 0)] = 0
            cv.shape(up, int(r.chance("dark lid", 0.3)), 1)
        a.lean()
        y += 1 if kind == "hatch" else -2
    a.eyes(y - 1, a.room * 0.45, ("bead", "tall", "shiny", "white"))
    a.mouth(y + 4 * a.ky, 3.2, ("plain", "tongue", "tooth"), 4)


@character("cactus")
def _cactus(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    rx = r.real("wide", 6.6, 8.6) * a.kx
    top = 4.0 + (1 - a.ky) * 24
    ball = r.chance("ball", 0.35)
    if ball:
        rx = 10.5 * a.kx
        top += 5
    potty = 23
    dark = int(r.chance("dark", 0.25))
    if not ball:
        for s in (-1, 1):
            if not r.chance(f"arm{s}", 0.85):
                continue
            y = 17 + r.whole(f"low{s}", -2, 2) + (1 - a.ky) * 10
            lift = r.whole(f"up{s}", 4, 7) * (1 if f.curve > -0.4 else -0.5) + r.wave(0.8, 0.2 * s)
            m = a.slab(s * (rx + 1.5), y, 3.4, 1.9, 3)
            m |= a.slab(s * (rx + 3.4), y - lift / 2, 1.9, abs(lift) / 2 + 1.9, 3)
            cv.shape(m, dark, 1)
    m = a.slab(0, (top + potty + 4) / 2, rx, (potty + 4 - top) / 2, 2.6)
    cv.shape(m, dark, 1)
    rim = cv._ys < potty - 1
    for i in range(16):
        yy, d = r.whole(f"sy{i}", 6, 22), r.pick(f"sd{i}", (-1, 1))
        row = np.nonzero(m[yy] & rim[yy])[0]
        if len(row) and i < 11:
            x = row[0] - 1 if d < 0 else row[-1] + 1
            near = cv.px[yy - 3 : yy + 3, max(x - 2 * (d < 0), 0) : x + 1 + 2 * (d > 0)]
            if not near.any():
                cv.set(x, yy)
                cv.set(x + d, yy - 1)
    flower = r.pick("flower", ("bud", "daisy", "none", "daisy"))
    if flower == "daisy":
        a.put("  ##  \n#.##.#\n##..##\n##..##\n#.##.#\n  ##  ", 0, _near(top) - 3)
    elif flower == "bud":
        a.put("#  #\n####\n ## ", 0, _near(top) - 2)
    pot = a.wedge(0, potty, 7.6, 30, 5.6)
    lip = a.slab(0, potty, 8.8, 1.8, 6)
    look = r.pick("pot", ("dark", "plain", "zig"))
    cv.shape(pot, int(look == "dark"), 1)
    if look == "zig":
        cv.px[pot & (np.abs(cv._ys - 27.5 - np.abs((cv._xs - a.x - 0.5) % 4 - 2)) < 0.9)] = 1
    cv.shape(lip, 0, 1)
    a.lean()
    y = (top + potty) / 2
    a.room, a.roof, a.floor = rx, top + 2, potty - 3
    a.eyes(y - 1, rx * 0.46, ("bead", "tall", "shiny"))
    a.mouth(y + 3.6, 3.2, ("plain", "tooth", "tongue"), 4)


# -- the garden and the sky ---------------------------------------------------------


@character("mushroom")
def _mushroom(cv, f, r):
    a = Act(cv, f, r, 14, 14)
    cap, stem = r.real("cap", 11.5, 14) * a.kx, r.real("stem", 7, 8.6) * a.kx
    tall = r.whole("tall", 9, 13) * a.ky
    brim = 14.0 + _near((1 - a.ky) * 24)
    dark = int(r.chance("dark", 0.6))
    cv.shape(a.slab(0, (brim + 30) / 2, stem, (30 - brim) / 2 + 0.4, 3.4), 0, 1)
    if r.chance("grass", 0.6):
        a.both("  #  #\n# # #\n######", stem + 1.5, 28)
    shape = r.pick("shape", ("dome", "point", "flat"))
    if shape == "dome":
        m = a.ell(0, brim, cap, tall + 1) & (cv._ys <= brim)
    elif shape == "point":
        t = np.clip((cv._ys - brim + tall + 1) / (tall + 1), 0, 1)
        m = (
            (np.abs(cv._xs - a.x) <= 0.6 + cap * t**1.4)
            & (cv._ys >= brim - tall)
            & (cv._ys <= brim)
        )
    else:
        m = a.slab(0, brim - tall * 0.35, cap, tall * 0.42, 2.6)
    m |= a.slab(0, brim, cap, 1.6, 3)
    cv.shape(m, dark, 1)
    inside = m & ~space._boundary(m)
    size = r.real("spot", 1.6, 2.6)
    for i, (u, v) in enumerate(((0.1, 0.62), (-0.55, 0.3), (0.62, 0.25), (-0.4, 0.8), (0.4, 0.95))):
        spot = a.ell(u * cap * r.pick("way", (-1, 1)), brim - v * tall, size, size * 0.8 + 0.2)
        if i < 3 or shape == "dome":
            cv.px[spot & inside] = 1 - dark
    a.lean()
    a.room, a.roof, a.floor = stem, brim + 2.5, 28
    y = (brim + 30) / 2
    a.eyes(y - 1, stem * 0.46, ("bead", "bead", "tall", "shiny"))
    a.mouth(y + 4, 3, ("plain", "tongue", "tooth"), 4)


@character("pumpkin")
def _pumpkin(cv, f, r):
    a = Act(cv, f, r, 14, 13)
    rx, ry = 14 * a.kx, r.real("tall", 9.5, 11.5) * a.ky
    y = 30 - ry
    dark = int(r.chance("dark", 0.55))
    s = r.side("stem")
    top = _near(y - ry)
    a.put(r.pick("stalk", ("  ###\n ###\n ###\n####", "####\n ####\n  ##\n  ##", "##\n##\n##\n##")),
          s, top - 3, s)  # fmt: skip
    lobes = [a.ell(d * rx * 0.52, y, rx * 0.48, ry * 0.94) for d in (-1, 1)]
    mid = a.ell(0, y, rx * 0.56, ry)
    for m in lobes:
        cv.shape(m, dark, 1)
    cv.shape(mid, dark, 1)
    whole = mid | lobes[0] | lobes[1]
    rib = space._boundary(mid)
    keep = a.ell(0, y + 0.5, rx, ry * 0.72)
    cv.px[rib & whole] = 1 - dark
    cv.px[keep & rib] = dark
    cv.shape(whole, None, 1)
    a.lean()
    a.room, a.roof, a.floor = rx - 1, y - ry + 2, y + ry - 1.5
    carved = r.chance("carved", 0.6)
    if not carved:
        a.eyes(y - 2, rx * 0.36, ("bead", "tall", "white", "shiny"))
    else:
        for d, o, t in ((-1, f.open_l, f.tilt_l), (1, f.open_r, f.tilt_r)):
            ey = y - 2.5 + a.fy + d * f.tilt
            ex = a.mid(ey) + d * (math.floor(rx * 0.38) + 0.5) + _near(f.gaze_x)
            h = 1 + 4.6 * o
            u = cv._xs - ex
            low = _near(ey + 2)
            tri = (
                (cv._ys <= low)
                & (cv._ys > low - h)
                & (np.abs(u) <= 0.7 + (cv._ys - low + h) * 0.62)
            )
            tri &= cv._ys >= low - h + 1.3 * t * (1 - d * u)
            cv.px[tri] = 1 - dark
        cv.art(_near(a.mid(y) - 0.5), _near(y + 1.5 + a.fy), "##" if not dark else "..")
    a.mouth(y + ry * 0.45, 6.5, ("fangs", "tooth", "plain"), 5)


@character("sun")
def _sun(cv, f, r):
    a = Act(cv, f, r, 13, 13)
    n, kind = r.pick("rays", (8, 10, 12)), r.pick("kind", ("spike", "line", "dash", "wavy"))
    rad = r.real("size", 8.4, 9.6) * min(a.kx, a.ky)
    spin = (r.beat if r.chance("spin", 0.5) else 0.0) / n
    long = (4.6 + 1.6 * f.curve) * min(a.kx, a.ky)
    dark = int(r.chance("dark", 0.2))
    for i in range(n):
        t = 2 * math.pi * (i / n + spin + 0.25)
        far = rad + 1.5 + long * (0.7 if i % 2 and n > 8 else 1) + r.wave(0.7, i / 2)
        c, s = math.cos(t), math.sin(t)
        if kind == "spike":
            half = 0.8 * math.pi / n
            pts = [
                (a.x + rad * math.cos(t + d), a.y + rad * math.sin(t + d)) for d in (-half, half)
            ]
            cv.poly([*pts, (a.x + far * c, a.y + far * s)], i % 2 if n > 8 else 0, 1)
        elif kind == "wavy":
            bow = [(a.x + (rad + (far - rad) * q) * math.cos(t + 0.16 * math.sin(6 * q)),
                    a.y + (rad + (far - rad) * q) * math.sin(t + 0.16 * math.sin(6 * q)))
                   for q in (0, 0.3, 0.6, 1)]  # fmt: skip
            cv.line(bow, 1, 2)
        else:
            near = rad + (2.4 if kind == "dash" else 1)
            cv.line([(a.x + near * c, a.y + near * s), (a.x + far * c, a.y + far * s)], 1,
                    1 + (kind == "dash"))  # fmt: skip
    cv.shape(a.ell(0, a.y, rad, rad), dark, 1)
    a.room, a.floor = rad, a.y + rad - 1.5
    a.eyes(a.y - 1.5, rad * 0.46, ("bead", "tall", "shiny", "white"))
    a.mouth(a.y + 3.6, 3.6, ("plain", "tongue", "tooth"), 4)


@character("moon")
def _moon(cv, f, r):
    a = Act(cv, f, r, 13, 14)
    s = r.side()
    rad = 13.4 * a.kx
    full = r.chance("full", 0.35)
    night = r.chance("night", 0.45)
    if night:
        cv.px[:] = 1
    disc = a.ell(0, a.y, rad, rad)
    if not full:
        bite = r.real("bite", 0.8, 0.92)
        disc &= ~a.ell(s * rad * bite, a.y - 1.5, rad * 0.78, rad * 0.86)
    cv.shape(disc, 0, 0 if night else 1)
    ink = "." if night else "#"
    stars = r.pick("stars", (" # \n###\n # ", "#", "  #  \n  #  \n## ##\n  #  \n  #  "))
    for i in range(r.whole("n stars", 2, 4)):
        x, y = (_near(a.x + s * r.whole(f"stx{i}", 3, 13)), 3 + 7 * i) if not full else (
            r.pick(f"stx{i}", (1, 28)), 2 + 8 * i)  # fmt: skip
        spot = cv.px[max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4]
        if spot.size and spot.mean() == int(night):
            big = (r.beat * 2 + i * 0.5) % 1 < 0.7
            cv.art(x, y, (stars if big else "#").replace("#", ink), anchor="centre")
    if full:
        for i, (u, v, q) in enumerate(((-0.55, -0.6, 2.4), (0.7, 0.3, 1.8), (-0.6, 0.62, 1.8))):
            pit = a.ell(u * rad * s, a.y + v * rad, q, q * 0.8)
            cv.shade(pit & disc, 0.5)
        a.room, y, gap = rad - 1, a.y - 1, rad * 0.36
    else:
        if r.chance("cap", 0.4):
            x, y = a.x - s * rad * 0.35, a.y - rad * 0.62
            sway = _near(r.wave(1))
            cv.poly([(x - s * 6, y + 2), (x + s * 5, y - 2), (x + s * 9, y + 4 + sway),
                     (x - s * 1, y - 7)], 0 if night else 1, 0 if night else 1)  # fmt: skip
            cv.disc(x + s * 9, y + 5 + sway, 1.6, 0 if night else 1)
        a.x -= s * (_near(rad * 0.46))
        a.room, y, gap = 6.5, a.y + 1, 2.8
        a.fx = _near(a.fx / 2)
    a.eyes(y, gap, ("bead", "bead", "tall") if not full else ("bead", "tall", "shiny", "white"))
    a.mouth(y + 5, 3.6 if full else 2.4, ("plain", "tooth"), 4)


@character("cloud")
def _cloud(cv, f, r):
    a = Act(cv, f, r, 15, 11)
    kx, y = a.kx, 14.0 + _near(3 * f.at_y)
    dark = int(f.curve < -0.3 and f.tilt_l + f.tilt_r > 0.6)
    puff = r.wave(0.5)
    m = a.slab(0, y + 3.5, 14.4 * kx, 5.4, 2.6)
    for i, (u, v, q) in enumerate(((-7, -1.5, 5.4), (0.5, -4.5, 7), (8, -0.5, 5))):
        q = q * r.real(f"puff{i}", 0.85, 1.08) + (puff if i == 1 else 0)
        m |= a.ell(u * kx * r.side(), y + v, q * kx, q * 0.95)
    storm = f.tilt_l + f.tilt_r > 0.8
    if f.curve < -0.25 and not storm:
        for i in range(5):
            top = _near(y + 9 + ((r.beat + i * 0.37) % 1) * 9)
            cv.art(_near(a.x + (i - 2) * 5.4 * kx), top, " #\n #\n#" if i % 2 else "#\n#\n#")
    elif storm:
        a.put("   ####\n  ####\n ####\n#######\n   ###\n  ##\n #", r.pick("bolt", (-4, 3)),
              _near(y + 9) + (r.beat > 0.5))  # fmt: skip
    cv.px[np.roll(m, 1, 0) | m] = 0
    cv.shape(m, dark, 1)
    if not dark and r.chance("shade", 0.4):
        cv.shade(m & ~space._boundary(m) & (cv._ys > y + 6), 0.5)
    a.lean(y + 9)
    a.room, a.floor = 11 * kx, y + 7.6
    a.eyes(y - 0.5, 4.6 * kx, ("bead", "tall", "shiny", "white"))
    a.mouth(y + 4, 3.6, ("plain", "tongue", "tooth"), 4)


@character("snowman")
def _snowman(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    s = r.side()
    rad = r.real("head", 8.6, 9.6) * a.kx
    y = 14.5
    cv.shape(a.ell(0, 31, 11 * a.kx + 0.5, 10.4), 0, 1)
    for d in (-1, 1):
        lift = _near(3 * f.curve + r.wave(1.5) * (d == s))
        x0, x1 = a.x + d * 8 * a.kx, a.x + d * (8 * a.kx + 5)
        cv.line([(x0, 26), (x1, 23 - lift)])
        cv.line([(x1 - d * 2, _near(24 - lift * 0.7)), (x1 - d * 2, 21 - lift)])
        cv.line([(x1 - d * 1, 23 - lift), (x1 + d * 1, 25 - lift)])
    a.put("##\n##\n\n##\n##", 0, 27)
    cv.shape(a.ell(0, y, rad, rad * 0.94), 0, 1)
    if r.chance("scarf", 0.6):
        yy = _near(y + rad * 0.94)
        wool = a.slab(0, yy, rad * 0.8, 1.7, 4)
        plain = r.chance("wool")
        cv.shape(wool, int(plain), 1)
        a.put(
            "###\n###\n###\n# #" if plain else "####\n#..#\n####\n#..#\n# ##", rad * 0.5, yy + 1, s
        )
    top = _near(y - rad * 0.94)
    hat = r.pick("hat", ("top", "bucket", "muffs", "top"))
    if hat == "top":
        lift = _near(abs(r.wave(1))) if f.open > 0.5 else 0
        a.put("  ########\n  ########\n  ########\n  ########\n############", 0,
              top - 3 - lift)  # fmt: skip
    elif hat == "bucket":
        a.put(
            "  ########\n  #......#\n #........#\n #........#\n #........#\n############",
            0,
            top - 4,
        )
    else:
        cv.arc(a.x, y, rad + 1, rad * 0.94 + 1, 180, 360)
        for d in (-1, 1):
            cv.shape(a.ell(d * rad, y, 2.6, 3.4), 1, 1)
    a.lean()
    a.room, a.roof, a.floor = rad, top + 3, y + rad - 1.5
    a.eyes(y - 1.5, rad * 0.5, ("bead", "bead", "shiny"))
    ny = _near(y + 2 + a.fy)
    x = _near(a.mid(ny) - 0.5)
    look = 1 if a.fx > 0 or (a.fx == 0 and s > 0) else -1
    cv.art(x if look > 0 else x - 3, ny - 1, "##\n#####\n##", flip=look < 0)
    a.mouth(y + 5.4, 3, ("plain", "tooth"), 2.5)


# -- spooks -------------------------------------------------------------------------


@character("ghost")
def _ghost(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    rx = r.real("wide", 8.5, 10.5) * a.kx
    bob = _near(r.wave(1))
    top = 2.0 + _near((1 - a.ky) * 16) + bob
    hem = r.pick("hem", ("wave", "zig", "tail"))
    crown = a.ell(0, top + rx, rx, rx) & (cv._ys <= top + rx)
    flare = np.clip((cv._ys - top - rx) / 14, 0, 1) * r.real("flare", 0, 2.4)
    low = np.full((32, 32), 28.0 + bob)
    if hem == "wave":
        low += 1.6 * np.sin((cv._xs - a.x) * 2 * math.pi / 6.5 + 2 * math.pi * r.beat)
    elif hem == "zig":
        low += np.abs((cv._xs - a.x + 100.5) % 6 - 3) - 2
    body = (np.abs(cv._xs - a.x) <= rx + flare) & (cv._ys > top + rx) & (cv._ys <= low)
    if hem == "tail":
        s = r.side("tail")
        t = np.clip((cv._ys - top - rx - 3) / (28 - top - rx), 0, 1)
        mid = a.x + s * (6 * t**2 + r.wave(1.2) * t)
        body = (np.abs(cv._xs - mid) <= rx * (1 - t) ** 0.7) & (t < 1) & (cv._ys > top + rx)
    dark = int(r.chance("dark", 0.3))
    y = top + rx + 1
    arms = r.pick("arms", ("up", "down", "none"))
    m = crown | body
    for d in (-1, 1):
        if arms != "none":
            up = 3 + 2 * f.curve + r.wave(1, 0.3 * d) if arms == "up" else -2
            m |= a.slab(d * (rx + 1), y + 5 - up, 3.0, 2.0, 2.4)
    cv.shape(m, dark, 1)
    if not dark and r.chance("shadow", 0.35):
        s = r.side("shadow")
        inner = body & ~space._boundary(m)
        cv.shade(inner & ((cv._xs - a.x) * s > rx * 0.45) & (cv._ys > y + 5), 0.5)
    a.lean()
    a.room = rx
    a.eyes(y - 1, rx * 0.42, ("tall", "tall", "bead", "white", "shiny"))
    a.mouth(y + 5.4, 3, ("plain", "tongue", "plain"), 6)


@character("alien")
def _alien(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    ship = r.chance("ship", 0.45)
    dark = int(r.chance("dark", 0.2))
    rx, ry = (8.6 * a.kx, 9.4) if ship else (11 * a.kx, 11.4 * a.ky)
    y = 13.0 + (_near(r.wave(1)) if ship else 1)
    v = np.clip((cv._ys - y) / ry, -1, 1)
    head = np.abs(cv._xs - a.x) <= rx * np.sqrt(np.clip(1 - v * v, 0, 1)) * (
        1 - 0.42 * np.clip(v, 0, 1)
    )
    head &= np.abs(cv._ys - y) <= ry
    feel = r.pick("feelers", ("two", "none", "one"))
    top = _near(y - ry)
    if feel == "two":
        for d in (-1, 1):
            tip = (a.x + d * (6 + r.wave(0.8)), top - 2 + 2 * _droop(f))
            cv.line([(a.x + d * 3, top + 2), tip])
            cv.disc(*tip, 1.5)
    elif feel == "one":
        a.put("####\n#..#\n#..#\n ##\n ##", 0, top - 4)
    if not ship:
        cv.shape(a.slab(0, 30, 5.4 * a.kx, 6, 3), 1 - dark, 1)
    cv.shape(head, dark, 1)
    if ship:
        glass = cv.ellipse_mask(a.x, 22, 11 * a.kx, 21) & (cv._ys < 22)
        if feel == "none":
            cv.px[space._boundary(glass)] = 1
        hull = a.ell(0, y + ry + 1, 14.4 * a.kx, 4.4)
        cv.shape(hull, int(r.chance("hull")), 1)
        blink = int(r.beat * 3)
        for k in range(-2, 3):
            lamp = "##\n##" if (k + blink) % 3 else ".."
            spot = a.dark(a.x + 5 * k * a.kx, y + ry + 1)
            a.put(lamp.replace("#", "." if spot else "#"), 5 * k * a.kx, _near(y + ry + 1))
        if r.chance("beam", 0.5):
            beam = a.wedge(0, _near(y + ry + 6), 5, 31, 9)
            cv.shade(beam & (cv._ys > y + ry + 5), 0.25)
    a.lean()
    a.floor = y + ry - 2 - 2 * ship
    ey = _near(y - 1 + a.fy)
    many = r.chance("three", 0.25)
    for d, o, t in ((-1, f.open_l, f.tilt_l), (1, f.open_r, f.tilt_r)):
        ex = a.mid(ey) + d * math.floor(rx * 0.5) + _near(0.7 * f.gaze_x)
        u, v = (cv._xs - ex) * d, cv._ys - ey
        slant = v + u * (0.55 + 0.3 * t)
        h = 0.4 + 3.4 * o
        eye = ((u - 0.2 * slant) / (rx * 0.4)) ** 2 + (slant / h) ** 2 <= 1
        ink = 1 - dark
        if o < 0.15:
            a.bend(ex, 2, lambda q, d=d: ey - f.closed_curve * 1.4 * (1 - q * q) - d * q, ink)
            continue
        cv.px[eye] = ink
        if o > 0.4 and r.chance("glint", 0.8):
            cv.art(_near(ex + f.gaze_x) - 1, _near(ey - 1 + f.gaze_y), "##" if dark else "..")
    if many:
        a.eye(
            a.mid(y),
            _near(y - ry * 0.62 + a.fy),
            4,
            3,
            max(f.open_l, f.open_r),
            1,
            "bead",
            1 - dark,
        )
    a.mouth(y + ry * (0.5 if ship else 0.62), 2.4, ("plain", "tongue"), 3)


@character("one_eye")
def _one_eye(cv, f, r):
    a = Act(cv, f, r, 12, 14)
    dark = int(r.chance("dark", 0.45))
    rx, ry = 11 * a.kx, 11 * a.ky
    y = a.y + 1.5
    shape = r.pick("shape", ("pear", "blob"))
    foot = r.pick("feet", ("feet", "tentacles", "none"))
    if foot == "feet":
        for d in (-1, 1):
            cv.shape(a.slab(d * 5, y + ry + 1, 3.4, 2, 3), dark, 1)
    elif foot == "tentacles":
        for i, d in enumerate((-8, -3, 3, 8)):
            x, sway = a.x + d * a.kx, r.wave(1.4, i / 4)
            cv.line([(x, y + ry * 0.6), (x, y + ry + 1), (x + sway, y + ry + 3)], thick=2)
    horn = r.pick("horn", ("stalk", "tuft", "none"))
    top = _near(y - ry)
    if horn == "tuft":
        a.put("#   #  #\n # # #\n  ####\n  ###", 0, top - 3)
    elif horn == "stalk":
        a.both("###\n###\n #\n#\n#", 4, top - 3)
    if shape == "pear":
        m = a.ell(0, y + ry * 0.4, rx, ry * 0.62) | a.ell(0, y - ry * 0.2, rx * 0.84, ry * 0.8)
    else:
        m = a.slab(0, y, rx * 0.94, ry, 3)
    cv.shape(m, dark, 1)
    if not dark and r.chance("fur", 0.4):
        for i in range(7):
            u, v = r.whole(f"u{i}", -9, 9) * a.kx, r.whole(f"v{i}", 1, 8) * a.ky
            if abs(u) > 6 * a.kx:
                a.put("##", u * 0.8, _near(y + v))
    a.lean()
    o, tilt = (f.open_l + f.open_r) / 2, f.tilt_l - f.tilt_r
    ey = _near(y - ry * 0.26 + a.fy)
    x, rad = a.mid(ey), r.real("eye", 5.2, 6.4) * min(a.kx, a.ky)
    cv.px[cv.ellipse_mask(x, ey, rad + 1, rad + 1)] = 0 if dark else cv.px[_near(y), _near(x)]
    a.ball(x, ey, rad, o, 1, tilt * 0.5, r.real("pupil", 2.0, 3.0))
    up, mad = (f.raise_l + f.raise_r) / 2, (f.tilt_l + f.tilt_r) / 2
    if abs(up) + abs(mad) > 0.3 or r.chance("brow", 0.3):
        a.bend(x, 4.5, lambda t: max(ey - rad - 1.6 - 1.4 * up, top + 1)
               + 1.6 * mad * (0.5 - abs(t)), 1 - dark, 2)  # fmt: skip
    a.floor = y + ry - 1.5
    a.mouth(y + ry * 0.58, 4.4, ("plain", "tooth", "fangs", "tongue"), 4)


@character("furry_monster")
def _furry(cv, f, r):
    a = Act(cv, f, r, 14, 14)
    dark = int(r.chance("dark", 0.45))
    rx, ry = 11.5 * a.kx, 11.5 * a.ky
    y = 28 - ry
    for d in (-1, 1):
        a.put("####\n####\n######" if not dark else " ####\n#....#\n######", 5 * a.kx, 28, d)
    horn = r.pick("horn", ("curl", "point", "ears", "none"))
    top = _near(y - ry)
    if horn == "curl":
        a.both("  ##\n   ##\n   ##\n  ###\n####\n###", rx * 0.62, top - 1)
    elif horn == "point":
        a.both("  #\n #.#\n #.#\n#..#\n#..#\n#..#", rx * 0.56, top - 2)
    elif horn == "ears":
        for d in (-1, 1):
            cv.shape(a.ell(d * rx * 0.72, y - ry * 0.7 + 2 * _droop(f), 3.6, 3.6), 1 - dark, 1)
    ang = np.arctan2(cv._ys - y, cv._xs - a.x)
    n, shag = r.pick("n", (14, 18, 22)), r.real("shag", 0.08, 0.17)
    saw = np.abs(((ang / (2 * math.pi) * n + 0.12 * r.wave(1)) % 1) * 2 - 1)
    rad = ((cv._xs - a.x) / rx) ** 2 + ((cv._ys - y) / ry) ** 2
    m = np.sqrt(rad) <= 0.94 + shag * (saw - 0.5) * 2
    cv.shape(m, dark, 1)
    ink = "." if dark else "#"
    for i, (u, v) in enumerate(((-7, 5), (7, 5), (-8, 0), (8, 0), (0, 9), (-4, 8.5), (4, 8.5))):
        if r.chance(f"hair{i}", 0.7):
            a.put("#\n #".replace("#", ink), u * a.kx, _near(y + v * a.ky), 1 if u > 0 else -1)
    a.lean()
    a.room, a.roof, a.floor = rx - 1, y - ry + 2, y + ry - 3
    if r.chance("big eyes", 0.6):
        ey = _near(y - 3 + a.fy)
        size = r.pick("eye", (3.6, 4.4))
        for d, o, t in ((-1, f.open_l, f.tilt_l), (1, f.open_r, f.tilt_r)):
            a.ball(a.mid(ey) + d * (math.floor(size) + 0.5 * (size < 4) + 0.5 * (size > 4)),
                   ey, size, o, d, t, 1.6)  # fmt: skip
    else:
        a.eyes(y - 3, rx * 0.4, ("bead", "shiny", "white"))
    a.mouth(y + 4 * a.ky, 5.6, ("fangs", "tooth", "fangs", "tongue"), 5)


# -- things on the shelf ------------------------------------------------------------


@character("book")
def _book(cv, f, r):
    a = Act(cv, f, r, 12, 15)
    s = r.side()
    rx, top, low = 10 * a.kx, 4.0 + _near((1 - a.ky) * 30), 27.0
    dark = int(r.chance("dark", 0.45))
    x0, x1 = a.x - rx, a.x + rx
    for d in (-1, 1):
        cv.line([(a.x + d * 4, low), (a.x + d * 4, 30), (a.x + d * 6, 30)])
        lift = _near(3 * f.curve + r.wave(1, d * 0.25))
        cv.line([(a.x + d * rx, 18), (a.x + d * (rx + 3), 21 - lift)], thick=2)
    dx = s * 3
    cv.box(x0 + dx, top - 3, x1 + dx, low - 3, 0, 1)
    cv.poly([(x0, top), (x1, top), (x1 + dx, top - 3), (x0 + dx, top - 3)], 0, 1)
    edge = x1 if s > 0 else x0
    cv.poly([(edge, top), (edge + dx, top - 3), (edge + dx, low - 3), (edge, low)], 0, 1)
    for k in (1, 2):
        cv.line([(edge + s * k, top + 2 - k), (edge + s * k, low - 1 - k)], k % 2 ^ 1)
    if r.chance("ribbon", 0.5):
        cv.art(
            _near(a.x - s * 3), _near(low), "##\n##\n##\n##" if r.beat < 0.5 else "##\n##\n##\n# "
        )
    cv.box(x0, top, x1, low, dark, 1)
    ink = 1 - dark
    spine = x0 + 2 if s > 0 else x1 - 2
    cv.line([(spine, top + 1), (spine, low - 1)], ink)
    trim = r.pick("trim", ("corners", "title", "frame"))
    face_x = a.x + s
    if trim == "title":
        cv.box(face_x - 5, top + 2, face_x + 5, top + 4, ink, ink)
    elif trim == "corners":
        c = "###\n##\n#".replace("#", "." if dark else "#")
        cv.art(_near(edge - 3 if s > 0 else edge + 1), _near(top) + 1, c, flip=s > 0)
    else:
        lo, hi = sorted((spine + 2 * s, edge - 2 * s))
        cv.box(lo, top + 2, hi, low - 2, None, ink)
    a.lean()
    a.x += s
    y = (top + low) / 2
    a.room, a.roof, a.floor = rx - 2, top + 4, low - 3
    a.eyes(y - 0.5, rx * 0.4, ("bead", "tall", "white", "shiny"))
    a.mouth(y + 5, 3.6, ("plain", "tooth", "tongue"), 4)


@character("alarm_clock")
def _clock(cv, f, r):
    a = Act(cv, f, r, 13, 15)
    rad = 11.4 * a.kx
    ringing = f.open > 0.5
    shake = (1 if r.beat % 0.5 < 0.25 else -1) if ringing else 0
    a.x += shake
    y = 17.5
    for d in (-1, 1):
        cv.line([(a.x + d * rad * 0.6, y + rad * 0.7), (a.x + d * (rad * 0.6 + 3), 30)], thick=2)
        bell = cv.ellipse_mask(a.x + d * rad * 0.66, y - rad * 0.92, 4.8, 4.4)
        bell &= (cv._ys - y + rad * 0.86) - d * (cv._xs - a.x - d * rad * 0.66) * 0.7 < 1.6
        cv.shape(bell, 0, 1)
        if r.chance("brass", 0.5):
            cv.shade(bell & ~space._boundary(bell), 0.5)
        if ringing:
            x = a.x + d * (rad * 0.66 + 6)
            cv.line([(x, 4), (x + d * 1, 7)])
    a.put(r.pick("knob", ("####\n ##\n ##\n ##", " ##\n#..#\n#..#\n ##\n ##", "##\n##\n##\n##")),
          shake, _near(y - rad - 4))  # fmt: skip
    cv.shape(a.ell(0, y, rad, rad), 1, 1)
    thick = r.pick("rim", (1.1, 2.0))
    dark = int(r.chance("dark", 0.2) and thick < 2)
    face = a.ell(0, y, rad - thick, rad - thick)
    cv.px[face] = 0
    if dark:
        cv.px[a.ell(0, y, rad - thick - 1, rad - thick - 1)] = 1
    marks = r.pick("marks", (4, 12))
    for i in range(marks):
        t = 2 * math.pi * i / marks
        q = rad - thick - 1.7
        cv.set(_near(a.x + q * math.cos(t)), _near(y + q * math.sin(t)), 1 - dark)
    a.lean()
    if r.chance("hands", 0.45):
        hand = "#\n#\n###" if r.chance("three") else "  #\n #\n##"
        hand = hand.replace("#", ".") if dark else hand
        a.put(hand, a.fx + a.dx(y) + 1, _near(y - 1 + a.fy))
    a.room, a.floor = rad - 3, y + rad - 4
    a.eyes(y - 2, rad * 0.38, ("bead", "bead", "tall", "shiny"))
    a.mouth(y + 4.6 * a.ky, 3.4, ("plain", "tongue", "tooth"), 3.5)


@character("envelope")
def _envelope(cv, f, r):
    a = Act(cv, f, r, 15, 11)
    kx = a.kx
    rx, y = 13.6 * kx, a.y + 2 + _near(r.wave(0.8))
    ry = r.real("tall", 8.4, 9.6) * a.ky
    kind = r.pick("kind", ("sealed", "open", "wings", "open"))
    top, low = _near(y - ry), _near(y + ry)
    x0, x1 = a.x - rx, a.x + rx
    if kind == "wings":
        rx, x0, x1 = rx - 4, x0 + 4, x1 - 4
        up = r.beat < 0.5
        wing = (
            "   ###\n  #..#\n #...#\n#..##\n#..#\n###"
            if up
            else "###\n#..##\n#...#\n ##..#\n   ###"
        )
        a.both(wing, rx + 2.5, top - 1 if up else top + 4)
    if kind == "open":
        tip = max(top - 8, 0)
        cv.poly(
            [(x0, top), (a.x - 0.5, tip), (a.x + 0.5, tip), (x1, top)], int(r.chance("flap")), 1
        )
        up = _near(1.5 * f.open + abs(r.wave(1)))
        x = rx * 0.66
        cv.box(a.x - x, top - 4 - up, a.x + x, top + 4, 0, 1)
        note = r.pick(
            "note", (" ## ##\n#######\n#######\n #####\n  ###", "########\n\n########", "##\n##")
        )
        a.put(note, 0, top - 2 - up)
    cv.box(x0, top, x1, low, 0, 1)
    if kind != "open":
        dip = top + ry * r.real("dip", 0.28, 0.38)
        cv.line([(x0, top), (a.x - 0.5, dip)])
        cv.line([(x1, top), (a.x + 0.5, dip)])
    reach = max(2, _near(r.whole("fold", 2, 4) * kx))
    for d in (-1, 1):
        cv.line([(a.x + d * rx, low), (a.x + d * (rx - reach), low - reach)])
    if r.chance("stripes", 0.35):
        rim = cv.mask(lambda u, v: (np.abs(u - a.x) <= rx) & (np.abs(v - low + 0.5) < 1.1))
        cv.px[rim & (np.floor((cv._xs + cv._ys) / 2) % 2 == 0)] = 1
    a.lean(low)
    a.room, a.floor = rx - 2, low - 2
    drop = 2 if kind != "open" else 0
    before = cv.px.copy()
    gap = rx * (0.46 if kind != "open" else 0.36)
    a.eyes(y - 1.5 + drop, gap, ("bead", "tall", "shiny"), brows=kind == "open")
    a.mouth(y + 3.4 + drop * 0.6, 3.6, ("plain", "tongue", "tooth"), 4)
    inside = (cv._ys > top + 1.5) & (cv._ys < low - 1.5) & (np.abs(cv._xs - a.x) < rx - 2.5)
    _halo(cv, before, inside)


def _halo(cv, before, where):
    """A pixel of paper round what was drawn since `before`, so that fold lines stand off."""
    new = cv.px != before
    near = new.copy()
    near[1:] |= new[:-1]
    near[:-1] |= new[1:]
    near[:, 1:] |= new[:, :-1]
    near[:, :-1] |= new[:, 1:]
    cv.px[(before == 1) & near & ~new & where] = 0


@character("night_house")
def _house(cv, f, r):
    a = Act(cv, f, r, 14, 15)
    night = r.chance("night", 0.5)
    s = r.side("chimney")
    rx, eaves = r.real("wide", 9.5, 11) * a.kx, 14.0
    if night:
        cv.px[:] = 1
        for i in range(6):
            cv.set(
                r.whole(f"x{i}", 0, 31), r.whole(f"y{i}", 0, 13), int((r.beat + i / 6) % 1 > 0.85)
            )
        if r.chance("crescent", 0.6):
            cv.art(1 if s > 0 else 26, 1, " ...\n..\n..\n..  .\n ....", clear=0)
    cv.px[30:] = 1
    x = a.x + s * rx * 0.62
    cv.box(x - 1.5, 5, x + 1.5, 12, int(not night), int(not night))
    for i in range(2):
        rise = (r.beat + i / 2) % 1
        cv.oval(x + s * 3 * rise, 4 - 5 * rise, 1 + rise, 1 + rise, 0, int(not night) or None)
    wall = a.slab(0, (eaves + 30) / 2, rx, (30 - eaves) / 2 + 0.4, 12)
    cv.shape(wall, 0, 0 if night else 1)
    peak = r.pick("peak", (3, 5))
    roof = a.wedge(0, peak, r.pick("ridge", (0.6, 5)), eaves, rx + 2.6)
    cv.px[roof] = int(not night)
    if night:
        cv.shade(roof, 0.5)
        cv.shape(roof, None, 0)
    elif r.chance("thatch", 0.4):
        cv.shade(roof & ~space._boundary(roof), 0.5)
    a.put(" ## \n#..#\n#..#\n ## " if night else " .. \n.##.\n.##.\n .. ", 0, 8)
    a.fx, a.fy = _near(a.fx / 2), _near(a.fy / 2)
    ey, gap = 19 + a.fy, math.floor(rx * 0.5) + 0.5
    arch = r.chance("arch", 0.4)
    for d, o, t, up in ((-1, f.open_l, f.tilt_l, f.raise_l), (1, f.open_r, f.tilt_r, f.raise_r)):
        ex = a.mid(ey) + d * gap
        pane = (np.abs(cv._xs - ex) < 3.1) & (np.abs(cv._ys - ey) < 3.1)
        if arch:
            pane &= cv.ellipse_mask(ex, ey + 0.5, 3.2, 3.9)
        cv.shape(pane, 0, 1)
        blind = ey - 3 + 6 * (1 - o) - 1.2 * t * d * (cv._xs - ex) / 3
        cv.px[pane & (cv._ys <= blind)] = 1
        if o > 0.3:
            px, py = ex + _near(1.2 * f.gaze_x), ey + 1 + _near(0.7 * f.gaze_y)
            cv.px[(np.abs(cv._xs - px) < 1.1) & (np.abs(cv._ys - py) < 1.1) & pane] = 1
        elif o < 0.15:
            cv.px[pane & (np.abs(cv._ys - ey) < 2.4) & (cv._ys % 2 == 1)
                  & (np.abs(cv._xs - ex) < 2.1)] = 0  # fmt: skip
        if abs(t) + abs(up) > 0.3:
            a.bend(ex, 3, lambda q, y=ey - 4.4 - 0.4 * up, k=1.4 * t * d: y - k * q)
    a.mouth(26 - a.fy, 4.4, ("tooth", "plain", "tongue"), 4)
