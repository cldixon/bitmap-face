"""
The same act, drawing a face, in different graphic styles, most of them lopsided.

Whole restylings are characters built from the shared `_eye`, `_mouth` and
`_brow` below, all drawn as ink on paper. A dark ground is made by drawing the
face first and turning that region over, so black never has to be special-cased.
Effects that suit any face are props that work on the finished pixels.
"""

import copy
import math
from itertools import pairwise

import numpy as np

from bitmap_face.drawn.kit import Pen, character, prop

EYES = ("solid", "ring", "bar", "half", "almond", "wide")
MOUTHS = ("plain", "teeth", "tongue")


# -- parts every style shares ------------------------------------------------------


def _grow(mask, n=1):
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def _rim(mask):
    return mask & _grow(~np.pad(mask, 1))[1:-1, 1:-1]


def _uv(cv, f):
    """Every pixel as a place on the head: 0 is the middle, 1 the rim."""
    return (cv._xs - f.cx) / f.rx, (cv._ys - f.cy) / f.ry


def _over(cv, draw, clear=1):
    """Do a drawing in front of a texture, with `clear` pixels of paper round it."""
    a, b = Pen(32), Pen(32)
    b.px[:] = 1
    draw(a)
    draw(b)
    touched = a.px == b.px
    cv.px[_grow(touched, clear)] = 0
    cv.px[touched] = a.px[touched]


def _tone(cv, f, where, texture):
    """Ink a texture on part of the head, leaving a pixel of light round the features."""
    inside = f.head & ~_rim(f.head)
    keep = _grow((cv.px == 1) & inside)
    cv.px[where & inside & ~keep & texture] = 1


def _dots(cv, tone):
    p = Pen(32)
    p.shade(np.ones((32, 32), bool), tone)
    return p.px == 1


def _eye(cv, f, side, x, y, w=None, h=None, kind="solid", thick=1):
    """One eye round a pixel. It opens, shuts and looks about."""
    opened = f.open_l if side < 0 else f.open_r
    w = 1.6 + 1.5 * f.eye_size if w is None else w
    h = 2.2 + 2.2 * f.eye_size if h is None else h
    tall, gx, gy = h * (0.35 + 0.65 * opened), f.gaze_x, f.gaze_y
    if opened < 0.2:
        b, w = 1.4 * (1 if f.curve >= 0 else -1), max(w, 2.0)
        cv.line([(x - w, y + b / 2), (x, y - b / 2), (x + w, y + b / 2)], thick=thick)
        return
    if kind == "bar":
        x, y = x + round(gx), y + round(gy)
        cv.box(x - (side < 0), y - round(tall), x + (side > 0), y + round(tall), fill=1)
        return
    if kind == "solid":
        x, y = x + round(gx), y + round(gy)
        cv.oval(x, y, w, tall, fill=1)
        if tall > 2:
            cv.set(x + round(gx * 0.8), y - 1 + round(gy), 0)
        return
    w, tall = max(w, 2.4) + (kind != "ring"), max(tall, 1.6)
    m = cv.ellipse_mask(x, y, w + 0.1, tall + 0.1)
    if kind == "half":
        m &= cv._ys >= y - 1
    elif kind == "almond":
        m = np.abs(cv._ys - y) <= tall * (1 - np.abs(cv._xs - x) / (w + 1.5))
    cv.shape(m)
    px, py = x + round(gx * (w - 1.4)), y + round(gy * (tall - 1.4)) + (kind == "half")
    big, two = tall > 2.8 and kind != "wide", w > 3.2 and kind != "wide"
    if min(w, tall) > 4:
        cv.px[m & cv.ellipse_mask(px, py, 1.6, 1.6)] = 1
    else:
        cv.px[m & (np.abs(cv._xs - px - two / 2) < 0.6) & (np.abs(cv._ys - py) < 0.4 + big)] = 1


def _brow(cv, f, side, x, y, half=2.6, thick=1):
    up, tilt = (f.raise_l, f.tilt_l) if side < 0 else (f.raise_r, f.tilt_r)
    y = y - round(1.5 * up)
    cv.line([(x - side * half, y + 1.6 * tilt), (x + side * half, y - 1.6 * tilt)], thick=thick)


def _mouth(cv, f, x, y, half=None, kind="plain", thick=1, curve=None):
    """A mouth round a half-pixel middle; shut it is a line, open it is a dark shape."""
    curve = f.curve if curve is None else curve
    half = (2.5 + 4 * f.width) * min(1, 0.4 + 0.6 * f.sx) if half is None else half
    t = np.linspace(-1, 1, 17)
    mid = y + 3.0 * curve * (0.5 - np.abs(t) ** 2.5) - 1.2 * f.skew * t
    if f.open < 0.2:
        cv.line(list(zip(x + t * half, mid)), thick=thick)
        return
    u = np.clip((cv._xs - x) / half, -1, 1)
    deep = (1.2 + 5 * f.open) * np.sqrt(1 - u * u)
    m = y + 3.0 * curve * (0.5 - u * u) - 1.2 * f.skew * u
    shape = (np.abs(cv._xs - x) <= half) & (cv._ys >= m - 0.35 * deep - 0.5)
    shape &= cv._ys <= m + 0.65 * deep + 0.5
    cv.px[shape] = 1
    inner = shape & ~_rim(shape)
    if kind == "hollow":
        cv.px[inner] = 0
    if kind == "teeth":
        cv.px[inner & (cv._ys <= m - 0.35 * deep + 1.5)] = 0
    elif kind == "tongue":
        cv.px[inner & cv.ellipse_mask(x + 1, y + 0.9 * f.open * 4 + 1, half * 0.5, 1.4)] = 0


def _features(cv, f, r, eyes=EYES, thick=1, brows=True, mouth=None):
    """Two eyes, brows and a mouth in the ordinary places, in one of several builds."""
    kind = r.pick("eyes", eyes)
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        _eye(cv, f, s, x, y, kind=kind)
        if brows:
            _brow(cv, f, s, x, y - 5 - round(1.5 * f.eye_size), thick=thick)
    x, y = f.at(15, 22.5)
    kind = mouth or r.pick("mouth", MOUTHS)
    _mouth(cv, f, x + 0.5, y, kind=kind, thick=1 if kind == "hollow" else thick)


def _bold_features(cv, f, r):
    """Heavy ones that hold their own against a busy ground."""
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        _eye(cv, f, s, x, y, 2.2 + f.eye_size, 2.8 + f.eye_size, thick=2)
    x, y = f.at(15, 23)
    _mouth(cv, f, x + 0.5, y, kind=r.pick("mouth", MOUTHS), thick=2)


def _nose(cv, f, r):
    x, y = f.at(15, 18)
    s = r.side("nose side")
    art = r.pick("nose", ("", "##", "#\n #\n##", " #\n #\n#\n##"))
    if art:
        cv.art(x, y - art.count("\n"), art, flip=s > 0)


def _where(cv, f, r, turns=(0, 0, 25, -30, 60, 90, 120, 180, 180, 155, 210)):
    """How far each pixel is towards a chosen side of the head: about -1 to 1."""
    u, v = _uv(cv, f)
    a = math.radians(r.pick("light", turns))
    along, across = u * math.cos(a) + v * math.sin(a), v * math.cos(a) - u * math.sin(a)
    return along, across


# -- black and white the other way round ---------------------------------------------


@character("night_head")
def _night_head(cv, f, r):
    thick = r.pick("thick", (1, 1, 2))
    _features(cv, f, r, ("solid", "solid", "bar", "almond"), thick=thick, mouth="hollow")
    _nose(cv, f, r)
    cv.invert(f.head)
    cv.px[_rim(f.head)] = 1
    s, trim = r.side(), r.pick("trim", ("none", "gleam", "gleam", "stars", "points"))
    if trim == "gleam":
        a = -90 + s * r.whole("turn", 25, 50)
        cv.arc(f.cx, f.cy, f.rx - 2.5, f.ry - 2.5, a - 20, a + 20, ink=0)
    elif trim == "stars":
        for i in range(7):
            a, d = 0.9 * i + r.real("turn", 0, 1), r.real(f"d{i}", 0.78, 0.86)
            cv.set(round(f.cx + d * f.rx * math.cos(a)), round(f.cy + d * f.ry * math.sin(a)), 0)
    elif trim == "points":
        for k in (-1, 1):
            x, y = f.cx + k * f.rx * 0.68, f.cy - f.ry * 0.6
            tall = r.whole("tall", 5, 8)
            cv.poly([(x - 3.5, y + 2), (x + k * 3, y - tall), (x + 3.5, y + 2)], fill=1)


@character("dark_room", wants={"head_w": (0.35, 0.9), "head_h": (0.4, 0.9)})
def _dark_room(cv, f, r):
    place = r.pick("place", ("full", "disc", "corner", "stars", "stars", "rays"))
    s, (u, v) = r.side(), _uv(cv, f)
    cv.px[:] = 1
    if place == "disc":
        cv.px[~cv.ellipse_mask(15.5, 15.5, 16, 16)] = 0
    elif place == "corner":
        cv.px[(cv._xs - 15.5) * s + (cv._ys - 15.5) * 0.7 > 14] = 0
    elif place == "stars":
        for i in range(9):
            x, y = r.whole(f"x{i}", 1, 30), r.whole(f"y{i}", 1, 30)
            twinkle = i % 3 == 0 and (r.beat + i / 9) % 1 < 0.5
            cv.art(x - 1, y - 1, " .\n...\n ." if twinkle else "\n .")
    elif place == "rays":
        turn = np.arctan2(v, u) * 12 / (2 * math.pi) + r.real("turn", 0, 1)
        cv.px[(turn % 1 < 0.35) & (u * u + v * v > 1.7)] = 0
    cv.px[f.head] = 0
    _features(cv, f, r)
    _nose(cv, f, r)
    if r.chance("shadow", 0.5):
        cv.px[f.head & (((u + 0.35 * s) ** 2 + (v + 0.1) ** 2) > 1.15)] = 1


@prop("side_lit")
def _side_lit(cv, f, r):
    along, across = _where(cv, f, r, turns=(0, 0, 25, -30, -50, 180, 180, 155, 210, 230))
    d = along + r.real("bulge", 0.0, 0.5) * across**2 - r.real("edge", 0.0, 0.35)
    if r.chance("soft", 0.6):
        _tone(cv, f, (d > -0.3) & (d <= 0), _dots(cv, 0.5))
    cv.invert(f.head & (d > 0))
    cv.px[_rim(f.head)] = 1


@prop("positive_negative", wants={"at_x": (-0.3, 0.3)})
def _positive_negative(cv, f, r):
    """Figure and ground change places across a cut through the whole picture."""
    x, y = cv._xs - f.cx, cv._ys - f.cy
    s = r.side()
    cut = r.pick("cut", ("down", "down", "slant", "across", "bolt", "wave"))
    d = {
        "down": x * s + r.whole("off", 0, 3) - 1.6,
        "slant": x * s + y * r.real("slope", 0.5, 1.1),
        "across": y * s + r.whole("off", 0, 2),
        "bolt": x * s + 2.5 * np.sign(np.sin(y / 3)) * (np.abs(y / 3 % math.pi - 1.57) / 1.57),
        "wave": x * s + 2.5 * np.sin(y / 3.5 + r.real("phase", 0, 6)),
    }[cut]
    cv.invert(d > 0)


# -- tone and texture ----------------------------------------------------------------


@prop("dither_shaded")
def _dither_shaded(cv, f, r):
    along, across = _where(cv, f, r)
    d = along + r.real("bulge", 0.1, 0.6) * across**2 - r.real("edge", -0.1, 0.3)
    _tone(cv, f, d > 0, _dots(cv, 0.25))
    _tone(cv, f, d > 0.25, _dots(cv, 0.5))
    if r.chance("deep"):
        _tone(cv, f, d > 0.6, _dots(cv, 0.75))


@prop("cross_hatched")
def _cross_hatched(cv, f, r):
    along, across = _where(cv, f, r)
    d = along + 0.4 * across**2 - r.real("edge", -0.35, 0.1)
    n, s = r.pick("pitch", (4, 4, 5)), r.side()
    x, y = cv._xs.astype(int), cv._ys.astype(int)
    lines, cross = (x + s * y) % n == 0, (x - s * y) % n == 0
    if r.chance("flat", 0.3):
        lines, cross = y % 3 == 0, x % 3 == 0
    ink = (cv.px == 1) & f.head & ~_rim(f.head)
    u, v = _uv(cv, f)
    face = (np.abs(u) < 0.62) & (v > -0.55) & (v < 0.25) | (np.abs(u) < 0.5) & (v > 0) & (v < 0.7)
    inside = f.head & ~_grow(ink, 2) & ~(face & _grow(ink, 4))
    cv.px[inside & (d > 0) & lines] = 1
    cv.px[inside & (d > 0.45) & cross] = 1
    ground = cv._ys > f.cy + f.ry * 0.6
    if r.chance("cast", 0.5):
        cv.px[~_grow(f.head, 2) & ground & (along > 0) & (y % 2 == 0)] = 1


@prop("halftone_cheeks")
def _halftone_cheeks(cv, f, r):
    one = r.pick("which", (0, 0, 0, -1, 1))
    big, fade = r.real("size", 3.6, 5.6), r.side("fade")
    x, y = cv._xs.astype(int), cv._ys.astype(int)
    for s in (-1, 1):
        if one == -s:
            continue
        cx, cy = f.at(15.5 + s * 9.5, 19)
        spot = cv.ellipse_mask(cx, cy, big, big * r.real("flat", 0.7, 1.0))
        core = cv.ellipse_mask(cx + fade, cy + 1, big * 0.5, big * 0.45)
        coarse = (x // 2 + y // 2) % 2 == 0
        texture = r.pick("dots", (_dots(cv, 0.5), coarse, _dots(cv, 0.25)))
        _tone(cv, f, spot, texture)
        _tone(cv, f, core, _dots(cv, 0.75))


@character("spiral_lines")
def _spiral_lines(cv, f, r):
    """One line wound from the rim inwards; the features lie in front of it."""
    s, pitch, a0 = r.side(), r.pick("pitch", (4.0, 4.6)), r.real("start", 0, 6.3)
    ox, oy = r.whole("ox", -4, 4), r.whole("oy", -4, 3)
    turns = f.rx / pitch
    pts = []
    for i in range(int(turns * 40)):
        a = i / 40 * 2 * math.pi
        k = 1 - i / (turns * 40)
        b = a0 + s * a + 2 * math.pi * r.beat * r.chance("spin", 0.4)
        x, y = f.cx + ox * (1 - k), f.cy + oy * (1 - k)
        pts.append((x + (f.rx - 0.5) * k * math.cos(b), y + (f.ry - 0.5) * k * math.sin(b)))
    cv.line(pts)
    _over(cv, lambda c: _bold_features(c, f, r))


# -- other ways of making the mark ----------------------------------------------------


def _ring(f, r, n, wobble, name="v"):
    """n points round the head, each pushed in or out by up to `wobble` of the radius."""
    out = []
    for i in range(n):
        a = 2 * math.pi * (i + r.real("turn", 0, 1)) / n
        k = 1 + r.real(f"{name}{i}", -wobble, wobble)
        out.append((f.cx + k * f.rx * math.cos(a), f.cy + k * f.ry * math.sin(a)))
    return out


@character("cut_paper", wants={"head_w": (0.2, 0.7), "head_h": (0.2, 0.7), "at_y": (-0.6, 0.6)})
def _cut_paper(cv, f, r):
    """Scissor-cut sheets: a head with corners, its shadow, and scraps for the features."""
    s, pts = r.side(), _ring(f, r, r.whole("corners", 6, 9), 0.1)
    drop = r.pick("drop", (2, 3))
    cv.poly([(x + s * drop, y + drop) for x, y in pts], fill=1)
    cv.poly(pts)
    head = Pen(32)
    head.poly(pts, fill=1)
    inside = (head.px == 1) & ~_rim(head.px == 1)
    along = (cv._xs - f.cx) * s + (cv._ys - f.cy) * r.real("slope", -0.8, 0.8)
    if r.chance("two sheets", 0.6):
        half = inside & (along > r.whole("cut", 0, 5))
        cv.shade(half, r.pick("tone", (0.25, 0.5)))
    if r.chance("fringe"):
        top = f.cy - f.ry * 0.55 + (cv._xs - f.cx) * r.real("lean", -0.35, 0.35)
        cv.px[inside & (cv._ys < top)] = 1

    def scraps(c):
        for k, x in ((-1, 10), (1, 21)):
            x, y = f.at(x, 13)
            opened = f.open_l if k < 0 else f.open_r
            h, w = round(1 + 4 * opened), 2.6 + f.eye_size
            x, skew = x + round(f.gaze_x), r.real(f"skew{k}", -1.5, 1.5)
            c.poly([(x - w, y + 1), (x + skew, y + 1 - h), (x + w, y + 1 + (h > 2))], fill=1)
        x, y = f.at(15.5, 23)
        w, lift, deep = 3 + 3 * f.width, 3 * f.curve, 1 + 4 * f.open
        c.poly(
            [(x - w, y - lift), (x, y + 0.6 * lift - deep * 0.3), (x + w, y - lift),
             (x + 1, y + 0.6 * lift + deep)], fill=1,
        )  # fmt: skip

    _over(cv, scraps)


@character("thick_marker", wants={"head_w": (0.3, 0.9), "head_h": (0.3, 0.9)})
def _thick_marker(cv, f, r):
    """A fat felt pen in one go: the ends of the outline miss each other."""
    a0, s = r.real("start", -140, -40), r.side()
    miss, drift, pts = r.real("miss", -25, 30), r.real("drift", -2.5, 2.5), []
    for i in range(41):
        a, k = math.radians(a0 + s * (360 - miss) * i / 40), i / 40
        grow = 1 + 0.05 * math.sin(3 * a + r.real("lump", 0, 6))
        pts.append((f.cx + (f.rx * grow - 1.5 + drift * k) * math.cos(a),
                    f.cy + (f.ry * grow - 1.5) * math.sin(a)))  # fmt: skip
    cv.line(pts, thick=r.pick("thick", (2, 3, 3)))
    kind = r.pick("eyes", ("solid", "bar", "solid"))
    for k, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 14)
        _eye(cv, f, k, x, y, 2.2, 2.6 + f.eye_size, kind=kind)
        if r.chance("brows", 0.7):
            _brow(cv, f, k, x, y - 6, half=3, thick=2)
    x, y = f.at(15, 22.5)
    _mouth(cv, f, x + 0.5, y, thick=2, kind="tongue")


@prop("dotted_outline", replaces=("outline",))
def _dotted_outline(cv, f, r):
    rim = np.argwhere(_rim(f.head))
    order = np.argsort(np.arctan2(rim[:, 0] - f.cy, rim[:, 1] - f.cx))
    kind = r.pick("kind", ("dots", "dash", "dot dash", "beads", "rings"))
    n = {"dots": 2, "dash": 6, "dot dash": 8, "beads": 5, "rings": 5}[kind]
    march = int(r.beat * n) if r.chance("march", 0.5) else 0
    if kind in ("beads", "rings"):
        n = len(rim) / round(len(rim) / n)
        for i in range(round(len(rim) / n)):
            y, x = rim[order[int(i * n + march) % len(rim)]]
            x, y = min(max(x, 1), 30), min(max(y, 1), 30)
            cv.art(x - 1, y - 1, " #\n###\n #" if kind == "beads" else " #\n#.#\n #")
        return
    on = {"dots": "10", "dash": "111100", "dot dash": "11110100"}[kind]
    for i, k in enumerate(order):
        if on[(i + march) % n] == "1":
            cv.px[tuple(rim[k])] = 1


def _cells(f, p):
    """The face on a coarse grid of p-pixel squares: head, rim, features and the grid's corner."""
    n = 2 * math.ceil(16 / p)
    x0, y0 = round(f.cx + 0.5) - p * n // 2, round(f.cy + 0.5) - p * n // 2
    ys, xs = np.mgrid[0:n, 0:n] - (n - 1) / 2
    head = (xs * p / f.rx) ** 2 + (ys * p / f.ry) ** 2 <= 0.97
    ink = np.zeros((n + 8, n + 8), bool)
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        opened = f.open_l if s < 0 else f.open_r
        i, j = (x - x0) // p + round(0.7 * f.gaze_x), (y - y0) // p
        if opened < 0.25:
            ink[j, i - (s < 0) : i + 1 + (s > 0)] = True
        else:
            tall = max(1, round((2.5 + 5 * opened) / p))
            ink[j + 1 - tall : j + 1, i - (s < 0 and f.eye_size > 0.6) : i + 1] = True
            ink[j + 1 - tall : j + 1, i : i + 1 + (s > 0 and f.eye_size > 0.6)] = True
    x, y = f.at(15.5, 23)
    half, i, j = max(1, round((2 + 3 * f.width) * f.sx / p)), (x - x0) // p, (y - y0) // p
    up = -1 if f.curve > 0.25 else 1 if f.curve < -0.25 else 0
    ink[j, i - half : i + half] = True
    ink[j + up, [i - half - 1, i + half]] = True
    if f.open > 0.3:
        ink[j : j + 1 + math.ceil(4 * f.open / p), i - half : i + half] = True
    return head, _rim(head), ink[:n, :n] & head, (x0, y0)


@character("mosaic_blocks")
def _mosaic_blocks(cv, f, r):
    """Small loose tiles; the ones that make the features sit close and dark."""
    head, rim, ink, (x0, y0) = _cells(f, 3)
    side, speck = r.side(), r.pick("speck", (".#.\n#..\n...", ".#.\n...\n...", "##.\n...\n..."))
    stone = r.pick("stone", ("##.\n##.\n...", "##.\n##.\n...", ".#.\n###\n.#.", "##.\n...\n..."))
    edge, loose = r.real("edge", 0.0, 0.7), r.real("loose", 0.0, 0.12)
    for j, i in np.argwhere(head):
        x, y = x0 + i * 3, y0 + j * 3
        lit = side * (x + 1 - f.cx) / f.rx < edge + r.real(f"tile{i}/{j}", -0.25, 0.25)
        gone = r.real(f"gone{i}/{j}", 0, 1) < loose
        if ink[j, i]:
            art = "###\n###\n###"
        elif rim[j, i]:
            art = stone
        else:
            art = "...\n...\n..." if lit or gone else speck
        cv.art(x, y, art)


@character("coarse_pixels")
def _coarse_pixels(cv, f, r):
    head, rim, ink, (x0, y0) = _cells(f, 2)
    s, n = r.side(), len(head)
    ys, xs = np.mgrid[0:n, 0:n]
    u, v = (x0 + 2 * xs + 0.5 - f.cx) * s, y0 + 2 * ys + 0.5 - f.cy
    low = rim | ink
    if r.chance("shade", 0.6):
        low |= head & ~_grow(ink) & (u > r.real("edge", 2, 9)) & ((xs + ys) % 2 == 0)
    hat = r.pick("hat", ("none", "slab", "tufts", "parting"))
    top = -f.ry * r.real("hair", 0.62, 0.8)
    if hat != "none":
        lean = {"slab": 0, "tufts": 2 * (xs % 2), "parting": 0.4 * u}[hat]
        low |= head & (v < top + lean)
    if r.chance("ears", 0.4):
        low |= (np.abs(v) < 3) & (np.abs(u) > f.rx - 1) & (np.abs(u) < f.rx + 2)
    for j, i in np.argwhere(low):
        cv.art(x0 + 2 * i, y0 + 2 * j, "##\n##")


@character("wobbly_hand", wants={"head_w": (0.4, 0.95), "head_h": (0.4, 0.95)})
def _wobbly_hand(cv, f, r):
    """Drawn by someone very young, once or twice round."""
    laps, s = r.pick("laps", (1, 2, 2)), r.side()
    for lap in range(laps):
        pts = []
        for i in range(49):
            a = r.real("start", -2.5, -0.6) + s * i / 48 * 2 * math.pi
            k = 0.95 - 0.07 * lap
            for w, size in ((2, 0.05), (3, 0.05), (7, 0.035)):
                k += size * math.sin(w * a + r.real(f"wave{lap}{w}", 0, 6))
            pts.append((f.cx + k * f.rx * math.cos(a), f.cy + k * f.ry * math.sin(a)))
        cv.line(pts)
    sizes = (r.real("left", 1.5, 3.8), r.real("right", 1.5, 3.8))
    for k, x, size in ((-1, 10, sizes[0]), (1, 21, sizes[1])):
        x, y = f.at(x, 13 + r.whole(f"drop{k}", -2, 2))
        _eye(cv, f, k, x, y, size, size, r.pick("eyes", ("ring", "solid")))
        _brow(cv, f, k, x, y - 5 - round(size / 2), half=2 + size / 2)
    x, y = f.at(15 + r.whole("mouth x", -2, 2), 23)
    _mouth(cv, f, x + 0.5, y, half=3 + 4 * f.width, kind="teeth")
    for i in range(r.whole("hairs", 0, 5)):
        x = f.cx + (i - 2) * 2.5
        cv.line([(x, f.cy - f.ry + 1), (x + r.whole(f"bend{i}", -3, 3), f.cy - f.ry - 4)])


# -- out of true ------------------------------------------------------------------------


def _split_mouth(cv, f, x, y, half, left, right):
    """A shut or talking mouth whose two ends go their own ways."""
    t = np.linspace(-1, 1, 17)
    bend = np.where(t < 0, left, right)
    mid = y - 3 * bend * np.abs(t) ** 1.5
    if f.open < 0.2:
        cv.line(list(zip(x + t * half, mid)))
        return
    u = np.clip((cv._xs - x) / half, -1, 1)
    m = y - 3 * np.where(u < 0, left, right) * np.abs(u) ** 1.5
    deep = (1 + 4 * f.open) * np.sqrt(1 - u * u)
    cv.px[(np.abs(cv._xs - x) <= half) & (cv._ys >= m - 0.5) & (cv._ys <= m + deep)] = 1


@character(
    "half_glad_half_sad", wants={"head_w": (0.4, 1), "head_h": (0.4, 1), "turn_x": (-0.3, 0.3)}
)
def _half_glad_half_sad(cv, f, r):
    glad = r.side()
    cv.shape(f.head)
    lift = 0.35 * f.curve
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        happy = s == glad
        _eye(cv, f, s, x, y, kind="solid" if happy else r.pick("sad eye", ("ring", "solid")))
        t = (-0.6 if happy else 1.5) - lift
        cv.line([(x - s * 3, y - 6 - t), (x, y - 7 - happy), (x + s * 3, y - 6 + t)])
        if happy and r.chance("cheek", 0.6):
            cv.art(x + s * 2 - 2, y + 4, " # # \n# # #")
        elif not happy and r.chance("tear", 0.7):
            fall = int(r.beat * 6)
            cv.art(x + s - 1, y + 4 + fall, " # \n#.#\n#.#\n # ", clear=1)
    x, y = f.at(15, 23)
    ends = {glad: 0.9 + lift, -glad: -0.9 + lift}
    _split_mouth(cv, f, x + 0.5, y, 4 + 3 * f.width, ends[-1], ends[1])
    d = (cv._xs - f.cx) * glad
    how = r.pick("how", ("plain", "dark", "dark", "tone"))
    if how == "dark":
        cv.invert(f.head & (d < 0))
        cv.px[_rim(f.head)] = 1
    elif how == "tone":
        _tone(cv, f, d < 0, _dots(cv, 0.25))


@character(
    "melting", wants={"head_w": (0.1, 0.8), "head_h": (0.0, 0.3), "at_y": (-1, -0.6), "tilt": 0.0}
)
def _melting(cv, f, r):
    m, s = f.head.copy(), r.side()
    bottom = f.cy + f.ry
    for i, u in enumerate((-0.78, -0.3, 0.2, 0.72)):
        x = f.cx + u * f.rx
        long = r.whole(f"long{i}", 0, 5) + round(r.wave(1.0, i / 4))
        end = f.cy + f.ry * math.sqrt(1 - u * u) + long
        wide = r.real(f"wide{i}", 1.2, 2.2)
        m |= (np.abs(cv._xs - x) <= wide) & (cv._ys >= f.cy) & (cv._ys <= end)
        m |= cv.ellipse_mask(x, end, wide + 0.4, 1.8)
    puddle = r.pick("puddle", (True, True, False))
    if puddle:
        m |= cv.ellipse_mask(f.cx + r.whole("px", -2, 2), 30.5, f.rx + 1, 2.4)
        m |= (np.abs(cv._xs - f.cx - 2 * s) < 2.5) & (cv._ys > f.cy) & (cv._ys < 31)
    cv.shape(m)
    sag = r.whole("sag", 3, 5)
    kind = r.pick("eyes", ("solid", "ring", "half"))
    for k, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 11)
        y += sag * (k == s)
        _eye(cv, f, k, x, y, kind=kind)
        _brow(cv, f, k, x, y - 5)
    x, y = f.at(15 - 2 * s, 23)
    half, t = 2.5 + 3 * f.width, np.linspace(-1, 1, 17)
    if f.open < 0.2:
        cv.line([(x + 0.5 + a * half, y + 1.5 * s * a + math.sin(4 * a) - 2 * f.curve * a * a)
                 for a in t])  # fmt: skip
    else:
        _mouth(cv, f, x + 0.5, y, half=half, kind="tongue")
        cv.line([(x + s, y), (x + s, y + 3 + 3 * f.open)], thick=2)
    if not puddle and r.beat < 0.7:
        cv.disc(f.cx + s * 0.2 * f.rx, bottom + 5 + 8 * r.beat, 1.2)


@character("squashed", wants={"tilt": 0.0, "at_y": 1.0})
def _squashed(cv, f, r):
    """Pressed flat: wider than it is tall, everything pushed out to the sides."""
    ry = r.real("tall", 6.5, 9.5) + (1 if f.open > 0.5 else 0)
    rx, cy, x0 = 13.5 + 1.5 * f.sx, 31 - ry, 15.5 + f.turn_x
    v = (cv._ys - cy) / ry
    m = (np.abs(cv._xs - 15.5) / rx) ** 2.6 + np.abs(v) ** r.real("round", 2, 3.5) <= 1
    cv.shape(m)
    kind = r.pick("eyes", ("solid", "ring"))
    for s in (-1, 1):
        x, y = round(x0 + s * 8.5), round(cy - 1.5 + f.turn_y)
        _eye(cv, f, s, x, y, 2.6 + f.eye_size, 2.4 + f.eye_size, kind=kind)
        _brow(cv, f, s, x, y - 4, half=3)
    _mouth(cv, f, x0, cy + ry * 0.4, half=4 + 5 * f.width, kind=r.pick("mouth", MOUTHS))
    top, how = cy - ry, r.pick("press", ("puff", "books", "books", "hair", "none"))
    if how == "puff":
        for i, x in enumerate((6, 15, 25)):
            up = (r.beat + i / 3) % 1 * 5
            cv.arc(x, top - 3 - up, 2, 1.5, 180, 400)
    elif how == "books":
        base = round(top)
        for i in range(r.whole("books", 1, 3)):
            x0 = 15 - r.whole(f"w{i}", 5, 8) + r.whole(f"x{i}", -2, 2)
            x1, base = x0 + r.whole(f"long{i}", 11, 15), base - 4
            cv.box(x0, base, x1, base + 4, fill=r.whole(f"dark{i}", 0, 1))
            cv.line([(x0 + 2, base + 1), (x0 + 2, base + 3)], ink=1 - cv.px[base + 2, x0 + 1])
    elif how == "hair":
        for x in range(-6, 7, 3):
            cv.line([(15.5 + x, top + 1), (15.5 + x * 1.6, top - 3)])


@character("stretched", wants={"tilt": (-0.4, 0.4)})
def _stretched(cv, f, r):
    """Pulled up like taffy, and it leans."""
    rx, lean = r.real("wide", 7.5, 10), r.pick("lean", (-0.28, -0.15, 0, 0.15, 0.28))
    cx = 15.5 + f.at_x * 3
    bow = r.pick("bow", (0, 0, -3, 3))
    mid = cx - lean * (cv._ys - 15.5) + bow * (1 - ((cv._ys - 15.5) / 15.5) ** 2) - bow / 2
    waist = rx * (1 - r.real("waist", 0, 0.25) * np.cos((cv._ys - 15.5) / 5))
    v = np.abs(cv._ys - 15.5) / 15.6
    m = (np.abs(cv._xs - mid) / waist) ** 2 + v**4 <= 1
    cv.shape(m)
    eye_y, mouth_y = r.whole("eye y", 7, 11), r.whole("mouth y", 22, 26)

    def middle(y):
        return mid[min(max(round(y), 0), 31), 0] + f.turn_x

    kind = r.pick("eyes", ("solid", "bar", "ring"))
    for s in (-1, 1):
        y = eye_y + s * round(6 * lean)
        x = round(middle(y) + s * rx * 0.45)
        _eye(cv, f, s, x, y, 1.6, 3.5, kind=kind)
        _brow(cv, f, s, x, y - 5, half=2)
    nose = [(middle(y) + 0.5, y) for y in range(eye_y + 3, mouth_y - 4)]
    s = r.side("nose")
    cv.line([*nose, (nose[-1][0] + s * 2, mouth_y - 4), (nose[-1][0], mouth_y - 3)])
    _mouth(cv, f, round(middle(mouth_y)) + 0.5, mouth_y, half=2 + 2.5 * f.width)
    if r.chance("shade", 0.5):
        far = m & ~_grow((cv.px == 1) & ~_rim(m)) & ((cv._xs - mid) * s < -rx * 0.5)
        cv.px[far & _dots(cv, 0.5)] = 1


@character("sliding_features", wants={"head_w": (0.3, 1), "at_x": (-0.7, 0.7), "turn_x": 0.0})
def _sliding_features(cv, f, r):
    """The face is on its way off the head, and has not noticed."""
    s, shadow = r.side(), r.chance("shadow", 0.6)
    cv.shape(f.head)
    away = r.real("away", 0.35, 0.6) * f.rx + r.wave(1.0)
    down = r.pick("down", (0, 0, 3, -2))
    if shadow:
        _tone(cv, f, (cv._xs - f.cx) * s < -f.rx * 0.35, _dots(cv, r.pick("tone", (0.25, 0.5))))
    kind = r.pick("eyes", ("ring", "solid", "wide"))

    def face(c):
        for k, x in ((-1, 10.5), (1, 20.5)):
            x, y = f.at(x, 13)
            x, y = round(x + s * away), y + down + (k == s) * r.whole("step", 0, 4)
            _eye(c, f, k, x, y, 2.6 + f.eye_size, 3 + f.eye_size, kind=kind)
            _brow(c, f, k, x, y - 6)
        x, y = f.at(15.5, 23)
        _mouth(c, f, round(x + s * away * 0.9), y + down, half=3 + 2.5 * f.width)

    _over(cv, face)
    if not shadow:
        for i, y in enumerate((13, 17, 23)):
            x, y = f.at(15.5 - s * 5, y)
            cv.line([(x - s * (i % 2 * 2), y + down), (x - s * 5, y + down)])


@character("scattered_features")
def _scattered_features(cv, f, r):
    """Nothing is where it belongs, but it all still works."""
    cv.shape(f.head)
    plan = r.pick("plan", (
        ((9, 10), (21, 16), (20, 8), (11, 23)),
        ((10, 16), (22, 10), (10, 8), (19, 23)),
        ((8, 12), (20, 9), (22, 17), (12, 22)),
        ((11, 9), (23, 13), (8, 17), (19, 22)),
        ((9, 14), (20, 11), (14, 6), (20, 22)),
    ))  # fmt: skip
    spots = []
    for i, (x, y) in enumerate(plan):
        bob = round(r.wave(0.8, i / 4)) if r.chance("adrift", 0.6) else 0
        x, y = f.at(x + r.whole(f"jx{i}", -1, 1), y + r.whole(f"jy{i}", 0, 1))
        spots.append((x, y + bob))
    kinds = r.pick(
        "kinds", (("ring", "solid"), ("solid", "solid"), ("solid", "ring"), ("ring", "ring"))
    )
    for k, (x, y), kind in zip((-1, 1), spots, kinds):
        size = r.real(f"size{k}", 2.2, 3.4)
        _eye(cv, f, k, x, y, size, size, kind=kind)
        _brow(cv, f, k, x, y - round(size) - 2)
    x, y = spots[2]
    nose = r.pick("nose", ("  #\n #\n#\n###", " #\n #\n##", "#\n#\n##", "#\n #\n##"))
    cv.art(x, y, nose, anchor="centre")
    x, y = spots[3]
    lean = r.side("mouth lean") * r.real("mouth tilt", 0.5, 1.5)
    askew = copy.copy(f)
    askew.skew = f.skew + lean
    _mouth(cv, askew, x + 0.5, y, half=3 + 2 * f.width, kind="teeth")


@character("mismatched_eyes")
def _mismatched_eyes(cv, f, r):
    """One huge eye, one tiny one."""
    big = r.side()
    cv.shape(f.head)
    for s, x in ((-1, 10), (1, 21)):
        opened = f.open_l if s < 0 else f.open_r
        if s != big:
            x, y = f.at(x + s * 1.5, 14)
            _eye(cv, f, s, x, y, 1.5, 1.7, kind=r.pick("small", ("solid", "ring")))
            _brow(cv, f, s, x, y - 4, half=1.5)
            continue
        x, y = f.at(x - s, 13)
        size = r.real("big", 5, 7) * min(1, 0.3 + 0.7 * f.sx)
        _eye(cv, f, s, x, y, size, size, kind="ring")
        if opened > 0.2 and r.chance("lashes", 0.5):
            tall = size * (0.35 + 0.65 * opened)
            for a in (-130, -90, -50):
                c, d = math.cos(math.radians(a)), math.sin(math.radians(a))
                cv.line([(x + c * (size + 1), y + d * (tall + 1)),
                         (x + c * (size + 2.5), y + d * (tall + 2.5))])  # fmt: skip
    x, y = f.at(15 - big * 2, 25)
    _mouth(cv, f, x + 0.5, y, half=2.5 + 2.5 * f.width, kind=r.pick("mouth", MOUTHS))


@prop("slipped_slices", wants={"at_x": (-0.5, 0.5), "head_w": (0.2, 0.7)})
def _slipped_slices(cv, f, r):
    """The picture is cut across and the strips do not line up again."""
    old, s = cv.px.copy(), r.side()
    y = max(0, round(f.cy - f.ry * r.real("first", 0.5, 0.75)))
    toned, live, i = r.chance("toned", 0.5), r.chance("live", 0.5), 1
    tone = _dots(cv, r.pick("tone", (0.25, 0.5)))
    cuts = [(0, y, 0)]
    while y < 32:
        tall = r.whole(f"tall{i}", 5, 9)
        move = s * (-1) ** i * r.whole(f"move{i}", 1, 3)
        cuts.append((y, min(y + tall, 32), move + (round(r.wave(1, i / 3)) if live else 0)))
        y, i = y + tall, i + 1
    head = np.zeros((32, 32), bool)
    cv.px[:] = 0
    for a, b, move in cuts:
        x0, x1 = max(move, 0), min(32 + move, 32)
        cv.px[a:b, x0:x1] = old[a:b, x0 - move : x1 - move]
        head[a:b, x0:x1] = f.head[a:b, x0 - move : x1 - move]
    cv.px[_rim(head)] = 1
    if toned:
        ink = _grow((cv.px == 1) & head & ~_rim(head))
        for a, b, _ in cuts[1::2]:
            cv.px[a:b] |= (head & ~_rim(head) & ~ink & tone)[a:b]


# -- made of something -----------------------------------------------------------------


@character("patchwork_head")
def _patchwork_head(cv, f, r):
    """Scraps of different cloth, sewn together."""
    cv.shape(f.head)
    x, y = cv._xs.astype(int), cv._ys.astype(int)
    cloth = {
        "plain": x < 0, "spots": _dots(cv, 0.25), "weave": _dots(cv, 0.5), "stripe": x % 3 == 0,
        "slant": (x + y) % 4 == 0, "check": (x // 2 + y // 2) % 2 == 0, "black": x >= 0,
        "band": y % 3 == 0,
    }  # fmt: skip
    a, b = r.real("a", -0.35, 0.35), r.real("b", -0.35, 0.35)
    u, v = cv._xs - f.cx - r.whole("ox", -4, 4), cv._ys - f.cy - r.whole("oy", -4, 4)
    p, q = u + a * v, v + b * u
    names = sorted(cloth, key=lambda n: r.real(f"order {n}", 0, 1))
    inside = f.head & ~_rim(f.head)
    for i, m in enumerate(((p < 0) & (q < 0), (p >= 0) & (q < 0), (p < 0) & (q >= 0),
                           (p >= 0) & (q >= 0))):  # fmt: skip
        name = "plain" if i == r.whole("bare", 0, 3) else names[i]
        cv.px[inside & m] = cloth[name][inside & m]
    for d, along in ((p, y), (q, x)):
        seam = inside & (np.abs(d + 0.5) < 1.5)
        cv.px[seam] = 0
        cv.px[seam & (np.abs(d + 0.5) <= 0.5)] = 1
        cv.px[seam & (along % 4 == 0)] = 1
    _over(cv, lambda c: _bold_features(c, f, r), clear=2)


@prop("cracked_china")
def _cracked_china(cv, f, r):
    s, inside = r.side(), f.head & ~_rim(f.head)
    if r.chance("chip", 0.6):
        t = math.radians(-90 - s * r.whole("chip at", 30, 65))
        cx, cy = f.cx + f.rx * math.cos(t), f.cy + f.ry * math.sin(t)
        lean = 0.4 * (cv._xs - cx)
        bite = np.abs(cv._xs - cx) + np.abs(cv._ys - cy + lean) <= r.real("chip", 3.5, 5)
        cv.px[_grow(bite)] = 0
        cv.px[_rim(f.head & ~bite) & _grow(bite, 2)] = 1
        away = 2.5 + r.wave(0.8)
        shard = r.pick("shard", (" ##\n##", "##\n#", "#\n##"))
        cv.art(cx + away * math.cos(t), cy + away * math.sin(t), shard, s < 0, anchor="centre")
    _cracks(cv, f, r, s, _grow((cv.px == 1) & inside, 2))


def _cracks(cv, f, r, s, keep):
    """Forked cracks in from the rim, through the open parts of the face and never the features."""
    crack = Pen(32)
    starts = r.pick("from", ((-90, 40), (-75, 150), (-105, 25), (-60, 180), (-120, 95)))
    for n, deg in enumerate(starts[: r.whole("cracks", 1, 2) + 1]):
        a = math.radians(-90 + s * (deg + 90))
        x, y = f.cx + f.rx * math.cos(a), f.cy + f.ry * math.sin(a)
        ux, uy = -math.cos(a), -math.sin(a)
        pts = [(x, y)]
        for i in range(r.whole(f"reach{n}", 3, 5)):
            jog = r.real(f"jog{n}{i}", 1.0, 2.2) * (-1) ** i
            x, y = x + 2.4 * ux - jog * uy, y + 2.4 * uy + jog * ux
            pts.append((x, y))
            if i == 1:
                way = r.side(f"twig{n}")
                crack.line([(x, y), (x - 3 * way * uy + ux, y + 3 * way * ux + uy)])
        crack.line(pts)
    cv.px[(crack.px == 1) & f.head & ~keep] = 1


@character("woodblock_print", wants={"head_w": (0.1, 0.8), "head_h": (0.1, 0.8)})
def _woodblock_print(cv, f, r):
    """A pale face in a black block, with the light gouged out in rays or waves round it."""
    u, v = _uv(cv, f)
    n, turn, ring = r.whole("cuts", 11, 17), r.real("turn", 0, 1), np.sqrt(u * u + v * v)
    way = np.arctan2(v, u) * n / (2 * math.pi) + turn
    start = 1.25 + 0.12 * (np.floor(way) % 2)
    cuts = {
        "rays": (way % 1 < 0.45) & (ring > start),
        "waves": (cv._ys + 1.5 * np.sin(cv._xs / 2.6 + 6 * turn)) % 4 < 1.3,
        "rain": (cv._xs + cv._ys // 5) % 3 == 0,
    }[r.pick("ground", ("rays", "rays", "waves", "rain"))]
    cv.px[~(cuts & (ring > 1.2))] = 1
    cv.px[f.head] = 0
    _bold_features(cv, f, r)
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 6)
        _brow(cv, f, s, x, y, half=3, thick=2)
    s = r.side()
    x, y = f.at(15.5, 18)
    cv.line([(x, y - 4), (x + s, y), (x - s, y + 1)])
    keep = _grow((cv.px == 1) & f.head)
    deep = 1 - r.real("deep", 0.3, 0.6) * (0.6 + 0.4 * np.sin(cv._ys * 1.9))
    cheek = u * s > deep * np.sqrt(np.clip(1 - v * v, 0, 1))
    cv.px[f.head & ~keep & cheek & (cv._ys % 2 == 0)] = 1


@character("plain_geometry")
def _plain_geometry(cv, f, r):
    """A few flat shapes: disc, square, triangle, bar."""
    s = r.side()
    x, y = cv._xs - f.cx, cv._ys - f.cy
    build = r.pick("build", ("disc", "disc", "box", "drop", "shield"))
    head = {
        "disc": f.head,
        "box": (np.abs(x) <= f.rx * 0.88) & (np.abs(y) <= f.ry * 0.95),
        "drop": f.head | ((np.abs(x) <= f.rx) & (y < 0) & (x * s < 0) & (y > -f.ry)),
        "shield": (np.abs(x) <= f.rx) & (y > -f.ry) & (f.head | (y < 0)),
    }[build]
    cv.shape(head)
    part = r.pick("part", ("half", "quarter", "wedge", "bar", "none"))
    dark = head & {
        "half": x * s > 0, "quarter": (x * s > 0) & (y < 0), "wedge": y < s * x - f.ry * 0.5,
        "bar": x * s > f.rx * 0.6, "none": x > 99,
    }[part]  # fmt: skip
    kinds = r.pick(
        "eyes", (("disc", "square"), ("half", "disc"), ("tri", "disc"), ("ring", "square"))
    )
    for k, ex, kind in zip((-1, 1), (10, 21), kinds[::s]):
        ex, ey = f.at(ex, 13)
        ex += round(f.gaze_x)
        opened = f.open_l if k < 0 else f.open_r
        size = 2.5 + round(f.eye_size)
        u, v = np.abs(cv._xs - ex), cv._ys - ey
        m = {
            "disc": u * u + v * v <= size * size + 1, "square": (u <= size) & (np.abs(v) <= size),
            "half": (u * u + v * v <= 17) & (v >= 0), "tri": (u <= (v + size) / 1.6) & (v <= size),
            "ring": (u * u + v * v <= 17),
        }[kind]  # fmt: skip
        m &= np.abs(v) <= 0.5 + size * opened * 1.5
        cv.px[m] = 1
        if kind == "ring" and opened > 0.3:
            cv.px[u * u + v * v <= 3] = 0
    nx, ny = f.at(15.5, 19)
    nose = r.pick("nose", ("tri", "bar", "none"))
    if nose == "tri":
        cv.poly([(nx, ny - 4), (nx, ny), (nx + 3 * s, ny)], fill=1)
    elif nose == "bar":
        cv.box(nx - 1, ny - 6, nx, ny, fill=1)
    mx, my = f.at(15.5, 24)
    half, deep = 2.5 + 3 * f.width, 1 + 3.5 * f.open + 1.5 * abs(f.curve)
    v = (cv._ys - my) * (1 if f.curve >= 0 else -1)
    bowl = ((cv._xs - mx) / half) ** 2 + (v / deep) ** 2 <= 1
    cv.px[bowl & (v >= 0) if abs(f.curve) > 0.2 else bowl] = 1
    cv.invert(dark)
    cv.px[_rim(head)] = 1


@character("front_and_side", wants={"tilt": (-0.3, 0.3), "turn_x": 0.0, "head_w": (0.5, 1)})
def _front_and_side(cv, f, r):
    """Seen from the front and from the side at once."""
    s = r.side()
    cv.shape(f.head)
    nose = r.whole("nose", 3, 5)
    line = [(0, -15), (1, -9), (-1, -5), (nose, 2), (nose - 1, 4), (0, 4), (2, 7), (0, 8.5),
            (2, 10), (0, 12), (1, 15)]  # fmt: skip
    pts = [(f.cx + s * a * f.sx, f.cy + b * f.sy) for a, b in line]
    ys, xs = np.array([p[1] for p in pts]), np.array([p[0] for p in pts])
    edge = np.interp(cv._ys[:, 0], ys, xs)[:, None]
    far = f.head & ((cv._xs - edge) * s > 0)
    how = r.pick("how", ("black", "black", "tone", "hatch", "plain"))
    x, y = f.at(15.5 + s * 7.5, 11)
    _eye(cv, f, s, x + s, y, 2.0, 2.6, kind=r.pick("far", ("almond", "solid")))
    if how == "black":
        cv.invert(far)
    elif how != "plain":
        hatch = (cv._xs + cv._ys) % 4 == 0
        _tone(cv, f, far, _dots(cv, 0.5) if how == "tone" else hatch)
    cv.px[_rim(f.head)] = 1
    cv.line([p for p in pts if abs(p[1] - f.cy) < f.ry - 0.5])
    x, y = f.at(15.5 - s * 5.5, 13)
    size = 3 + 1.5 * f.eye_size
    _eye(cv, f, -s, x, y, size, size, kind=r.pick("near", ("ring", "ring", "solid")))
    _brow(cv, f, -s, x, y - round(size) - 2, half=3)
    x, y = f.at(15.5 - s * 4, 24)
    _mouth(cv, f, x, y, half=2 + 2 * f.width, kind="teeth")


# -- on the skin -------------------------------------------------------------------------


@prop("freckled")
def _freckled(cv, f, r):
    span, low = r.whole("span", 3, 5), r.pick("low", (18, 19, 20))
    many, bold = r.whole("many", 4, 8), r.chance("bold", 0.35)
    inside = f.head & ~_rim(f.head)
    ok = inside & ~_grow((cv.px == 1) & inside)
    for s in (-1, 1):
        for i in range(many):
            x = 15.5 + s * (8 + r.real(f"x{s}{i}", -span, span))
            x, y = f.at(x, low + r.real(f"y{s}{i}", -2, 2.5))
            if 0 <= x < 31 and 0 <= y < 31 and ok[y, x]:
                cv.px[y, x : x + 1 + bold] = 1
                ok[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2 + bold] = False
    if r.chance("mole", 0.4):
        x, y = f.at(15.5 + r.side() * 7, 25)
        cv.art(x, y, "##\n##", clear=1)
    if r.chance("nose", 0.6) and f.nose == "none":
        cv.art(*f.at(14, 18), r.pick("tip", ("#  #\n ## ", " # #", "###")))


PLASTERS = (
    " ##\n#..#\n#...#\n #.###\n  #####\n   ###.#\n    #...#\n     #..#\n      ##",
    " ####### \n#..###..#\n#..###..#\n ####### ",
    " ## \n#..#\n#..#\n####\n####\n#..#\n#..#\n ## ",
    "###  ###\n#..##..#\n#..##..#\n###  ###",
)


@prop("plastered")
def _plastered(cv, f, r):
    """Sticking plasters, after some small adventure."""
    s = r.side()
    spots = ((15.5 + s * 8.5, 22), (15.5 + s * 6, 5), (15.5 - s * 8.5, 21))
    for i in range(r.pick("many", (1, 2, 2, 3))):
        x, y = f.at(*spots[(i + r.whole("first", 0, 2)) % 3])
        art = PLASTERS[(r.whole("kind", 0, 3) + i * r.whole("mix", 0, 1)) % 4]
        cv.art(x, y, art, flip=(s > 0) ^ (i % 2 > 0), clear=1, anchor="centre")


@prop("stitched_scar", wants={"head_w": (0.4, 1)})
def _stitched_scar(cv, f, r):
    s = r.side()
    path = r.pick("path", (
        ((10, 3), (10, 8), (11, 12), (10, 16), (8, 20)), ((13, 20), (9, 19), (5, 21), (2, 20)),
        ((1, 1), (3, 5), (1, 9), (2, 14)), ((11, 14), (9, 18), (10, 22), (8, 26)),
        ((-7, 4), (-2, 5), (3, 4), (8, 6)),
    ))  # fmt: skip
    pts = [f.at(15.5 + s * x, y) for x, y in path]
    steps = []
    for (x0, y0), (x1, y1) in pairwise(pts):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        steps += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    down = abs(pts[-1][1] - pts[0][1]) > abs(pts[-1][0] - pts[0][0])
    scar, long = Pen(32), r.whole("long", 1, 2)
    scar.line(steps)
    for x, y in steps[1 :: r.pick("gap", (3, 3, 4))]:
        dx, dy = (long, 0) if down else (0, long)
        scar.line([(x - dx, y - dy), (x + dx, y + dy)])
    m = (scar.px == 1) & f.head
    cv.px[_grow(m) & f.head & ~_rim(f.head)] = 0
    cv.px[m] = 1


@prop("tiger_stripes")
def _tiger_stripes(cv, f, r):
    """Tapering stripes painted in from the edge of the face."""
    inside = f.head & ~_rim(f.head)
    keep = _grow((cv.px == 1) & inside)
    paint, fat = Pen(32), r.real("fat", 1.3, 2.2)
    only = r.pick("sides", (0, 0, 0, -1, 1))
    for s in (-1, 1):
        if s == only:
            continue
        for i, y in enumerate(r.pick("rows", ((12, 17, 22), (15, 19, 23), (10, 18, 25)))):
            x0, y0 = f.at(15.5 + s * 16, y + r.whole(f"y{i}", -1, 1))
            x1, y1 = f.at(15.5 + s * (8 - i % 2), y + 1.5)
            paint.poly([(x0, y0 - fat), (x1, y1), (x0, y0 + fat)], fill=1)
    for i, x in enumerate((-5, 0, 5)):
        x0, y0 = f.at(15.5 + x, -1)
        x1, y1 = f.at(15.5 + x * 0.7, (6, 9, 6)[i])
        paint.poly([(x0 - fat, y0), (x1, y1), (x0 + fat, y0)], fill=1)
    cv.px[(paint.px == 1) & inside & ~keep] = 1
    if r.chance("nose", 0.7):
        x, y = f.at(15.5, 18)
        cv.art(x - 2, y - 1, "#####\n ### \n  #", clear=1)
    if r.chance("whiskers", 0.4):
        for s in (-1, 1):
            for k in (-1, 1):
                x, y = f.at(15.5 + s * 4.5, 20 + k)
                cv.set(x, y)
                cv.set(x + 2 * s, y)


@character("sugar_skull", wants={"head_w": (0.5, 1), "head_h": (0.5, 1)})
def _sugar_skull(cv, f, r):
    """Party paint: dark petals round the eyes, a stitched smile, dots on the brow."""
    cv.shape(f.head)
    petals, frill = r.pick("petals", (0, 6, 8)), r.pick("frill", ("dots", "gem", "vine"))
    for s, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        cv.disc(x, y, 4.3)
        for i in range(petals):
            a = 2 * math.pi * (i + 0.5) / petals
            cv.disc(x + 4.4 * math.cos(a), y + 4.4 * math.sin(a), 1.2)
        opened = f.open_l if s < 0 else f.open_r
        if opened < 0.2:
            cv.line([(x - 2, y), (x, y + 1), (x + 2, y)], ink=0)
        else:
            cv.oval(x, y, 2.4, 0.8 + 1.8 * opened, edge=None)
            cv.set(x + round(f.gaze_x), y + round(f.gaze_y * 0.6), 1)
    x, y = f.at(15, 19)
    cv.art(x, y - 1, r.pick("nose", ("##\n##", " ##\n####\n#  #", "#  #\n#  #")))
    x, y = f.at(15, 24)
    half = 4 + 3.5 * f.width
    _mouth(cv, f, x + 0.5, y, half=half)
    for i in range(-2, 3):
        t = i / 2.4
        my = y + 3 * f.curve * (0.5 - abs(t) ** 2.5) - 1.2 * f.skew * t
        gap = 1.5 + 2 * f.open
        mx = round(x + 0.5 + t * half - 0.01)
        cv.line([(mx, my - gap), (mx, my + gap)])
    x, y = f.at(15, 5)
    if frill == "gem":
        cv.art(x - 1, y - 2, " ## \n####\n####\n ## ")
    elif frill == "vine":
        cv.line([(x - 5, y - 1), (x - 3, y - 2), (x, y), (x + 3, y - 2), (x + 6, y - 1)])
        cv.art(x, y - 4, "##\n##")
    else:
        for k in range(-2, 3):
            cv.art(x + 3 * k, y - 2 + abs(k) // 2 + (k == 0) * 2, "##" if k % 2 == 0 else "#")
    cv.px[~f.head] = 0
    cv.px[_rim(f.head)] = 1


PAINT = {
    "star": "     #     \n     #     \n    ###    \n###########\n #########\n  #######\n"
            "  #######\n ####.####\n ##     ##\n #       #",
    "sun": "     #\n #       #\n   #####\n  #######\n  #######\n# ####### #\n  #######\n"
           "  #######\n   #####\n #       #\n     #",
    "heart": "  ##   ##\n #### ####\n###########\n###########\n###########\n #########\n"
             "  #######\n   #####\n    ###\n     #",
    "drop": "     #\n    ###\n   #####\n  #######\n #########\n #########\n #########\n"
            "  #######\n   #####\n    ###\n     #\n\n     #",
}  # fmt: skip


@prop("one_eye_painted", replaces=("eyes", "brows", "glasses"))
def _one_eye_painted(cv, f, r):
    """Stage paint round one eye, which looks out of it in white."""
    s, name = r.side(), r.pick("shape", tuple(PAINT))
    kind = r.pick("eyes", ("solid", "ring", "bar"))
    for k, x in ((-1, 10), (1, 21)):
        x, y = f.at(x, 13)
        if k != s:
            _eye(cv, f, k, x, y, kind=kind)
            _brow(cv, f, k, x, y - 5 - round(1.5 * f.eye_size))
            continue
        cv.art(x - 5, y - (5 if name in ("drop", "sun") else 4), PAINT[name], clear=1)
        opened = f.open_l if k < 0 else f.open_r
        if opened < 0.2:
            cv.line([(x - 2, y), (x, y + 1), (x + 2, y)], ink=0)
        else:
            cv.oval(x, y, 2.3, 0.7 + 1.5 * opened, edge=None)
            cv.set(x + round(f.gaze_x), y + round(f.gaze_y * 0.6), 1)
    if r.chance("cheek", 0.6):
        x, y = f.at(15.5 - s * 9, 20)
        cv.art(x - 1, y - 1, r.pick("mark", (" #\n###\n #", "# #\n\n# #", "###\n\n###")))
