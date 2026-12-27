"""People: whole characters whose heads are not the usual big circle.

Profiles, three-quarter views, long, wide, square and heart-shaped faces, the
very old and the very young, odd croppings and odd lighting. Every one draws
its own eyes, brows and mouth from the expression knobs (`_eye`, `_brow`,
`_mouth`), so each can blink, look about, frown and laugh.
"""

from __future__ import annotations

import math

import numpy as np

from bitmap_face.drawn.kit import Pen, character

# ---------------------------------------------------------------- geometry


def _frame(cx, cy, ang=0.0, s=1.0, flip=1):
    """Local (dx, dy) about a head's middle -> the canvas, turned and scaled."""
    ca, sa = math.cos(ang), math.sin(ang)

    def p(dx, dy):
        dx, dy = dx * s * flip, dy * s
        return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca

    return p


def _std(f, lean=1.0, flip=1, s=None):
    """The frame a face asks for: its middle, its size and its tilt."""
    return _frame(f.cx, f.cy, f.tilt * 0.32 * lean, f.sx if s is None else s, flip)


def _blob(p, rx, ry, taper=0.0, sq=2.0, n=48):
    """An egg's outline: taper < 0 narrows the chin, sq > 2 squares the corners."""
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        c, s = math.cos(a), math.sin(a)
        x = math.copysign(abs(c) ** (2 / sq), c) * rx * (1 + taper * s)
        pts.append(p(x, math.copysign(abs(s) ** (2 / sq), s) * ry))
    return pts


def _mask(points) -> np.ndarray:
    """The pixels inside a polygon."""
    t = Pen(32)
    t.poly(points, fill=1, edge=1)
    return t.px.astype(bool)


def _local(cv, p):
    """Every pixel's (dx, dy) in a frame: for hairlines, shadows and patterns."""
    (x0, y0), (ax, ay), (bx, by) = p(0, 0), p(1, 0), p(0, 1)
    ax, ay, bx, by = ax - x0, ay - y0, bx - x0, by - y0
    det = ax * by - ay * bx
    u, v = cv._xs - x0, cv._ys - y0
    return (u * by - v * bx) / det, (v * ax - u * ay) / det


def _cut(cv, mask, fill=0):
    """Like `shape`, but the picture's own border is not an edge: for things that run off it."""
    q = np.pad(mask, 1, constant_values=True)
    inner = q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:]
    cv.px[mask] = fill
    cv.px[mask & ~inner] = 1


# ---------------------------------------------------------------- features


def _side(f, s):
    return (f.open_l, f.raise_l, f.tilt_l) if s < 0 else (f.open_r, f.raise_r, f.tilt_r)


def _shut(cv, x, y, half, f, ink=1):
    c = round(f.closed_curve)
    cv.line([(x - half, y + c), (x, y), (x + half, y + c)], ink)


def _eye(cv, x, y, opened, f, w=2, h=3, ring=0.0, ink=1, reach=1.0):
    """A dot eye (w by h pixels) or, with `ring`, a paper eye with a pupil."""
    if ring:
        ry = ring * 1.15 * opened
        if ry < 1.0:
            return _shut(cv, x, y, ring, f, ink)
        ry = max(ry, 1.5)
        cv.shape(cv.ellipse_mask(x, y, ring, ry), fill=1 - ink, edge=ink)
        u = round(x + f.gaze_x * max(ring - 1.6, 0.6))
        v = round(y + f.gaze_y * max(ry - 1.6, 0.4))
        big = ring >= 3 and ry >= 2.5
        cv.box(u - big, v - big, u, v, fill=ink, edge=ink)
        return None
    if opened < 0.15:
        return _shut(cv, x, y, w / 2 + 1, f, ink)
    hh = max(1, round(h * opened))
    x0 = math.floor(x - (w - 1) / 2 + 0.5) + round(f.gaze_x * reach)
    y0 = math.floor(y - (hh - 1) / 2 + 0.5) + round(f.gaze_y * reach * 0.7)
    cv.box(x0, y0, x0 + w - 1, y0 + hh - 1, fill=ink, edge=ink)
    return None


def _brow(cv, x, y, side, f, half=2.5, ink=1, thick=1, slope=0.0):
    """A brow over an eye; `side` is -1 for the picture's left eye."""
    _, up, tilt = _side(f, side)
    pts = []
    for t in (-1, -0.5, 0, 0.5, 1):
        dx = -side * t * half
        bend = f.brow_curve * 0.8 * (1 - t * t)
        pts.append((x + dx, y - 1.7 * up + tilt * 1.3 * t - bend + dx * slope))
    cv.line(pts, ink, thick)


def _mouth(cv, x, y, f, half=4.0, ink=1, slope=0.0, gape=3.0, thick=1):
    """A line that smiles and frowns, and opens into a dark shape."""
    hw = max(1.0, half * (0.45 + 0.75 * f.width))
    amp = f.curve * min(2.4, 0.6 * hw)

    def top(t):
        return y + amp * ((1 - t * t) - 0.5) - f.skew * 0.3 * hw * t + t * hw * slope

    if f.open < 0.2:
        cv.line([(x + t * hw, top(t)) for t in np.linspace(-1, 1, 9)], ink, thick)
        return
    t = np.clip((cv._xs - x) / hw, -1, 1)
    low = top(t) + (0.6 + gape * f.open) * np.sqrt(1 - t * t)
    m = (np.abs(cv._xs - x) <= hw + 0.3) & (cv._ys >= top(t) - 0.5) & (cv._ys <= low + 0.5)
    cv.px[m] = ink


def _face(cv, f, p, gap=5.0, eye_y=-2.0, brow=3.5, mouth_y=6.0, half=4.0, ink=1, turn=1.5,
          brow_half=None, thick=1, gape=3.0, **eye):  # fmt: skip
    """Two eyes, two brows and a mouth about a frame's middle."""
    t = f.turn_x * turn
    (x0, y0), (x1, y1) = p(0, 0), p(1, 0)
    slope = (y1 - y0) / max(abs(x1 - x0), 1e-3)
    for s in (-1, 1):
        x, y = p(s * gap + t, eye_y + f.turn_y)
        _eye(cv, x, y, _side(f, s)[0], f, ink=ink, **eye)
        bx, by = p(s * gap + t, eye_y - brow + f.turn_y)
        _brow(cv, bx, by, s, f, brow_half or gap * 0.5, ink, thick, slope)
    mx, my = p(t + f.slide, mouth_y + f.turn_y)
    _mouth(cv, mx, my, f, half, ink, slope, gape)


# ---------------------------------------------------------------- side views


def _profile_hair(cv, r, p, head):
    """Hair on a head seen from the side (local +x is where the nose points)."""
    kind = r.pick("hair", ("bald", "crop", "bun", "long", "quiff"))
    if kind == "bald":
        return
    cut = [(-14, -15), (9, -15), (8, -9), (3, -8), (1, -3), (-2, -3), (-3, 3), (-14, 5)]
    hair = _mask([p(x, y) for x, y in cut]) & head
    if kind == "bun":
        hair |= cv.ellipse_mask(*p(-10, -8), 3.2, 3.2)
    if kind == "long":
        hair |= _mask([p(x, y) for x, y in ((-11, 0), (-3, 2), (-4, 18), (-12, 18))])
    if kind == "quiff":
        hair |= _mask([p(x, y) for x, y in ((0, -11), (10, -14), (9, -9), (5, -9))])
    cv.px[hair] = 1


@character("profile_head")
def _profile(cv, f, r):
    d = r.side("faces")
    p = _frame(f.cx - 2 * d, f.cy - 1, f.tilt * 0.2, 0.55 + 0.45 * f.sx, d)
    nose, chin = r.real("nose", 1.5, 4.5), r.real("chin", 0, 2)
    hook = r.real("hook", -1.5, 1.5)
    drop = 2.2 * f.open
    skull = [(-5, 40), (-5, 9), (-9, 5), (-10.5, -1), (-9, -7), (-5, -11), (1, -12.5), (6, -10)]
    brow_pt = [(8, -6), (8.5, -4), (7.5, -2)]
    snout = [(8 + nose, 2 + hook), (8, 3.5), (8.7, 5)]
    jaw = [(8.7, 7.5 + drop), (7.8, 9 + drop), (8 + chin, 11.5 + drop), (5, 13 + drop),
           (1.5, 12.5), (1, 40)]  # fmt: skip
    back = 3.5 + 2 * f.width
    lip = (8 - back, 6.2 + drop * 0.5 - 1.6 * f.curve)
    pts = [*skull, *brow_pt, *snout, (7.5, 6.2), lip, (7.5, 6.2 + drop * 0.4), *jaw]
    head = _mask([p(x, y) for x, y in pts])
    _cut(cv, head)
    if f.open >= 0.2:
        cv.poly([p(8.7, 5.4), p(*lip), p(8.7, 7 + drop)], fill=1)
    else:
        cv.line([p(8.2, 6.2), p(*lip)])
    _profile_hair(cv, r, p, head)
    if r.chance("beard", 0.25):
        lx, ly = _local(cv, p)
        cv.shade(head & (ly > 8.5) & (ly < 14 + drop) & (lx > 1.5), 0.5)
    ex, ey = p(4.5, -3 + f.turn_y)
    _eye(cv, ex, ey, _side(f, -d)[0], f, w=2, h=3)
    _brow(cv, *p(5, -6.5), -d, f, half=2.5, thick=r.whole("brow", 1, 2))
    cv.art(*p(-2.5, 1), ".#.\n#..\n.#.", flip=d < 0, anchor="centre")


@character("three_quarter_head")
def _three_quarter(cv, f, r):
    d = r.side("faces")
    p = _std(f, 0.6)
    head = _mask(_blob(p, 10.5, 12.5, taper=-0.12))
    cheek = cv.ellipse_mask(*p(d * 8.5, 3), 3, 4)
    cv.shape(head | cheek)
    cv.oval(*p(-d * 10, 1), 2, 3)
    cv.px[head & ~cv.ellipse_mask(*p(-d * 10.5, 1), 1.2, 2.2) & cv.ellipse_mask(
        *p(-d * 10, 1), 2, 3)] = 0  # fmt: skip
    lx, ly = _local(cv, p)
    part = r.real("part", -10, -5)
    hair = (head | cheek) & ((ly < part + 0.25 * lx * d) | (lx * d < -6.5) & (ly < 0))
    if r.chance("hair", 0.85):
        cv.px[hair] = 1
    near, far = -d * 2 + d * 1, d * 6.5
    for x, s, w in ((near, -d, 2), (far, d, 1)):
        ex, ey = p(x, -2)
        _eye(cv, ex, ey, _side(f, s)[0], f, w=w, h=3)
        _brow(cv, *p(x, -5.5), s, f, half=2.6 if w == 2 else 1.6)
    nx, ny = p(d * 4.5, 0)
    cv.art(nx, ny, "#.\n#.\n.#\n.#\n##", flip=d < 0, anchor="centre")
    _mouth(cv, *p(d * 3.5 + f.slide, 7), f, half=3.2)
    for x in (-3, 3):
        cv.line([p(x - d, 12), p(x - d, 20)])


# ---------------------------------------------------------------- proportions


@character("long_narrow_face", wants={"head_w": (0.3, 1.0)})
def _long_face(cv, f, r):
    p = _frame(f.cx, 15.5 + (f.cy - 15.5) * 0.3, f.tilt * 0.15, 1.0)
    rx = r.real("rx", 5.5, 7.5)
    head = _mask(_blob(p, rx, 13.5, taper=r.real("taper", -0.2, 0.05), sq=2.3))
    lx, ly = _local(cv, p)
    hair = r.pick("hair", ("flat", "curtains", "tall", "bald"))
    if hair == "curtains":
        cv.px[cv.ellipse_mask(*p(0, -3), rx + 3, 12) & (ly < 9)] = 1
    if hair == "tall":
        cv.px[_mask(_blob(_frame(*p(0, -13)), rx - 1, 5, sq=3))] = 1
    cv.shape(head)
    if hair in ("flat", "tall"):
        cv.px[head & (ly < -10.5)] = 1
    if hair == "curtains":
        cv.px[head & (ly < -11 + abs(lx))] = 1
    _face(cv, f, p, gap=3, eye_y=-5, brow=3, mouth_y=8, half=2.8, turn=0.8, w=2, h=3)
    nx, ny = p(f.turn_x * 0.8, 1)
    cv.art(nx, ny, "#.\n#.\n#.\n#.\n##", anchor="centre", flip=r.chance("nose"))
    if r.chance("goatee", 0.3):
        cv.shade(head & (ly > 10.5) & (abs(lx) < 2.5), 0.5)


@character("wide_low_face", wants={"head_h": (0.0, 0.6)})
def _wide_face(cv, f, r):
    p = _frame(15.5 + (f.cx - 15.5) * 0.3, f.cy + 1, f.tilt * 0.12, 1.0)
    ry = r.real("ry", 7.5, 9.5)
    head = _mask(_blob(p, 13.5, ry, sq=r.real("sq", 2.2, 3.2)))
    for s in (-1, 1):
        cv.oval(*p(s * 14, -1), 1.8, 2.5)
    cv.shape(head)
    lx, ly = _local(cv, p)
    hair = r.pick("hair", ("comb", "fringe", "tufts", "cap"))
    if hair == "comb":
        for i in range(3):
            cv.arc(*p(-2 + i * 2, -ry + 4 + i), 8, 4, 200, 320)
    if hair == "fringe":
        cv.px[head & (ly < -ry + 3 + (lx.astype(int) % 4 == 0))] = 1
    if hair == "tufts":
        cv.shade(head & (ly < -2) & (abs(lx) > 10), 0.5)
    if hair == "cap":
        cv.px[head & (ly < -ry + 2.5)] = 1
        cv.line([p(-14, -ry + 3), p(-5, -ry + 3)], thick=2)
    _face(cv, f, p, gap=6.5, eye_y=-1.5, brow=3, mouth_y=4.5, half=6, turn=2.5, w=2, h=3,
          gape=2.4)  # fmt: skip
    cv.line([p(f.turn_x * 2.5 - 1, 1.5), p(f.turn_x * 2.5 + 1, 1.5)])
    if r.chance("cheeks"):
        for s in (-1, 1):
            cv.shade(cv.ellipse_mask(*p(s * 10.5, 3), 1.8, 1.2), 0.5)


@character("square_jaw_face")
def _square_jaw(cv, f, r):
    p = _std(f, 0.7, s=0.5 + 0.5 * f.sx)
    w, j = r.real("w", 8.5, 10), r.real("jaw", 6, 9)
    pts = [(-w, -10), (w, -10), (w + 0.5, 4), (j, 11), (-j, 11), (-w - 0.5, 4)]
    head = _mask([p(x, y) for x, y in pts])
    for s in (-1, 1):
        cv.box(*p(s * (w + 1.5), -2), *p(s * (w - 1), 2))
        cv.line([p(s * 5, 11), p(s * 6, 20)])
    cv.shape(head)
    lx, ly = _local(cv, p)
    top = r.pick("top", ("flat", "crew", "side", "bald"))
    cv.px[head & (ly < -7.5) & (top == "flat")] = 1
    if top == "flat":
        cv.px[_mask([p(x, y) for x, y in ((-w, -13), (w, -13), (w, -8), (-w, -8))])] = 1
    if top == "crew":
        cv.shade(head & (ly < -7), 0.75)
    if top == "side":
        cv.px[head & (ly < -8 + 0.3 * lx)] = 1
    _face(cv, f, p, gap=4.5, eye_y=-2.5, brow=3, mouth_y=6, half=4, w=2, h=2,
          thick=2, brow_half=2.2)  # fmt: skip
    cv.art(*p(f.turn_x * 1.5, 2), "#.\n#.\n##", anchor="centre")
    if r.chance("stubble", 0.4):
        cv.shade(head & (ly > 8), 0.25)
    else:
        cv.set(*map(round, p(0, 9.5)))


@character("heart_face")
def _heart_face(cv, f, r):
    p = _std(f, 0.6, s=0.55 + 0.45 * f.sx)
    hair = r.pick("hair", ("lobes", "bob", "bun", "short"))
    if hair in ("lobes", "bob"):
        for s in (-1, 1):
            cv.disc(*p(s * 6, -7), 8 * (0.55 + 0.45 * f.sx))
        if hair == "bob":
            cv.px[_mask([p(x, y) for x, y in ((-13, -6), (13, -6), (12, 8), (-12, 8))])] = 1
    if hair == "bun":
        cv.disc(*p(0, -13), 4)
    head = _mask(_blob(p, 10.5, 12.5, taper=-0.5, sq=2.1))
    cv.shape(head)
    lx, ly = _local(cv, p)
    peak = r.real("peak", 0.6, 1.2)
    cv.px[head & (ly < -5.5 - np.minimum(abs(lx), 4) * peak)] = 1
    _face(cv, f, p, gap=4.5, eye_y=-2, brow=3.5, mouth_y=6, half=3, w=2, h=3)
    cv.line([p(f.turn_x * 1.5, 2.5), p(f.turn_x * 1.5 + 1, 2.5)])
    if r.chance("lashes"):
        for s in (-1, 1):
            x, y = map(round, p(s * 6.5 + f.turn_x * 1.5, -3.5))
            cv.set(x, y)


@character("tiny_face_big_head", wants={"head_w": (0.6, 1.0), "head_h": (0.6, 1.0)})
def _tiny_face(cv, f, r):
    p = _std(f, 0.5)
    kind = r.pick("kind", ("bald", "afro", "hood"))
    ox, oy = r.real("ox", -2, 2), r.real("oy", 0, 4)
    q = _frame(*p(ox, oy), f.tilt * 0.3)
    big = _mask(_blob(p, 14.5, 14.5, sq=2.0 if kind != "hood" else 2.4))
    if kind == "bald":
        for s in (-1, 1):
            cv.oval(*p(s * 14.5, 2), 1.5, 2.2)
        cv.shape(big)
    else:
        inner = cv.ellipse_mask(*q(0, 0), 6.5, 7)
        if kind == "afro":
            cv.px[big] = 1
            cv.shade(big & ~cv.ellipse_mask(*p(0, 0), 12.5, 12.5), 0.5)
        else:
            cv.shape(big)
            cv.shade(big & ~cv.ellipse_mask(*q(0, 0), 8.5, 9), 0.5)
            cv.px[cv.ellipse_mask(*q(0, 0), 8.5, 9) & ~inner] = 1
        cv.shape(inner)
    _face(cv, f, q, gap=2, eye_y=-1.5, brow=2.5, mouth_y=3, half=2.2, turn=1, w=1, h=2,
          brow_half=1.2, gape=2)  # fmt: skip


# ---------------------------------------------------------------- ages


def _wrinkles(cv, f, p, r, specs):
    for i in range(2):
        y = -8 - 2 * i - f.raise_l * 0.5
        cv.line([p(-4 + 2 * i, y), p(-1, y)])
        cv.line([p(1, y), p(3 - i, y)])
    for s in (-1, 1):
        if not specs:
            cv.line([p(s * 8, -3.5), p(s * 9, -4.5)])
            cv.line([p(s * 3.5, 0.5), p(s * 5.5, 0.5)])
        cv.line([p(s * 3, 3.5), p(s * 5, 6), p(s * 5, 7.5)])


@character("old_wrinkled_face")
def _old_face(cv, f, r):
    p = _std(f, 0.6, s=0.7 + 0.3 * f.sx)
    head = _mask(_blob(p, 11.5, 13, taper=r.real("sag", 0.0, 0.15), sq=2.3))
    for s in (-1, 1):
        cv.oval(*p(s * 11.5, 0), 2, 3.2)
    kind = r.pick("kind", ("tufts", "bun", "wisps", "bald"))
    if kind == "bun":
        cv.oval(*p(0, -14), 3.5, 3)
        cv.line([p(-2, -15), p(2, -13)])
    cv.shape(head)
    if kind == "tufts":
        for s in (-1, 1):
            cv.shade(cv.ellipse_mask(*p(s * 11.5, -6), 2.5, 3), 0.5)
    if kind == "wisps":
        for x in (-2, 0, 2):
            cv.line([p(x, -13), p(x * 1.8, -16)])
    specs = r.chance("specs", 0.4)
    _wrinkles(cv, f, p, r, specs)
    _face(cv, f, p, gap=4.5, eye_y=-2.5, brow=4 if specs else 3, mouth_y=7.5, half=3.2, w=2,
          h=2, ring=2.6 if specs else 0.0)  # fmt: skip
    if specs:
        cv.line([p(-1.5, -2.5), p(1.5, -2.5)])
    cv.art(*p(f.turn_x * 1.5, 2.5), "#.\n#.\n##", anchor="centre", flip=r.chance("nose"))


@character("baby_face")
def _baby(cv, f, r):
    p = _std(f, 0.6, s=0.6 + 0.4 * f.sx)
    head = _mask(_blob(p, 13, 12.5, taper=0.08))
    for s in (-1, 1):
        cv.oval(*p(s * 13, 3), 1.6, 2)
    top = r.pick("top", ("curl", "sprout", "bow", "bonnet"))
    if top == "bonnet":
        cv.shape(_mask(_blob(p, 14.5, 14, sq=2.0)))
        for a in range(200, 345, 12):
            x, y = p(13.8 * math.cos(math.radians(a)), 13.3 * math.sin(math.radians(a)))
            cv.set(round(x), round(y), 0)
    cv.shape(head)
    if top == "curl":
        cv.art(*p(0, -11), ".##.\n#..#\n#.#.\n.#..", anchor="centre", clear=0,
               flip=r.chance("flip"))  # fmt: skip
    if top == "sprout":
        for x in (-2, 0, 2):
            cv.line([p(0, -12), p(x * 1.5, -16)])
    if top == "bow":
        cv.art(*p(r.pick("bow", (-6, 6)), -12), "#...#\n##.##\n#####\n##.##\n#...#",
               anchor="centre", clear=1)  # fmt: skip
    _face(cv, f, p, gap=5, eye_y=2, brow=4, mouth_y=7.5, half=2.4, w=3, h=3, brow_half=1.5,
          gape=2.5)  # fmt: skip
    cv.set(*map(round, p(f.turn_x * 1.5, 5)))
    for s in (-1, 1):
        cv.shade(cv.ellipse_mask(*p(s * 9, 6), 2, 1.5), 0.5)


# ---------------------------------------------------------------- croppings

NOSES = ("#..#\n.##.", "#.\n#.\n##", ".#.\n#.#", "#...#\n.###.")


@character("face_close_crop")
def _close_crop(cv, f, r):
    p = _frame(15.5 + f.at_x * 2, 14.5 + f.at_y * 1.5, f.tilt * 0.15, r.real("zoom", 1.0, 1.2))
    cv.line(_blob(p, 18, 21))
    lx, ly = _local(cv, p)
    top = r.pick("top", ("fringe", "bare", "curls", "sweep"))
    if top == "fringe":
        cv.px[ly < -12 + (lx.astype(int) % 5 < 2)] = 1
    if top == "curls":
        for x in range(-14, 15, 5):
            cv.disc(*p(x, -14), 3.2)
    if top == "sweep":
        cv.px[ly < -11 + 0.25 * lx * r.side("sweep")] = 1
    ring = r.real("eye", 3.2, 4.4)
    _face(cv, f, p, gap=7.5, eye_y=-2.5, brow=ring + 3, mouth_y=10, half=7, turn=2, ring=ring,
          thick=2, brow_half=4, gape=4)  # fmt: skip
    cv.art(*p(f.turn_x * 2, 4), r.pick("nose", NOSES), anchor="centre")
    if r.chance("freckles", 0.35):
        for x, y in ((-10, 3), (-8, 5), (-12, 5), (10, 3), (8, 5), (12, 5)):
            cv.set(*map(round, p(x, y)))


@character("face_peeping_up", wants={"at_y": (-0.2, 1.0)})
def _peeping(cv, f, r):
    rise = r.whole("rise", 0, 7) + round(r.wave(1))
    p = _frame(f.cx, 28 + 2 * f.at_y - rise, f.tilt * 0.3, 0.7 + 0.3 * f.sx)
    head = _mask(_blob(p, 12.5, 12.5, sq=r.real("sq", 2.0, 2.8)))
    top = r.pick("top", ("bald", "cap", "tuft", "bow", "curls"))
    if top == "curls":
        for x in (-9, -4.5, 0, 4.5, 9):
            cv.disc(*p(x, -10 + abs(x) * 0.35), 3.4)
    _cut(cv, head)
    lx, ly = _local(cv, p)
    if top == "cap":
        cv.px[head & (ly < -8.5 + 0.02 * lx * lx)] = 1
    if top == "tuft":
        for x in (-2, 0, 2):
            cv.line([p(0, -12.5), p(x * 1.5, -16)])
    if top == "bow":
        cv.art(*p(r.pick("bow", (-6, 6)), -12), "#...#\n##.##\n#####\n##.##\n#...#",
               anchor="centre", clear=1)  # fmt: skip
    _face(cv, f, p, gap=5, eye_y=-3, brow=5, mouth_y=6, half=4, ring=r.pick("ring", (0, 2.8)),
          w=2, h=3)  # fmt: skip
    cv.line([p(f.turn_x * 1.5, 2), p(f.turn_x * 1.5 + 1, 2)])


@character("head_back_laughing")
def _head_back(cv, f, r):
    """Seen from below the chin: a big jaw, nostrils, a wide mouth, and eyes far up and small."""
    bob = round(r.wave(1)) if f.open > 0.3 else 0
    p = _frame(f.cx, f.cy - 2 + bob, f.tilt * 0.3, 0.7 + 0.3 * f.sx)
    neck = _mask([p(-7, 6), p(7, 6), p(9, 22), p(-9, 22)])
    cv.shape(neck)
    for s in (-1, 1):
        cv.line([p(s * 18, 19), p(s * 8.5, 16)])
    if r.chance("apple", 0.6):
        cv.arc(*p(0, 15), 2, 1.5, 200, 340)
    hair = r.pick("hair", ("fringe", "bald", "spikes", "long"))
    if hair == "long":
        for s in (-1, 1):
            cv.px[_mask([p(s * 8, -9), p(s * 12, -6), p(s * 14, 10), p(s * 10, 4)])] = 1
    if hair == "spikes":
        for x in range(-6, 7, 3):
            cv.line([p(x, -8), p(x * 1.4, -12)])
    head = _mask(_blob(p, 11.5, 9.5, taper=0.3, sq=2.4))
    cv.shape(head)
    _, ly = _local(cv, p)
    if hair in ("fringe", "long"):
        cv.px[head & (ly < -8)] = 1
    for s in (-1, 1):
        x, y = map(round, p(s * 4.5 + f.turn_x, -5.5))
        if _side(f, s)[0] < 0.25 or f.curve > 0.3:
            cv.line([(x - 1, y), (x, y - 1), (x + 1, y)])
        else:
            cv.line([(x - 1, y), (x + 1, y)])
        cv.box(
            *map(round, p(s * 1.6 + f.turn_x - 0.5, -2.5)),
            *map(round, p(s * 1.6 + f.turn_x + 0.5, -2)),
            1,
        )
    _mouth(cv, *p(f.slide, 1), f, half=7, gape=4.5)
    if f.open > 0.45:
        mx, my = map(round, p(f.slide, 1))
        cv.line([(mx - 3, my), (mx + 3, my)], 0)
    cv.arc(*p(0, 3), 9.5, 3.5, 20, 160)
    under = head & (ly > 3.5 + 3.5 * np.sqrt(np.clip(1 - (_local(cv, p)[0] / 9.5) ** 2, 0, 1)))
    cv.shade(under & (cv.px == 0), r.pick("under", (0.25, 0.25, 0.0)))
    if f.open > 0.3 and r.chance("ha", 0.7):
        for s in (-1, 1):
            x, y = map(round, p(s * 13, -9 - bob))
            cv.line([(x, y), (x + s * 2, y - 2)])
            cv.line([(x + s, y + 3), (x + s * 3, y + 2)])


@character("head_bowed_from_above")
def _head_bowed(cv, f, r):
    p = _std(f, 0.5, s=0.65 + 0.35 * f.sx)
    cv.arc(*p(0, 17), 16, 7, 180, 360)
    head = _mask(_blob(p, 11.5, 13, taper=-0.22))
    cv.shape(head)
    crown = head & cv.ellipse_mask(*p(0, -5), 13, 9.5 + r.real("low", 0, 1.5))
    kind = r.pick("kind", ("parting", "whorl", "patch", "bun", "crew"))
    if kind == "crew":
        cv.shade(crown, 0.75)
    else:
        cv.px[crown] = 1
    if kind == "parting":
        x = r.real("part", -4, 4)
        cv.line([p(x, -13), p(x * 0.6, 3)], ink=0)
    if kind == "whorl":
        cv.arc(*p(0, -5), 3, 2.5, 0, 270, ink=0)
        cv.arc(*p(1, -5), 6, 5, 180, 330, ink=0)
    if kind == "patch":
        cv.oval(*p(0, -6), 5, 4, fill=0, edge=None)
    if kind == "bun":
        cv.oval(*p(0, -7), 4, 3.5, fill=1, edge=0)
    _face(cv, f, p, gap=4, eye_y=6.5, brow=2, mouth_y=11, half=2.4, w=2, h=2, turn=1, gape=1.6,
          brow_half=2.2)  # fmt: skip
    cv.set(*map(round, p(f.turn_x, 9)))


# ---------------------------------------------------------------- light and line


@character("face_half_in_shadow")
def _half_shadow(cv, f, r):
    p = _std(f, 0.6)
    head = _mask(_blob(p, 12.5, 13.5, taper=r.real("taper", -0.2, 0.05), sq=2.2))
    for s in (-1, 1):
        cv.oval(*p(s * 12.5, 0), 1.8, 2.6)
    cv.shape(head)
    lx, ly = _local(cv, p)
    if r.chance("hair", 0.6):
        cv.px[head & (ly < -9 + 0.15 * lx * r.side("part"))] = 1
    _face(cv, f, p, gap=5, eye_y=-2, brow=3.5, mouth_y=6.5, half=4.5, w=2, h=3)
    cv.art(*p(f.turn_x * 1.5, 2.5), "#.\n#.\n##", anchor="centre")
    d = r.side("dark")
    dark = lx * d > r.real("edge", -1.5, 2.5) + r.real("slant", -0.3, 0.3) * ly
    kind = r.pick("kind", ("head", "scene", "scene"))
    cv.invert(dark & (head | (kind == "scene")))


@character("woodcut_face")
def _woodcut(cv, f, r):
    p = _std(f, 0.5, s=0.75 + 0.25 * f.sx)
    cv.px[:] = 1
    ground = r.pick("ground", ("black", "rays", "bars"))
    if ground == "rays":
        for a in range(0, 360, 20):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            cv.line([p(13 * c, 14 * s), p(30 * c, 30 * s)], ink=0)
    if ground == "bars":
        cv.px[(cv._ys.astype(int) % 4 == 1)] = 0
    lx, ly = _local(cv, p)
    cv.px[cv.ellipse_mask(*p(0, 0), 13.5, 15)] = 1
    head = _mask(_blob(p, 10.5, 12.5, taper=-0.15, sq=2.6))
    neck = (abs(lx) < 4.5) & (ly > 8)
    face = (head | neck) & (ly > -8 + np.sin(lx * 1.3) * 1.2 * r.chance("jag"))
    cv.px[face] = 0
    d = r.side("light")
    hatch = ((cv._xs + cv._ys * d).astype(int) % 3 == 0) & (lx * d > 5)
    cv.px[face & (hatch | (neck & ~head & (lx * d > -1)))] = 1
    _face(cv, f, p, gap=4.5, eye_y=-2, brow=3.5, mouth_y=6.5, half=4, w=3, h=3, thick=2,
          brow_half=3, gape=3.5)  # fmt: skip
    nx, ny = p(f.turn_x * 1.5 + d, 2)
    cv.art(nx, ny, "#..\n##.\n###\n###", anchor="centre", flip=d < 0)
    for s in (-1, 1):
        cv.line([p(s * 7.5, 4), p(s * 6, 8)])


@character("single_line_face")
def _single_line(cv, f, r):
    p = _std(f, 0.6)
    kind = r.pick("kind", ("spiral", "brow_nose", "hook"))
    a0 = r.real("start", 0, 360)
    if kind == "spiral":
        cv.arc(*p(0, 0), 13 * f.sx, 13.5 * f.sx, a0, a0 + r.real("sweep", 250, 320))
    if kind == "hook":
        d = r.side("hook")
        cv.arc(*p(0, 0), 13 * f.sx, 13.5 * f.sx, -90, -90 + d * 265)
        cv.line([p(-d * 12.9, -0.5), p(-d * 16, 1.5), p(-d * 13, 3)])
    s = r.side("nose")
    up = _side(f, -s)[1]
    if kind == "brow_nose":
        cv.line(
            [p(-s * 7, -6.5 - 1.7 * up), p(-s * 2, -7 - 1.7 * up), p(0, -5), p(0, 2), p(s * 2, 2)]
        )
        _brow(cv, *p(s * 4.5, -6.5), s, f, half=2.5)
        cv.arc(*p(0, 2), 14 * f.sx, 12 * f.sx, 30, 150)
    else:
        for e in (-1, 1):
            _brow(cv, *p(e * 4.5 + f.turn_x * 1.5, -6.5), e, f, half=2.5)
        cv.line([p(f.turn_x * 1.5, -1), p(f.turn_x * 1.5, 2), p(f.turn_x * 1.5 + s * 1.5, 2)])
    w = r.whole("eye", 1, 2)
    for e in (-1, 1):
        _eye(cv, *p(e * 4.5 + f.turn_x * 1.5, -3), _side(f, e)[0], f, w=w, h=2)
    _mouth(cv, *p(f.turn_x * 1.5, 6.5), f, half=4.5, gape=2.5)


def _accent(cv, f, p, r, t):
    kind = r.pick("accent", ("moustache", "freckles", "mole", "lashes", "ears", "fringe"))
    if kind == "moustache":
        cv.art(*p(t, 4.5), ".###.###.\n###...###\n#.......#", anchor="centre")
    if kind == "freckles":
        for x, y in ((-7, 2), (-5, 3), (-9, 3), (7, 2), (5, 3), (9, 3)):
            cv.set(*map(round, p(x + t, y)))
    if kind == "mole":
        cv.box(*map(round, p(t + 5 * r.side("mole"), 5)), *map(round, p(t + 5 * r.side("mole"), 5)))
    if kind == "lashes":
        for s in (-1, 1):
            for k in (0, 1):
                x, y = p(s * (7.5 + k) + t, -4 - k)
                cv.line([(x, y), (x + s, y - 1)])
    if kind == "ears":
        for s in (-1, 1):
            cv.art(*p(s * 12 + t, -1), "#.\n.#\n.#\n.#\n#.", flip=s < 0, anchor="centre")
    if kind == "fringe":
        for x in (-5, 0, 5):
            cv.arc(*p(x, -9), 5, 4, 200, 290)


@character("features_only_face")
def _features_only(cv, f, r):
    p = _std(f, 0.8)
    t = f.turn_x * 2
    ring = r.pick("ring", (0, 0, 2.6, 3.4))
    _face(cv, f, p, gap=5, eye_y=-3, brow=ring + 2.5 if ring else 4, mouth_y=8, half=5.5, turn=2,
          ring=ring, w=r.whole("w", 2, 3), h=r.whole("h", 3, 4), thick=r.whole("brow", 1, 2),
          gape=3.5)  # fmt: skip
    _accent(cv, f, p, r, t)
    cv.art(*p(t, 2), r.pick("nose", NOSES), anchor="centre")


# ---------------------------------------------------------------- small people

HAIR = ("cap", "bald", "curls", "bun", "side", "long")


def _person(cv, f, r, p, key="", rx=7.5, ry=8.5, hair=None):
    """A small plain head with hair, for scenes; gives back its pixels."""
    k = rx / 7.5
    hair = hair or r.pick(f"hair{key}", HAIR)
    if hair == "long":
        cv.px[_mask(_blob(_frame(*p(0, 1.5)), rx + 2, ry + 2.5))] = 1
    if hair == "bun":
        cv.disc(*p(0, -ry - 1), 3 * k)
    if hair == "curls":
        for a in range(170, 371, 25):
            cv.disc(*p(rx * math.cos(math.radians(a)), ry * math.sin(math.radians(a))), 2.4 * k)
    head = _mask(_blob(p, rx, ry, taper=r.real(f"taper{key}", -0.2, 0.05)))
    _cut(cv, head)
    lx, ly = _local(cv, p)
    if hair in ("cap", "long", "bun"):
        cv.px[head & (ly < -ry * 0.55)] = 1
    if hair == "side":
        cv.px[head & (ly < -ry * 0.6 + 0.3 * lx * r.side(f"part{key}"))] = 1
    big = k > 1.2
    _face(cv, f, p, gap=3 * k, eye_y=-1.5 * k, brow=max(2.5, 2.5 * k), mouth_y=4.2 * k,
          half=2.6 * k, w=1 + big, h=2 + big, brow_half=1.5 * k, gape=2 * k, turn=1)  # fmt: skip
    t = f.turn_x
    cv.line([p(t, 1.2 * k), p(t + 1, 1.2 * k)])
    return head


def _clothes(cv, r, body, bx):
    kind = r.pick("clothes", ("tee", "suit", "turtle", "stripes", "dots"))
    ys = cv._ys.astype(int)
    if kind == "tee":
        cv.arc(bx, 18, 4, 2.5, 0, 180)
    if kind == "suit":
        cv.px[body] = 1
        cv.poly([(bx - 4, 17.5), (bx + 4, 17.5), (bx, 27)], fill=0, edge=0)
        cv.line([(bx, 21), (bx, 31)], thick=2 if r.chance("tie") else 1)
    if kind == "turtle":
        cv.box(bx - 4, 15, bx + 4, 19)
        for x in (-2, 0, 2):
            cv.line([(bx + x, 16), (bx + x, 18)])
    if kind == "stripes":
        cv.px[body & (ys % 3 == 0) & (ys > 20)] = 1
    if kind == "dots":
        cv.shade(body & (ys > 19), 0.25)
    return kind


@character("bust_shoulders", wants={"head_w": (0.0, 0.4), "head_h": (0.0, 0.4),
                                    "at_y": (-1.0, -0.4)})  # fmt: skip
def _bust(cv, f, r):
    cy = 9.5 + 0.4 * (f.cy - 12)
    p = _frame(f.cx, cy, f.tilt * 0.4)
    bx = 15.5 + (f.cx - 15.5) * 0.6
    w = r.real("broad", -2, 2)
    body = _mask([(bx - 4, 17), (bx + 4, 17), (bx + 13 + w, 21), (bx + 15 + w, 40),
                  (bx - 15 - w, 40), (bx - 13 - w, 21)])  # fmt: skip
    hair = r.pick("hair", HAIR)
    if hair == "long":
        cv.px[_mask(_blob(_frame(*p(0, 4)), 10, 12, sq=2.6))] = 1
    _cut(cv, body)
    if _clothes(cv, r, body, bx) != "turtle":
        neck = _mask([p(-2.5, 6), p(2.5, 6), (bx + 3, 18), (bx - 3, 18)])
        cv.px[neck] = 0
        cv.line([p(-2.5, 6), (bx - 3, 18)])
        cv.line([p(2.5, 6), (bx + 3, 18)])
    _person(cv, f, r, p, hair=hair)


@character("cheek_to_cheek_pair")
def _pair(cv, f, r):
    y = 15 + f.at_y * 3
    lean = r.real("lean", 0.2, 0.38)
    front = r.side("front")
    for s in (-front, front):
        x = 15.5 + s * 6.3 + f.at_x * 1.5
        cv.arc(x + s * 2, 31, 9, 6, 180, 360)
    for s in (-front, front):
        p = _frame(15.5 + s * 6.3 + f.at_x * 1.5, y + (s == front), -s * lean + f.tilt * 0.15)
        _person(cv, f, r, p, key=str(s), ry=r.real(f"ry{s}", 8, 9))


# ---------------------------------------------------------------- seen through things


def _glass(cv, r):
    """Where a window lets you see, after drawing its frame."""
    kind = r.pick("window", ("porthole", "sash", "arch"))
    if kind == "porthole":
        cv.disc(15.5, 15.5, 15.6)
        for a in range(0, 360, 45):
            x, y = 15.5 + 13.6 * math.cos(math.radians(a)), 15.5 + 13.6 * math.sin(math.radians(a))
            cv.set(round(x), round(y), 0)
        return cv.ellipse_mask(15.5, 15.5, 11.6, 11.6)
    hole = (cv._xs >= 5) & (cv._xs <= 26) & (cv._ys <= 26)
    if kind == "arch":
        hole &= (cv._ys >= 12) | cv.ellipse_mask(15.5, 12, 11, 10.5)
        cv.px[(cv._xs + 2 * (cv._ys.astype(int) // 3 % 2)).astype(int) % 6 == 0] = 1
        cv.px[cv._ys.astype(int) % 3 == 0] = 1
    else:
        hole &= cv._ys >= 3
    q = np.pad(hole, 2)
    grown = q[2:-2, 2:-2] | q[:-4, 2:-2] | q[4:, 2:-2] | q[2:-2, :-4] | q[2:-2, 4:]
    cv.px[grown] = 1
    cv.box(1, 27, 30, 30, fill=0)
    return hole


@character("face_through_window")
def _window(cv, f, r):
    hole = _glass(cv, r)
    layer = Pen(32)
    p = _frame(15.5 + f.at_x * 3, 17 + f.at_y * 2, f.tilt * 0.3)
    layer.arc(*p(0, 16), 13, 6, 180, 360)
    _person(layer, f, r, p, rx=9, ry=10)
    if r.chance("curtain"):
        d = r.side("curtain_side")
        sway = round(r.wave(1))
        drape = (cv._xs - 15.5) * d > 4 + sway + (cv._ys - 3) * 0.25
        layer.shade(drape, 0.5)
    if r.chance("bar"):
        layer.px[r.whole("bar_y", 5, 7)] = 1
    cv.px[hole] = layer.px[hole]
    gx, gy = r.pick("glint", ((7, 9), (21, 23), (20, 9)))
    cv.line([(gx, gy + 3), (gx + 3, gy)])
    cv.line([(gx + 2, gy + 3), (gx + 3, gy + 2)])


@character("face_at_door_gap")
def _door(cv, f, r):
    d = r.side("hinge")
    g, x0 = r.whole("gap", 7, 11), r.whole("x", 8, 13)
    x1 = x0 + g - 1
    edge, jamb = (x1 + 1, x0 - 1) if d > 0 else (x0 - 1, x1 + 1)
    gap = (cv._xs >= x0) & (cv._xs <= x1)
    layer = Pen(32)
    mid = (x0 + x1) / 2
    p = _frame(mid + d * 3.5 + f.at_x, 15 + f.at_y * 2, f.tilt * 0.2, 1.1)
    _person(layer, f, r, p, rx=11, ry=12, hair=r.pick("hair", ("cap", "bald", "side", "long")))
    layer.line([p(-3, 12), p(-3, 30)])
    cv.px[gap] = layer.px[gap]
    door = (cv._xs - edge) * d >= 0
    cv.px[door] = 1
    if r.chance("panel"):
        cv.box(edge + d * 4, 3, edge + d * 30, 13, fill=None, edge=0)
        cv.box(edge + d * 4, 17, edge + d * 30, 40, fill=None, edge=0)
    cv.disc(edge + d * 2, 16 + r.whole("knob", -1, 4), 1.2, ink=0)
    cv.line([(jamb, 0), (jamb, 31)])
    cv.line([(jamb - d * 2, 0), (jamb - d * 2, 31)])
    if r.chance("fingers", 0.6):
        y = r.whole("hand", 19, 23)
        for i in range(3):
            cv.box(edge - d, y + 3 * i, edge + d * 2, y + 3 * i + 1, fill=0)


# ---------------------------------------------------------------- turned round


@character("upside_down_face")
def _upside_down(cv, f, r):
    layer = Pen(32)
    p = _frame(15.5 - (f.cx - 15.5) * 0.6, 15 - f.at_y * 2, f.tilt * 0.2)
    sway = round(r.wave(1.5))
    kind = r.pick("kind", ("strands", "mass", "tails", "tuft"))
    if kind == "mass":
        layer.px[_mask([p(-9, -3), p(-6 + sway, -17), p(6 + sway, -17), p(9, -3)])] = 1
    if kind == "tails":
        for s in (-1, 1):
            layer.line([p(s * 7, -5), p(s * 10 + sway * 0.5, -11), p(s * 9 + sway, -16)], thick=2)
    for s in (-1, 1):
        layer.line([p(s * 2.5, 8), p(s * 3, 12.5), p(s * 16, 15)])
    _person(layer, f, r, p, rx=8.5, ry=9.5, hair="bald")
    if kind in ("strands", "tuft"):
        for x in (-6, -3, 0, 3, 6) if kind == "strands" else (-1, 0, 1):
            layer.line([p(x, -9), p(x * 1.3 + sway * 0.5, -13), p(x * 1.4 + sway, -17)])
    cv.px[:] = layer.px[::-1, ::-1]


@character("face_lying_sideways")
def _lying(cv, f, r):
    k = r.side("way")
    layer = Pen(32)
    p = _frame(15.5 + 2.5 * k, 13, f.tilt * 0.3 + r.real("loll", -0.15, 0.15))
    head = _mask(_blob(p, 11, 12, taper=r.real("taper", -0.15, 0.05)))
    hair = r.pick("hair", ("cap", "bald", "side", "tuft"))
    layer.shape(head)
    lx, ly = _local(layer, p)
    if hair == "cap":
        layer.px[head & (ly < -8.5)] = 1
    if hair == "side":
        layer.px[head & (ly < -8.5 + 0.3 * lx * r.side("part"))] = 1
    if hair == "tuft":
        layer.line([p(-1, -12), p(-2, -15)])
        layer.line([p(1, -12), p(2, -15)])
    _face(layer, f, p, gap=5, eye_y=-2.5, brow=4, mouth_y=6, half=5.5, w=3, h=3, gape=3.5,
          brow_half=2.5, turn=1)  # fmt: skip
    pillow = _mask(_blob(_frame(15.5, 27), 15, 5, sq=4))
    cv.shape(pillow)
    cv.px[np.rot90(head | (layer.px > 0), k)] = 0
    cv.px[np.rot90(layer.px, k) > 0] = 1
    side = (cv._xs - 15.5) * k
    blanket = (side > 6.5 + np.sin(cv._ys * 0.9)) & (cv._ys > 9 - (side - 6) * 0.5)
    _cut(cv, blanket)
    tone = r.pick("blanket", ("stripes", 0.25, 0.5, "plain"))
    inside = blanket & (cv.px == 0)
    if tone == "stripes":
        cv.px[inside & (cv._ys.astype(int) % 3 == 0)] = 1
    elif tone != "plain":
        cv.shade(inside, tone)


# ---------------------------------------------------------------- more heads


def _dark_hair(cv, r, p):
    kind = r.pick("hair", ("spikes", "afro", "bob", "tail", "brim", "none"))
    if kind == "spikes":
        for x in range(-8, 9, 4):
            cv.poly([p(x - 2.5, -8), p(x * 1.3, -15.5), p(x + 2.5, -8)], fill=1)
    if kind == "afro":
        cv.disc(*p(0, -3), 13.5)
    if kind == "bob":
        cv.px[_mask(_blob(p, 13, 13, sq=3))] = 1
    if kind == "tail":
        s = r.side("tail")
        cv.px[_mask(_blob(_frame(*p(s * 12, -2)), 3, 7))] = 1
        cv.disc(*p(s * 9, -9), 3)
    if kind == "brim":
        cv.box(*p(-13, -9), *p(13, -8), fill=1)
        cv.px[_mask(_blob(p, 9, 14, sq=3)) & (_local(cv, p)[1] < -8)] = 1


@character("silhouette_head")
def _silhouette(cv, f, r):
    p = _frame(f.cx, f.cy - 2, f.tilt * 0.25, 0.7 + 0.3 * f.sx)
    _dark_hair(cv, r, p)
    cv.px[_mask(_blob(p, 10, 11.5, taper=r.real("taper", -0.25, 0.1), sq=2.2))] = 1
    cv.px[_mask([p(-4, 8), p(4, 8), p(4.5, 15), p(15, 19), p(17, 40), p(-17, 40), p(-15, 19),
                 p(-4.5, 15)])] = 1  # fmt: skip
    for s in (-1, 1):
        cv.disc(*p(s * 10, 0), 2.2)
    _face(cv, f, p, gap=4.5, eye_y=-2, brow=3.5, mouth_y=6, half=3.6, ink=0,
          ring=r.pick("ring", (0, 0, 2.8)), w=2, h=3)  # fmt: skip
    if r.chance("collar"):
        cv.line([p(-5, 15.5), p(0, 19), p(5, 15.5)], ink=0)


@character("pear_jowly_head")
def _pear(cv, f, r):
    p = _std(f, 0.5, s=0.7 + 0.3 * f.sx)
    head = _mask(_blob(p, 11, 12.5, taper=r.real("pear", 0.22, 0.36), sq=2.2))
    for s in (-1, 1):
        cv.oval(*p(s * 9.5, -3), 1.6, 2.2)
    top = r.pick("top", ("bowler", "hairs", "flat", "bald"))
    cv.shape(head)
    _, ly = _local(cv, p)
    if top == "bowler":
        cv.px[cv.ellipse_mask(*p(0, -11), 6, 4.5) & (ly < -10.5)] = 1
        cv.line([p(-8.5, -10.5), p(8.5, -10.5)], thick=2)
    if top == "hairs":
        for x in (-2, 0, 2):
            cv.arc(*p(x, -12), 3, 2.5, 180, 300)
    if top == "flat":
        cv.px[head & (ly < -9.5)] = 1
    _face(cv, f, p, gap=3, eye_y=-4.5, brow=3, mouth_y=4.5, half=3.4, w=2, h=2, brow_half=1.8)
    cv.oval(*p(f.turn_x * 1.5, 0), 1.6, 1.4)
    for s in (-1, 1):
        cv.arc(*p(s * 7.5, 4.5), 3, 4.5, 90 - s * 70, 90 + s * 40)
    cv.arc(*p(0, 7.5), 5.5, 2.5, 25, 155)
    if r.chance("tie"):
        cv.art(*p(0, 13.5), "#...#\n##.##\n#####\n##.##\n#...#", anchor="centre", clear=1)


@character("headscarf_face")
def _headscarf(cv, f, r):
    p = _std(f, 0.5, s=0.7 + 0.3 * f.sx)
    drape = r.real("drape", 11, 15)
    cloth = _mask(_blob(p, 12.5, 13.5, sq=2.2))
    cloth |= _mask([p(-12, 0), p(12, 0), p(drape, 22), p(-drape, 22)])
    _cut(cv, cloth)
    lx, ly = _local(cv, p)
    weave = r.pick("weave", ("black", "tone", "stripes", "dots", "plain"))
    inside = cloth & (cv.px == 0)
    if weave == "black":
        cv.px[cloth] = 1
    if weave == "tone":
        cv.shade(inside, 0.5)
    if weave == "stripes":
        cv.px[inside & ((lx + ly).astype(int) % 4 == 0)] = 1
    if weave == "dots":
        cv.shade(inside, 0.25)
    q = _frame(*p(0, 0.5), f.tilt * 0.3, 0.7 + 0.3 * f.sx)
    face = _mask(_blob(q, 7.5, 8.5, taper=-0.1))
    cv.shape(face)
    if weave == "black":
        cv.px[face & ~cv.ellipse_mask(*q(0, 0), 6.6, 7.6)] = 0
    _face(cv, f, q, gap=3.2, eye_y=-1.5, brow=3, mouth_y=4.5, half=2.8, w=2, h=2, turn=1,
          brow_half=1.7, gape=2.2)  # fmt: skip
    cv.line([q(f.turn_x, 1.5), q(f.turn_x + 1, 1.5)])
    if r.chance("knot"):
        cv.art(*p(0, 11), "#...#\n##.##\n#####\n##.##\n#...#", anchor="centre", clear=1)
    else:
        cv.line([p(-3, 9.5), p(0, 14), p(1, 22)], ink=1 if weave != "black" else 0)
