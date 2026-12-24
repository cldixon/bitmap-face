"""
Pastimes: faces of people busy with something -- music, sport, craft, play.

Most drawings ask for a smaller head pushed to one side or edge (`wants`), and
put the thing in the room that leaves. `_room` says which side that is, so the
same code serves a head on the left or on the right.
"""

from __future__ import annotations

import math

import numpy as np

from bitmap_face.drawn.kit import character, prop

RIGHT = {"at_x": (-1.0, -0.8), "head_w": (0.0, 0.3)}  # the head goes left: room on the right
LEFT = {"at_x": (0.8, 1.0), "head_w": (0.0, 0.3)}
BELOW = {"at_y": (-1.0, -0.8), "head_h": (0.0, 0.3)}
ABOVE = {"at_y": (0.8, 1.0), "head_h": (0.0, 0.3)}

FIST = """
 ###
#.#.#
#...#
 ###
"""
NOTE = """
 #
 ##
 # #
##
##
"""
NOTES = """
 #####
 #...#
 #...#
##..##
##..##
"""


# -- helpers -----------------------------------------------------------------


def _room(f) -> tuple[int, int, int]:
    """The roomier side (-1 left, 1 right), the head's edge there, and the picture's."""
    s = 1 if f.cx <= 15.5 else -1
    return s, round(f.cx + s * f.rx), 31 if s > 0 else 0


def _chin(f) -> int:
    return round(f.cy + f.ry)


def _top(f) -> int:
    return round(f.cy - f.ry)


def _rod(cv, points, thick: int = 1) -> None:
    """A stick in front of things: a line with paper either side."""
    cv.line(points, ink=0, thick=3)
    cv.line(points, thick=thick)


def _fist(cv, x, y) -> None:
    cv.art(x, y, FIST, clear=1, anchor="centre")


def _dark(text: str) -> str:
    return text.replace(".", "#")


def _hollow(text: str) -> str:
    """The same art as an outline: ink with ink on all four sides becomes paper."""
    rows = text.strip("\n").split("\n")
    w = max(map(len, rows))
    g = [row.ljust(w) for row in rows]

    def ink(i, j):
        return 0 <= i < len(g) and 0 <= j < w and g[i][j] == "#"

    def cell(i, j):
        inside = all(ink(i + a, j + b) for a, b in ((0, 1), (0, -1), (-1, 0), (1, 0)))
        return "." if inside else g[i][j]

    return "\n".join("".join(cell(i, j) for j in range(w)) for i in range(len(g)))


def _free(f, x: float, y: float, pad: int = 2) -> bool:
    """Whether a small thing at (x, y) is on the paper and clear of the head."""
    x, y = round(x), round(y)
    if not (pad <= x < 32 - pad and pad <= y < 32 - pad):
        return False
    return not f.head[y - pad : y + pad + 1, x - pad : x + pad + 1].any()


def _notes(cv, f, r, x: float, y: float, s: int = 1) -> None:
    """Two notes drifting up from (x, y), where there is room for them."""
    for i in range(2):
        t = (r.beat + i / 2) % 1.0
        nx, ny = x + s * (i * 5 + round(2 * t)), y - i * 3 - round(4 * t)
        if _free(f, nx, ny, 3):
            cv.art(nx, ny, NOTES if r.chance(f"pair{i}", 0.3) else NOTE, anchor="centre")


def _person(cv, f, x: int, y: int, rad: float) -> None:
    """A small head for a whole figure: the same expression in far fewer pixels."""
    cv.oval(x + 0.5, y, rad, rad)
    gx = round(f.gaze_x)
    for ex, open_ in ((x - 2 + gx, f.open_l), (x + 2 + gx, f.open_r)):
        if open_ > 0.3:
            cv.box(ex, y - 2, ex + 1, y - 1, fill=1)
        else:
            cv.line([(ex, y - 1), (ex + 1, y - 1)])
    c, my = round(f.curve), y + 3
    if f.open > 0.3:
        cv.box(x - 1, my - 1, x + 2, my - 1 + round(2 * f.open), fill=1)
    else:
        cv.line([(x - 2, my - c), (x - 1, my), (x + 2, my), (x + 3, my - c)])


def _helmet(cv, f, style: str, y: int | None = None) -> None:
    """A shell over the top of the head, down to row `y`."""
    y = f.at(15.5, 5)[1] if y is None else y
    dome = (cv.ellipse_mask(f.cx, f.cy, f.rx + 1, f.ry + 1) | f.head) & (cv._ys <= y)
    cv.shape(dome, fill=1 if style == "solid" else 0)
    cx = round(f.cx)
    if style == "solid":
        for dx in (-4, 0, 4):
            cv.line([(cx + dx, y - 4), (cx + dx, y - 3)], ink=0)
    elif style == "toned":
        cv.shade(dome & (cv._ys < y) & (abs(cv._xs - f.cx) < f.rx - 1), 0.5)
    else:
        cv.box(cx - 1, 0, cx + 1, y, fill=1)


def _pucker(cv, x: int, y: int, open_: float) -> None:
    """Lips set to blow: a dot, or a small ring when the mouth opens."""
    cv.art(x, y, " #\n#.#\n #" if open_ > 0.3 else "##", anchor="centre")


# -- music -------------------------------------------------------------------


@prop("flute_player", replaces=("mouth",))
def _flute(cv, f, r):
    mx, my = f.at(15.5, 22.5)
    s = r.side()
    _pucker(cv, mx, my - 1, f.open)
    n = r.whole("len", 16, 22)
    dark = r.chance("dark", 0.4)
    cv.box(mx - 4 * s, my, mx + s * n, my + 4, fill=0, edge=None)
    cv.box(mx - 3 * s, my + 1, mx + s * n, my + 3, fill=1 if dark else 0)
    cv.box(mx - 3 * s, my + 1, mx - 2 * s, my + 3, fill=1)
    step = r.whole("keys", 3, 4)
    pressed = int(r.beat * 4)
    for i in range(5, n - 1, step):
        cv.set(mx + s * i, my + 2, 0 if dark else 1)
        if (i // step) % 4 != pressed:
            cv.line([(mx + s * i, my), (mx + s * (i + 1), my)])
    _notes(cv, f, r, f.cx + s * (f.rx + 3), my - 8, s)


VIOLIN = """
  #####    ###
 #.....#  #...#
#.......##.....#
#...##...#.....#
#..............#
#...##...#.....#
#.......##.....#
 #.....#  #...#
  #####    ###
"""
VIOLIN_DARK = """
  #####    ###
 #######  #####
################
####..###.######
#...............
####..###.######
################
 #######  #####
  #####    ###
"""


@prop("violin_chin", wants=BELOW)
def _violin(cv, f, r):
    s = r.side()
    x, y = round(f.cx) - s * r.whole("in", 3, 6), min(27, _chin(f) + 4)
    end = (x + s * 22, y - r.whole("rise", 1, 4))
    _rod(cv, [(x + 7 * s, y), end], thick=2)
    cv.disc(end[0] - s, end[1], 1.5)
    art = VIOLIN if r.chance("light") else VIOLIN_DARK
    cv.art(x, y, art, flip=s < 0, anchor="centre", clear=1)
    d, lean = r.wave(2), r.whole("lean", 6, 9)  # the bow
    lo, hi = (x + s * (9 - d), 31), (x + s * (9 + lean - d), y - 10)
    _rod(cv, [lo, hi])
    cv.disc(hi[0], hi[1], 0.8)


@prop("trumpet_blast", replaces=("mouth",), wants=RIGHT)
def _trumpet(cv, f, r):
    s, _, b = _room(f)
    mx, my = f.at(15.5, 22.5)
    kind = r.pick("kind", ("trumpet", "trumpet", "bugle", "horn"))
    cv.arc(mx - 3 * s, my, 2 + round(2 * f.open), 3, 90, 270 if s > 0 else -90)  # a full cheek
    x0, x1 = mx + s, b - s * r.whole("bell", 4, 6)
    flare = r.whole("flare", 4, 5)
    if kind == "horn":
        cv.poly([(x0, my), (b, my - flare), (b, my + flare + 1), (x0, my + 1)], fill=0)
        for x in (x0 + 5 * s, b - 2 * s):  # two bands
            half = flare * abs(x - x0) / abs(b - x0)
            cv.line([(x, my - half), (x, my + half + 1)])
        return
    cv.box(x0 - s, my - 1, x1 + s, my + 2, fill=0, edge=None)
    cv.box(x0 + s, my, x1, my + 1, fill=1)
    cv.line([(x0, my - 1), (x0, my + 2)])
    cv.poly(
        [(x1, my), (b, my - flare), (b, my + flare + 1), (x1, my + 1)],
        fill=1 if r.chance("dark bell") else 0,
    )
    xm = (x0 + x1) // 2
    cv.box(xm - 3, my + 2, xm + 3, my + (5 if kind == "bugle" else 4), fill=0)
    if kind == "trumpet":
        down = int(r.beat * 3)
        for i in range(3):
            x = xm + 2 * (i - 1)
            cv.line([(x, my - (2 if i == down else 3)), (x, my - 1)])


def _guitar_body(cv, r, kind: str, x: int, y: int, s: int) -> None:
    cv.disc(x, y, 6.5, ink=0)
    if kind == "banjo":
        cv.oval(x, y, 5.5, 5.5)
        cv.shade(cv.ellipse_mask(x, y, 4, 4), 0.25)
        cv.oval(x, y, 4.4, 4.4, fill=None)
    elif kind == "pale":
        cv.shape(cv.ellipse_mask(x, y, 5.4, 5.4) | cv.ellipse_mask(x + 5 * s, y - 1, 3.8, 3.8))
        cv.disc(x + 3 * s, y - 1, 1.8)
        cv.line([(x - 2 * s, y - 1), (x - 2 * s, y + 2)])
    else:
        cv.disc(x, y, r.real("lower", 4.8, 5.6))
        cv.disc(x + 5 * s, y - 1, 3.8)
        cv.disc(x + 3 * s, y - 1, 1.8, ink=0)


@prop("guitar_strum", wants=BELOW)
def _guitar(cv, f, r):
    s = r.side()
    cx, y = round(f.cx), min(_chin(f) + 2, 26)
    bx = cx - s * r.whole("body", 5, 8)
    end = (cx + 17 * s, y - r.whole("rise", 5, 9))
    kind = r.pick("kind", ("classic", "classic", "banjo", "pale"))
    _rod(cv, [(bx, y), end], thick=2)
    for i in (2, 4):  # tuning pegs
        cv.box(end[0] - s * i, end[1] - 1, end[0] - s * i, end[1] + 3, fill=1)
    _guitar_body(cv, r, kind, bx, y, s)
    hy = y + round(r.wave(1.4))
    cv.box(bx + s, hy - 1, bx + 2 * s, hy + 1, fill=0)


@prop("drum_roll", wants=BELOW)
def _drum(cv, f, r):
    cx, top = round(f.cx), min(_chin(f) + 2, 26)
    w = r.whole("w", 7, 10)
    kind = r.pick("kind", ("laced", "banded", "toned"))
    cv.box(cx - w, top, cx + w, 33)
    if kind == "laced":
        cv.line([(cx - w + 2 * i, top + 2 if i % 2 else 31) for i in range(w + 1)])
    elif kind == "banded":
        cv.box(cx - w, top + 3, cx + w, top + 4, fill=1)
    else:
        cv.shade((abs(cv._xs - cx) < w) & (cv._ys > top + 1), 0.5)
    cv.oval(cx, top, w, 1.6)
    for side in (-1, 1):
        up = 3 if r.wave(1, 0.25 * side) > 0 else 0
        tip = (cx + side * r.whole("reach", 2, 4), top - 1 - up)
        _rod(cv, [(cx + side * 16, top - 7 - 2 * up), tip])
        cv.box(tip[0], tip[1], tip[0] - side, tip[1] - 1, fill=1)


# -- sport -------------------------------------------------------------------

BALL_SEAM = """
 ###
#..##
#.#.#
##..#
 ###
"""
SHUTTLE = """
#.#.#
#.#.#
 ###
 .#.
 ###
"""


@prop(
    "racket_behind",
    under=True,
    wants={"head_w": 0, "head_h": (0.0, 0.3), "at_x": (-1.0, -0.8), "at_y": (0.8, 1.0)},
)
def _racket(cv, f, r):
    s, _, b = _room(f)
    kind = r.pick("kind", ("tennis", "tennis", "badminton", "paddle"))
    bob = round(r.wave(1))
    x, y = b - 5 * s, 7 + bob
    grip = y + r.whole("long", 13, 16)
    if kind != "paddle":
        cv.line([(x, y), (x, grip)], thick=2 if kind == "tennis" else 1)
    if kind == "paddle":
        cv.box(x - 1, y, x + 1, grip, fill=1)
        cv.oval(x, y - 1, 4.6, 4.6, fill=1)
    else:
        rx, ry = (4, 5) if kind == "badminton" else (5, 6.4)
        cv.oval(x, y - 1, rx, ry)
        strings = ((cv._xs - x).astype(int) % 2 == 0) & ((cv._ys - y).astype(int) % 2 == 0)
        if r.chance("net"):
            strings = ((cv._xs - x).astype(int) % 3 == 0) | ((cv._ys - y).astype(int) % 3 == 0)
        cv.px[cv.ellipse_mask(x, y - 1, rx - 1, ry - 1) & strings] = 1
    _fist(cv, x, grip)
    bx, by = round(f.cx) - 4 * s, max(3, _top(f) - 4) - bob
    ball = {"badminton": SHUTTLE, "tennis": BALL_SEAM}.get(kind, " ##\n#..#\n#..#\n ##")
    cv.art(bx, by, ball, anchor="centre")


def _ball_pattern(cv, kind: str, x: int, y: int, n: float) -> None:
    ball = cv.ellipse_mask(x, y, n - 1, n - 1)
    if kind == "beach":
        cv.shade(ball & (abs(cv._xs - x) > n / 3), 0.5)
        cv.arc(x, y, n / 3, n, 90, 270)
        cv.arc(x, y, n / 3, n, -90, 90)
    elif kind == "foot":
        cv.disc(x, y, 1.6)
        for a in range(5):
            t = math.radians(72 * a - 90)
            cv.line([(x + 2 * math.cos(t), y + 2 * math.sin(t)),
                     (x + (n - 1) * math.cos(t), y + (n - 1) * math.sin(t))])  # fmt: skip
    elif kind == "basket":
        cv.line([(x - n, y), (x + n, y)])
        cv.line([(x, y - n), (x, y + n)])
        cv.arc(x - n - 1, y, n - 1, n, -50, 50)
        cv.arc(x + n + 1, y, n - 1, n, 130, 230)
    else:
        cv.px[ball & (cv._ys > y - 1) & (cv._ys < y + 2)] = 1


@prop("ball_on_head", wants=ABOVE)
def _ball(cv, f, r):
    n = r.pick("size", (4.3, 5.0, 5.6))
    x = round(f.cx) + round(r.wave(1.6)) + r.whole("off", -3, 3)
    y = _top(f) - round(n) + 3
    cv.disc(x, y, n + 1, ink=0)
    cv.oval(x, y, n, n)
    _ball_pattern(cv, r.pick("kind", ("beach", "foot", "basket", "band")), x, y, n)


GLOVE = """
    #####
  ########
 ##########
 ###########
############
#########.##
########.###
 #######.##
 #########
  #######
  .......
  #######
  #######
"""


@prop("boxing_gloves")
def _boxing(cv, f, r):
    spread, jab = r.whole("spread", 9, 11), r.side("jab")
    laced = r.chance("laced")
    for side in (-1, 1):
        x, y = f.at(15.5 + side * spread, 24)
        y += round(r.wave(1, 0.25 + 0.25 * side)) - (r.whole("lift", 1, 5) if side == jab else 0)
        cv.art(x, y, GLOVE, flip=side > 0, anchor="centre", clear=1)
        cv.set(x - 2 * side, y - 4, 0)  # a shine
        cv.set(x - 3 * side, y - 3, 0)
        if laced:
            cv.line([(x - 2, y + 6), (x + 1, y + 6)], ink=0)


def _plates(cv, x: int, y: int, side: int, sizes) -> None:
    for i, h in enumerate(sizes):
        cv.box(x + side * 3 * i, y - h, x + side * (3 * i + 1), y + h, fill=1)


@prop("barbell_lift", wants=ABOVE)
def _barbell(cv, f, r):
    cx, y = round(f.cx), _top(f) - 3
    if r.chance("pair", 0.35):
        for side in (-1, 1):
            x, yy = cx + side * 9, y + 1 + round(r.wave(1.5, 0.25 * side))
            cv.line([(x - 4, yy), (x + 4, yy)], thick=2)
            h = r.whole("bell", 2, 3)
            cv.box(x - 5, yy - h, x - 3, yy + h + 1, fill=1)
            cv.box(x + 3, yy - h, x + 5, yy + h + 1, fill=1)
            cv.art(x, yy + 1, FIST, clear=0, anchor="centre")
        return
    y += round(r.wave(1))
    sizes = [r.whole("big", 3, 5), r.whole("small", 2, 3)][: r.whole("plates", 1, 2)]
    reach = r.whole("reach", 9, 11)
    cv.line([(cx - 15, y), (cx + 15, y)])
    for side in (-1, 1):
        _plates(cv, cx + side * reach, y, side, sizes)
        _fist(cv, cx + side * 5, y + 1)


def _skipper_body(cv, r, x: int, neck: int, hip: int) -> None:
    kind = r.pick("body", ("stick", "dress", "shirt"))
    if kind == "dress":
        cv.poly([(x, neck), (x + 1, neck), (x + 5, hip), (x - 4, hip)], fill=1)
    elif kind == "shirt":
        cv.box(x - 2, neck + 1, x + 3, hip)
        cv.shade((abs(cv._xs - x - 0.5) < 2) & (cv._ys > neck + 1) & (cv._ys < hip), 0.5)
    else:
        cv.box(x, neck, x + 1, hip, fill=1)
    for side in (0, 1):
        fx = x - 2 + 5 * side
        cv.line([(x + side, hip), (fx, hip + 4)])
        cv.line([(fx - 1 + side, hip + 5), (fx + side, hip + 5)])


@character("skipping_rope")
def _skipping(cv, f, r):
    swing = math.cos(2 * math.pi * r.beat)
    hop = 1 if swing < -0.3 else 0  # in the air as the rope passes under
    rad = r.whole("head", 5, 6)
    x, y = 15 + round(2 * f.at_x) + r.whole("x", -1, 1), 2 + rad - hop
    neck, reach = y + rad, r.whole("reach", 9, 11)
    hy, hip = neck + r.whole("hands", 4, 6), neck + 7
    thick = r.whole("thick", 1, 2)
    if swing >= 0:
        cv.arc(x + 0.5, hy, reach, max(1, swing * (hy - 1)), 180, 360, thick=thick)
    else:
        cv.arc(x + 0.5, hy, reach, -swing * (30 - hy), 0, 180, thick=thick)
    _skipper_body(cv, r, x, neck, hip)
    for side in (-1, 1):
        hand = (round(x + 0.5 + side * reach), hy)
        cv.line([(x + (side > 0), neck + 2), hand])
        cv.box(hand[0] - 0.5, hy - 1, hand[0] + 0.5, hy + 1, fill=1)
        if r.chance("pigtails"):
            px = x + (side > 0) + side * (rad + 1)
            cv.line([(px, y - 1), (px + side * 2, y - 1 - 2 * hop + 2 * (1 - hop))], thick=2)
    _person(cv, f, x, y, rad)
    cv.line([(x - 8, 30 + hop), (x - 5, 30 + hop)])
    cv.line([(x + 6, 30 + hop), (x + 9, 30 + hop)])


# -- quiet pursuits ----------------------------------------------------------

FISH = """
  #
 ###
#.###
#####
#####
 ###
  #
 ###
#.#.#
"""
FLOAT = """
  #
  #
 ###
#...#
#####
#####
 ###
  #
"""


@prop("fishing_rod", wants={**RIGHT, "head_h": (0.0, 0.3)})
def _fishing(cv, f, r):
    s, hx, b = _room(f)
    tip = (b - 3 * s, r.whole("tip", 1, 3))
    base = (hx - 5 * s, 31)
    bend = ((base[0] + tip[0]) / 2 + s, (base[1] + tip[1]) / 2 - r.whole("bend", 0, 3))
    _rod(cv, [base, bend, tip])
    cv.oval(base[0] + 3 * s, 27, 1.6, 1.6, fill=1)
    y = tip[1] + r.whole("drop", 7, 11) + round(r.wave(1))
    cv.line([tip, (tip[0], y)])
    kind = r.pick("catch", ("fish", "fish", "float"))
    art = {"fish": FISH, "float": FLOAT}[kind]
    cv.art(tip[0], y + 5, art, flip=r.chance("flip"), anchor="centre", clear=1)
    if kind == "float":
        for dx in (-5, 4):
            cv.line([(tip[0] + dx, y + 6), (tip[0] + dx + 1, y + 6)])


@prop("painter_palette", replaces=("hat",), wants={"at_y": -0.5, "head_h": (0.0, 0.3)})
def _painter(cv, f, r):
    s = r.side()
    cx, y, top = round(f.cx), _chin(f), _top(f)
    if r.chance("beret", 0.75):
        cv.oval(cx + 3 * s, top + 1, f.rx * 0.75, 3, fill=1)
        cv.line([(cx + s, top - 2), (cx + 2 * s, top - 1)])
    px, py = cx - 5 * s, min(y + 1, 27)
    cv.disc(px, py, 1, ink=0)
    cv.oval(px, py, 10, 4.6)
    cv.oval(px + 6 * s, py + 1, 1.6, 1.6)
    cv.disc(px - 6 * s, py, 1.5)
    cv.shade(cv.ellipse_mask(px - 2 * s, py - 2, 2, 1.5), 0.5)
    cv.oval(px - s, py + 2, 1.6, 1.4)
    cv.box(px + 2 * s, py - 2, px + 3 * s, py - 1, fill=1)
    d = round(r.wave(1))
    tip = (cx + s * r.whole("reach", 12, 14), y - r.whole("up", 9, 13) + d)
    _rod(cv, [(cx + 8 * s, 31), tip])
    cv.line([tip, (tip[0] - s, tip[1] + 3)], thick=3)
    cv.line([(tip[0] - 3 * s, tip[1] + 5), (tip[0] + s, tip[1] + 5)], ink=0)
    bx, by = f.at(15.5 + 8 * s, 19)
    cv.art(bx, by, "##\n.##" if r.chance("smudge") else "#\n##", anchor="centre")


def _knit(cv, kind: str, cx: int, y: int, w: int) -> None:
    cloth = (abs(cv._xs - cx) <= w) & (cv._ys >= y)
    x, yy = cv._xs.astype(int), cv._ys.astype(int)
    cv.box(cx - w - 1, y - 1, cx + w + 1, 33, fill=0, edge=None)
    cv.box(cx - w, y, cx + w, 33)
    if kind == "stripes":
        cv.px[cloth & (yy % 3 == y % 3)] = 1
    elif kind == "purl":
        cv.px[cloth & (yy % 2 == y % 2) & ((x + yy // 2) % 2 == 0)] = 1
    else:
        cv.shade(cloth & (abs(cv._xs - cx) < w) & (cv._ys > y), 0.5)


@prop("knitting_needles", wants=BELOW)
def _knitting(cv, f, r):
    cx, y = round(f.cx), _chin(f)
    click = round(r.wave(1))
    w = r.whole("w", 4, 6)
    _knit(cv, r.pick("kind", ("stripes", "purl", "tone")), cx, y + 1, w)
    for side in (-1, 1):
        knob = (cx + side * r.whole("knob", 11, 13), 30)
        tip = (cx - side * 4, y - 3 + (click if side > 0 else -click))
        _rod(cv, [knob, tip])
        cv.disc(knob[0], knob[1], 1.5)
    s = r.side()
    cv.line([(cx + s * w, 29), (cx + s * (w + 3), 31), (cx + s * 15, 28)])


@prop("archery_aim", wants={**LEFT, "head_w": (0.0, 0.1)})
def _archery(cv, f, r):
    s, hx, b = _room(f)
    y = f.at(15.5, 19)[1]
    h, deep = r.whole("h", 8, 11), r.whole("deep", 4, 6)
    tx = b - s * (2 + deep)
    nock = hx - s * (1 + round(r.wave(0.6)))
    ends = (-90, 90) if s > 0 else (270, 90)
    cv.line([(tx, y - h), (nock, y), (tx, y + h)], ink=0, thick=3)
    cv.line([(tx, y - h), (nock, y), (tx, y + h)])
    cv.arc(tx, y, deep, h, *ends, thick=r.whole("thick", 1, 2))
    if r.chance("recurve"):
        for e in (-1, 1):
            cv.line([(tx, y + e * h), (tx - s, y + e * (h + 1))])
    _rod(cv, [(nock - 2 * s, y), (b, y)])
    cv.line([(b - 2 * s, y - 2), (b, y), (b - 2 * s, y + 2)])
    cv.line([(nock - 3 * s, y - 1), (nock - 2 * s, y - 1)])
    cv.line([(nock - 3 * s, y + 1), (nock - 2 * s, y + 1)])


PIECES = {
    "pawn": """
  ###
 #####
  ###
   #
  ###
  ###
 #####
#######
#######
""",
    "knight": """
  ##
 ####
##.###
######
  ####
  ###
 #####
#######
#######
""",
    "rook": """
#.#.#.#
#######
 #####
  ###
  ###
  ###
 #####
#######
#######
""",
    "bishop": """
   #
  ###
 ##.##
 #####
  ###
   #
  ###
 #####
#######
#######
""",
    "king": """
   #
  ###
   #
 #####
 #####
  ###
  ###
 #####
#######
#######
""",
}


@prop("chess_thought", wants=RIGHT)
def _chess(cv, f, r):
    s, hx, b = _room(f)
    art = PIECES[r.pick("piece", sorted(PIECES))]
    art = _hollow(art) if r.chance("white") else art
    lo, hi = min(hx - 2 * s, b), max(hx - 2 * s, b)
    top = r.whole("board", 26, 28)
    squares = (cv._xs.astype(int) // 2 + cv._ys.astype(int) // 2) % 2 == 0
    board = (cv._xs >= lo) & (cv._xs <= hi) & (cv._ys > top)
    cv.box(lo - 1, top - 1, hi + 1, 33, fill=0, edge=None)
    cv.px[board] = squares[board]
    cv.line([(lo, top), (hi, top)])
    lift = max(0, round(r.wave(1.4))) + r.whole("lift", 0, 3)
    rows = art.strip("\n").count("\n") + 1
    cv.art((b - 6) if s > 0 else 0, top - rows - lift, art, clear=1)
    if lift:
        cv.line([(b - 4 * s, top - 1), (b - 2 * s, top - 1)])


# -- games and play ----------------------------------------------------------

PIPS = ("# #\n###\n #", " #\n###\n###\n #", " #\n###\n #")


def _edge(mask):
    """The pixels of a region that touch its outside."""
    p = np.pad(mask, 1)
    return mask & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


@prop("cards_fanned", replaces=("mouth", "nose"))
def _cards(cv, f, r):
    px, py = f.at(15.5, 19)
    n, step = r.whole("cards", 3, 4), r.whole("step", 5, 6)
    py = min(20, py + r.whole("low", 0, 2)) + round(r.wave(0.6))
    backs, tall = r.chance("backs", 0.3), 11
    for i in range(n):
        off = i - (n - 1) / 2
        x0, y0 = round(px + off * step) - 4, py + round(abs(off) * 1.3)
        card = cv._ys < -1
        for j in range(tall):  # each card leans outward, by whole pixels
            lean = round(off * 1.6 * (1 - j / (tall - 1)))
            card = card | ((cv._ys == y0 + j) & (abs(cv._xs - x0 - lean - 4) <= 4))
        cv.shape(card)
        if backs:
            inner = card & ~_edge(card)
            cv.shade(inner & ~_edge(inner), 0.5)
        else:
            cv.art(x0 + round(off * 1.6) + 2, y0 + 2, r.pick(f"pip{i}", PIPS))


@prop("juggling_balls", wants={"head_w": (0.0, 0.3), **ABOVE})
def _juggling(cv, f, r):
    n = r.whole("n", 3, 5)
    kind = r.pick("kind", ("balls", "rings", "mixed"))
    for i in range(n):
        a = math.radians(200 + 140 * (i + r.beat) / n)
        x, y = round(f.cx + 14 * math.cos(a)), round(f.cy + (f.cy - 3) * math.sin(a))
        ring = kind == "rings" or (kind == "mixed" and i % 2)
        ball = " ##\n#..#\n#..#\n ##"
        cv.art(x, y, ball if ring else _dark(ball), anchor="centre", clear=1)
    for side in (-1, 1):
        _fist(cv, round(f.cx + side * 14), round(f.cy) + 5 + round(r.wave(1, 0.25 * side)))


@prop("kite_string", wants={**LEFT, **ABOVE, "head_w": (0.0, 0.1), "head_h": (0.0, 0.1)})
def _kite(cv, f, r):
    s, _, b = _room(f)
    w = r.whole("w", 4, 5)
    h = w + r.whole("long", 1, 2)
    kx, ky = b - s * (6 + round(r.wave(1))), h + r.whole("y", 0, 1)
    hand = (b - s * 2, r.whole("hand", 27, 29))
    cv.line([(kx, ky), (b - s, ky + h), hand])
    tail = [(kx - s + r.wave(1.4, i / 7), ky + h + i) for i in range(1, r.whole("tail", 7, 9))]
    cv.line(tail)
    cv.art(*tail[-1], "##\n##", anchor="centre")
    cv.poly([(kx, ky - h), (kx + w, ky - 1), (kx, ky + h), (kx - w, ky - 1)], fill=0)
    style = r.pick("style", ("cross", "half", "dark"))
    inside = abs(cv._xs - kx) / w + abs(cv._ys - ky + 0.5) / h < 0.99
    if style == "half":
        cv.px[inside & (cv._xs > kx)] = 1
    elif style == "dark":
        cv.px[inside] = 1
    ink = 0 if style == "dark" else 1
    cv.line([(kx, ky - h + 1), (kx, ky + h - 1)], ink=ink)
    cv.line([(kx - w + 1, ky - 1), (kx + w - 1, ky - 1)], ink=ink)
    _fist(cv, *hand)


BLOCK_MARKS = ("dot", "tone", "dark", "cross", "ring")


@prop("building_blocks", wants=RIGHT)
def _blocks(cv, f, r):
    s, _, _ = _room(f)
    n = r.whole("n", 3, 4)
    lean = r.wave(1)
    for i in range(n):
        x0 = (24 if s > 0 else 1) + (r.whole(f"jog{i}", -1, 1) + round(lean * i / 2)) * (i > 0)
        y0 = 31 - 6 * (i + 1)
        cv.box(x0, y0, x0 + 6, y0 + 6)
        mark = r.pick(f"mark{i}", BLOCK_MARKS)
        mid = (abs(cv._xs - x0 - 3) < 2.5) & (abs(cv._ys - y0 - 3) < 2.5)
        if mark == "dot":
            cv.disc(x0 + 3, y0 + 3, 1.5)
        elif mark == "tone":
            cv.shade(mid, 0.5)
        elif mark == "dark":
            cv.px[mid] = 1
            cv.set(x0 + 3, y0 + 3, 0)
        elif mark == "cross":
            cv.line([(x0 + 2, y0 + 2), (x0 + 4, y0 + 4)])
            cv.line([(x0 + 4, y0 + 2), (x0 + 2, y0 + 4)])
        else:
            cv.oval(x0 + 3, y0 + 3, 2, 2)


RABBIT = """
 ##.##
 ##.##
 ##.##
 ##.##
#######
#.###.#
#######
###.###
#######
"""


@prop("magic_hat_trick", wants={**RIGHT, "head_w": (0.0, 0.1)})
def _magic(cv, f, r):
    s, hx, b = _room(f)
    xm, top = b - 5 * s, r.whole("brim", 23, 24)
    if r.chance("rabbit", 0.7):
        up = 9 + round(r.wave(1))
        cv.art(xm - 3, top - up, RABBIT, clear=1)
    else:
        up = r.whole("stems", 5, 7) + round(r.wave(1))
        for dx, k in ((-3, 1), (3, 1), (0, 0)):
            cv.line([(xm, top), (xm + dx, top - up + 2 * k)])
            cv.art(xm + dx, top - up + 2 * k, " #\n#.#\n #", anchor="centre", clear=1)
    cv.box(xm - 6, top - 1, xm + 6, 33, fill=0, edge=None)
    cv.box(xm - 5, top, xm + 5, top + 1, fill=1)
    cv.box(xm - 3, top + 2, xm + 3, 33, fill=1)
    if r.chance("band"):
        cv.line([(xm - 3, top + 3), (xm + 3, top + 3)], ink=0)
    tip = (b - s * r.whole("wand", 3, 5), r.whole("high", 6, 8))
    _rod(cv, [(hx + s, tip[1] + 6), tip], thick=2)
    if r.beat < 0.5:
        cv.art(tip[0], tip[1] - 4, " #\n# #\n #", anchor="centre")
    else:
        cv.art(tip[0], tip[1] - 4, "# #\n\n# #", anchor="centre")


# -- out of doors ------------------------------------------------------------


CAN = """
   #####           #
  #     #         ##
 #  #########    #.#
 #  #.......#   #.##
 #  #.......####.#
  # #........#..#
   ##........###
    #.......#
    #########
"""
SPROUTS = (
    """
 ###
##.##
 ###
  #
# # #
 ###
  #
""",
    """
# # #
#####
 ###
  #
  # #
 ###
  #
""",
    """
## ##
#####
 ###
  #
  #
""",
)


@prop("watering_can", wants={"head_w": (0, 0.3), "head_h": 0, "at_y": -1, "at_x": (-0.8, 0)})
def _watering(cv, f, r):
    s = 1 if f.cx <= 15.5 else -1

    def across(x):
        return x if s > 0 else 31 - x

    y = min(_chin(f) + 1, 23)
    bob = round(r.wave(0.6))
    cv.art(across(1) - (0 if s > 0 else 19), y + bob, CAN, flip=s < 0, clear=1)
    style = r.pick("style", ("plain", "dark", "band"))
    if style == "dark":
        cv.box(across(5), y + bob + 3, across(11), y + bob + 7, fill=1)
    elif style == "band":
        cv.box(across(5), y + bob + 5, across(11), y + bob + 5, fill=1)
    art = SPROUTS[r.whole("plant", 0, 2)]
    cv.art(across(28) - 2, 32 - len(art.strip("\n").split("\n")), art, flip=s < 0, clear=1)
    for i in range(6):  # the shower
        t = (r.beat + i / 6) % 1.0
        cv.set(across(21 + i % 3 + round(2 * t)), y + bob + 1 + round(8 * t))


@prop("telescope_eye", replaces=("eyes",), wants=RIGHT)
def _telescope(cv, f, r):
    s, _, b = _room(f)
    ex, ey = f.at(15.5 + 5 * s, 13)
    ox, oy = f.at(15.5 - 5 * s, 13)
    other = f.open_l if s > 0 else f.open_r
    if other > 0.3:
        gx = round(f.gaze_x)
        cv.box(ox - 1 + gx, oy - 1, ox + gx, oy + round(2 * other) - 1, fill=1)
    else:
        cv.line([(ox - 2, oy), (ox + 2, oy)])
    rise, dark = r.whole("rise", 0, 1), r.chance("dark")
    far = b - s * (r.whole("short", 0, 2) + round(r.wave(0.6)))
    stops = [ex - s, round(ex + (far - ex) * 0.35), round(ex + (far - ex) * 0.7), far]
    parts = [(stops[i], stops[i + 1], ey - i * rise, 1 + i) for i in range(3)]
    for x0, x1, y, h in parts:
        cv.box(x0 - s, y - h - 1, x1 + s, y + h + 1, fill=0, edge=None)
    for i, (x0, x1, y, h) in enumerate(parts):
        cv.box(x0, y - h, x1, y + h, fill=1 if dark and i != 1 else 0)
    cv.box(far - s, parts[2][2] - 3, far, parts[2][2] + 3, fill=0 if dark else 1)
    _fist(cv, stops[1] + 2 * s, ey - rise + 5)
    sx, sy = b - 3 * s, ey - 2 * rise - 8
    if sy > 0:
        cv.art(sx, sy, " #\n###\n #" if r.beat < 0.5 else "#", anchor="centre")


@prop("climbing_rope", replaces=("hat",), wants=RIGHT)
def _climbing(cv, f, r):
    s, hx, b = _room(f)
    _helmet(cv, f, r.pick("helmet", ("solid", "shell", "toned")))
    cx, y = round(f.cx), f.at(15.5, 5)[1]
    if r.chance("lamp"):
        cv.box(cx - 2, y - 4, cx + 2, y - 1, fill=0)
        cv.box(cx - 1, y - 3, cx + 1, y - 2, fill=1)
    x = (hx + b) // 2 + s
    cv.box(x - 2, -1, x + 3, 33, fill=0, edge=None)
    for yy in range(32):
        cv.set(x - 1, yy)
        cv.set(x + 2, yy)
        cv.set(x + yy % 2, yy)
    pull = round(r.wave(1.5))
    for i, gy in enumerate((round(f.cy) - 5, round(f.cy) + 5)):
        gy += pull if i else -pull
        cv.art(x + 0.5, gy, " #####\n#.#.#.#\n#.#.#.#\n #####", anchor="centre", clear=1)
    knot = r.whole("knot", 26, 29)
    cv.oval(x + 0.5, knot, 2.6, 2, fill=1)


@prop("swimmer_arm_out", replaces=("hat",), wants={**RIGHT, "head_h": (0.0, 0.4)})
def _swimmer(cv, f, r):
    s, hx, b = _room(f)
    _helmet(cv, f, r.pick("cap", ("solid", "shell", "toned")), f.at(15.5, 4)[1])
    wy = f.at(15.5, 27)[1]
    cv.box(-1, wy - 1, 32, 33, fill=0, edge=None)
    shift = round(r.beat * 8)
    for row, gap in ((wy, 1), (wy + 3, 2), (wy + 6, 3)):
        for x in range(0, 32, gap):
            cv.set(x, row + round(0.9 * math.sin((x + shift + row) * math.pi / 4)))
    up = r.beat < 0.5
    elbow = (hx + 3 * s, wy - (10 if up else 5))
    hand = (b - s, wy - (12 if up else 1)) if up else (b - s, wy - 2)
    _rod(cv, [(hx + s, wy - 1), elbow, hand], thick=2)
    cv.disc(hand[0], hand[1], 1.6)
    for i in range(r.whole("drops", 1, 3)):
        cv.set(hx + s * (2 + 2 * i), wy - 3 - (i * 2 + shift) % 4)


@prop("skater_helmet", replaces=("hat",), wants=BELOW)
def _skater(cv, f, r):
    _helmet(cv, f, r.pick("helmet", ("solid", "solid", "shell", "toned")))
    for side in (-1, 1):  # the strap
        x, y = f.at(15.5 + side * 13, 8)
        cv.line([(x, y), f.at(15.5 + side * 10, 24)])
    cx = round(f.cx) + round(r.wave(1.5))
    y = min(_chin(f) + 3, 28)
    n = r.whole("deck", 9, 12)
    deck = [(cx - n - 2, y - 2), (cx - n, y), (cx + n, y), (cx + n + 2, y - 2)]
    cv.line(deck, ink=0, thick=3)
    cv.line(deck, thick=2)
    hollow = r.chance("hollow wheels")
    for side in (-1, 1):
        cv.oval(cx + side * (n - 3), y + 3, 1.7, 1.7, fill=0 if hollow else 1)
    for i in range(2):  # speed lines
        cv.line([(cx - n - 6, y + 2 * i), (cx - n - 4, y + 2 * i)])


# -- house and workshop ------------------------------------------------------


@prop("stirring_pot", wants={**BELOW, "head_w": (0.0, 0.1), "at_x": 0})
def _pot(cv, f, r):
    s = r.side()
    cx, top = round(f.cx), min(_chin(f) + 2, 26)
    w = r.whole("w", 9, 11)
    d = round(r.wave(2))
    end = (cx + s * 13 + d // 2, top - r.whole("spoon", 7, 10))
    _rod(cv, [(cx + s * 6 + d, top + 1), end], thick=2)
    cv.disc(end[0], end[1], 1.6)
    dark = r.chance("dark", 0.6)
    cv.box(cx - w, top + 1, cx + w, 33, fill=1 if dark else 0)
    cv.box(cx - w - 2, top - 1, cx + w + 2, top + 1, fill=0)
    if dark:
        cv.line([(cx - w + 2, top + 3), (cx - w + 2, 30)], ink=0)
    else:
        cv.shade((abs(cv._xs - cx) < w) & (cv._ys > top + 3), 0.25)
    for side in (-1, 1):
        cv.box(cx + side * (w + 1), top + 3, cx + side * (w + 3), top + 5, fill=0)
    for i, x in enumerate((cx - s * 11, cx - s * 14)):  # steam, beside the chin
        phase = round(r.beat * 4)
        for k in range(r.whole(f"steam{i}", 5, 8)):
            if x - 1 < 0 or x + 1 > 31 or not f.head[top - 3 - k - 2 * i, x - 1 : x + 2].any():
                cv.set(x + ((k + phase) % 4 < 2), top - 3 - k - 2 * i)


@prop("hammer_nail", wants=LEFT)
def _hammer(cv, f, r):
    s, hx, b = _room(f)
    x = b - 3 * s
    mallet = r.chance("mallet", 0.35)
    big = 1 if mallet else 0
    lo, hi = min(hx + s, b), max(hx + s, b)
    cv.box(lo, 29, hi, 33)
    cv.line([(lo + 2, 31), (hi - 2, 31)])
    struck = r.beat >= 0.5
    cv.line([(x, 25 + 2 * struck), (x, 29)])
    cv.line([(x - 1, 25 + 2 * struck), (x + 1, 25 + 2 * struck)])
    if struck:
        grip = (hx - s, 23)
        cv.line([grip, (x, 23)], ink=0, thick=3)
        cv.line([grip, (x, 23)], thick=2)
        cv.box(x - 1 - big, 19, x + 2 + big, 26, fill=0 if mallet else 1)
        for side in (-1, 1):
            cv.line([(x + side * 3, 28), (x + side * 4, 27)])
    else:
        top = r.whole("raised", 6, 10)
        _rod(cv, [(hx, 24), (x, top + 2)], thick=2)
        cv.box(b - 6 * s, top - 2 - big, b, top + 1 + big, fill=0 if mallet else 1)
    _fist(cv, hx, 24)


@prop("saw_plank", wants={**BELOW, "head_h": (0.0, 0.1)})
def _saw(cv, f, r):
    s = r.side()
    cx, y = round(f.cx), min(_chin(f) + 1, 23)
    d = round(r.wave(2))
    grip, tip = cx - s * (9 - d), cx + s * (13 + d)
    lo, hi = min(grip, tip), max(grip, tip)
    cv.box(lo - 6, y - 1, hi + 1, y + 6, fill=0, edge=None)
    cv.box(-1, y + 7, 32, 33)
    knot = r.whole("knot", 6, 24)
    cv.line([(knot - 5, y + 9), (knot + 4, y + 9)])
    slope = r.whole("deep", 2, 4)
    blade = cv._ys < -1
    for x in range(lo, hi + 1):
        t = abs(x - grip) / abs(tip - grip)
        blade |= (cv._xs == x) & (cv._ys >= round(y + slope * t)) & (cv._ys <= y + 5)
    cv.shape(blade, fill=1 if r.chance("dark", 0.4) else 0)
    for x in range(lo, hi + 1):  # the teeth
        if (x - lo) % 3 != 2:
            cv.set(x, y + 6, (x - lo) % 3 == 0)
    cv.box(grip - 5 * s, y - 1, grip + s, y + 6, fill=1)
    cv.box(grip - 3 * s, y + 1, grip - 2 * s, y + 4, fill=0, edge=None)
    for i in range(3):  # sawdust
        cv.set(cx + s * (1 + 3 * i), y + 8 + (i + round(r.beat * 4)) % 3)
