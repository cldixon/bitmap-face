"""
Hands that touch the face: a hush, a facepalm, a wiped tear, a chin in a palm.

A hand is a small sprite drawn fingers-up, with the pixel that touches the face
(`hot`) and the pixel the arm leaves from (`wrist`). `_put` turns it, dresses it
(bare, dark glove, fingerless glove) and runs a sleeve from it to the edge of the
picture, so that every gesture can come in many hands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bitmap_face.drawn.kit import prop
from bitmap_face.wide.space import _art


@dataclass(frozen=True)
class Hand:
    art: np.ndarray
    hot: tuple[int, int]
    wrist: tuple[int, int]
    #: First row of the palm; a fingerless glove is dark from here down.
    palm: int


def _sprite(text: str, hot: tuple[int, int], wrist: tuple[int, int], palm: int) -> Hand:
    return Hand(_art(text), hot, wrist, palm)


POINT = (
    _sprite("""
 #
#.#
#.#
#.#
#.#
#.#####
#.#.#.#
#.#####
#.....#
 #...#
""", (1, 0), (3, 9), 7),
    _sprite("""
  ##
 #..#
 #..#
 #..#
 #..#
 #..#####
 #..#..#.#
 #..#..#.#
 #..######
 #.......#
 #.......#
  #.....#
""", (2, 0), (5, 11), 9),
)  # fmt: skip

#: Pointing up and to the right, from below.
SLANT = (
    _sprite("""
      ##
     #.#
    #.#
   #..##
  #...#.#
 #....##
 #...#.#
  #...#
""", (7, 0), (4, 7), 5),
    _sprite("""
        ##
       #..#
      #..#
    ##..#
   #...###
  #....#..#
 #.....###
 #....#..#
 #.....##
  #....#
""", (9, 0), (4, 9), 7),
)  # fmt: skip

#: Two pairs of fingers with a gap between them to look through.
PARTED = (
    _sprite("""
   #      #
 ##.#    #.##
#.#.#    #.#.#
#.#.#    #.#.#
#.#.#    #.#.#
#.#..####..#.#
#............#
 #..........#
  #........#
""", (6, 3), (7, 8), 6),
    _sprite("""
   ##      ##
 ##..#    #..##
#.#..#    #..#.#
#.#..#    #..#.#
#.#..#    #..#.#
#.#...####...#.#
#..............#
 #............#
  #..........#
   #........#
""", (7, 3), (8, 9), 6),
)  # fmt: skip

#: A hand seen edge-on, curled towards the right.
CUPPED = (
    _sprite("""
  ##
 #..#
#.#.#
#.#.#
#.#.#
#..##
#...#
 #..#
""", (5, 4), (2, 7), 5),
    _sprite("""
   ##
 ##..#
#.#.#
#.#.#
#.#.#
#.#.##
#....#
#....#
 #...#
""", (5, 4), (3, 8), 6),
)  # fmt: skip

#: Held flat across, fingers to the right.
VISOR = (
    _sprite("""
  ##########
##..........#
#.....######
#..#.#
 ## #
""", (7, 3), (1, 3), 9),
    _sprite("""
  ############
##............#
#.............#
#.....########
#...#.#
 ### #
""", (8, 5), (1, 4), 9),
)  # fmt: skip

#: Two hands edge-on, meeting at the fingertips and the thumbs.
STEEPLE = (
    _sprite("""
     #
    #.#
   #.#.#
   #.#.#
  #..#..#
  #.#.#.#
 #..#.#..#
 #...#...#
 #..#.#..#
  #.# #.#
""", (5, 0), (5, 9), 7),
    _sprite("""
      ###
     #.#.#
     #.#.#
    #..#..#
    #..#..#
   #..#.#..#
   #..#.#..#
  #..##.##..#
  #....#....#
  #...# #...#
   #..# #..#
""", (7, 0), (7, 10), 8),
)  # fmt: skip

#: Thumb (left) and finger (right) spread round a chin.
CRADLE = (
    _sprite("""
 #         ##
#.#       #.#
#..#     #..#
 #..#####..#
  #.......###
   #.....#.#
    #...###
     #..#
""", (6, 2), (6, 7), 5),
    _sprite("""
 ##         ##
#..#       #..#
#..#       #..#
 #..##   ##..#
  #...###...##
   #.......#..#
    #.....#.##
     #......#
      #...#
""", (7, 3), (8, 8), 6),
)  # fmt: skip

OPEN = (
    _sprite("""
      # #
    ##.#.#
   #.#.#.##
   #.#.#.#.#
 # #.#.#.#.#
#.##.#.#.#.#
#..#.......#
 #.........#
  #.......#
   #.....#
""", (7, 4), (6, 9), 6),
    _sprite("""
      ##
   ###..##
  #..#..#.##
  #..#..#..#
# #..#..#..#
.##..#..#..#
..#..#..#..#
#..........#
 #.........#
  #.......#
   #.....#
""", (6, 5), (6, 10), 7),
)  # fmt: skip

#: Fingers together, no thumb showing.
FLAT = (
    _sprite("""
   # #
 ##.#.#
#.#.#.#
#.#.#.##
#.#.#.#.#
#.#.#.#.#
#.......#
#.......#
 #.....#
""", (4, 3), (4, 8), 6),
    _sprite("""
   ####
 ##..#.#
#.#..#..#
#.#..#..##
#.#..#..#.#
#.#..#..#.#
#.#..#..#.#
#.........#
#.........#
 #.......#
""", (5, 4), (5, 9), 7),
)  # fmt: skip

FIST = (
    _sprite("""
 # # #
#.#.#.#
#.#.#.##
#.#.#.#.#
 #####..#
#......#
 #....#
""", (3, 0), (4, 6), 4),
    _sprite("""
 ## ## #
#..#..#.#
#..#..#.##
#..#..#.#.#
 ########.#
#......#..#
 #........#
  #......#
   ######
""", (4, 0), (6, 8), 5),
)  # fmt: skip

#: Thumb (left) and index finger (right) meeting round something, the rest folded.
PINCH = (
    _sprite("""
 #   #
#.# #.#
#.# #.#
#..#..##
#.....#.#
 #....#.#
  #....#
""", (3, 1), (4, 6), 4),
    _sprite("""
 ##   ##
#..# #..#
#..# #..#
#..###..##
#......#..#
#......#..##
 #.....#..#.#
  #.........#
   #.......#
    #.....#
""", (4, 1), (7, 9), 6),
)  # fmt: skip


@dataclass(frozen=True)
class Dress:
    big: int
    glove: str
    sleeve: str
    cuff: str
    width: int


def _dress(r, big: int | None = None, solid: bool = True) -> Dress:
    """What the hand wears. Not `solid` where a black hand would swallow its own fingers."""
    size = r.whole("hand/big", 0, 1) if big is None else big
    glove = r.pick("hand/glove", ("bare", "bare", "bare", "dark", "dark", "fingerless"))
    if glove == "dark" and not solid:
        glove = "fingerless"
    dark = glove != "bare"
    sleeve = r.pick("hand/sleeve", ("bare", "tone", "rings") if dark else
                    ("bare", "dark", "dark", "tone", "rings"))  # fmt: skip
    cuff = r.pick("hand/cuff", ("band", "wide", "button") if dark or sleeve == "dark" else
                  ("none", "band", "wide", "button"))  # fmt: skip
    return Dress(size, glove, sleeve, cuff, r.whole("hand/arm", 4, 5) + size)


def _tube(cv, a, b, w: float, fill: int | None, edge: int | None) -> None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    px, py = -dy / n * w / 2, dx / n * w / 2
    cv.poly([(a[0] + px, a[1] + py), (b[0] + px, b[1] + py),
             (b[0] - px, b[1] - py), (a[0] - px, a[1] - py)], fill, edge)  # fmt: skip


def _arm(cv, a, b, d: Dress) -> None:
    """A sleeve from the wrist `a` towards `b`, with its cuff at the wrist."""
    n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
    u = ((b[0] - a[0]) / n, (b[1] - a[1]) / n)

    def along(t: float) -> tuple[float, float]:
        return a[0] + u[0] * t, a[1] + u[1] * t

    _tube(cv, a, b, d.width + 2, 0, 0)
    _tube(cv, a, b, d.width, 1 if d.sleeve == "dark" else 0, 1)
    if d.sleeve == "tone":
        inside = np.zeros((32, 32), bool)
        probe = type(cv)(32)
        _tube(probe, a, b, d.width - 1, 1, None)
        inside |= probe.px.astype(bool)
        cv.shade(inside, 0.5)
        _tube(cv, a, b, d.width, None, 1)
    elif d.sleeve == "rings":
        for t in range(6, int(n), 3):
            _tube(cv, along(t), along(t + 0.5), d.width, None, 1)
    if d.cuff != "none":
        deep = {"band": 2, "wide": 4, "button": 3}[d.cuff]
        _tube(cv, along(0), along(deep + 1), d.width + 3, 0, 0)
        _tube(cv, along(0), along(deep), d.width + 2, 0, 1)
        if d.cuff == "button":
            x, y = along(deep / 2)
            cv.set(math.floor(x + 0.5), math.floor(y + 0.5), 1)


def _worn(h: Hand, glove: str) -> np.ndarray:
    """The sprite in its glove: dark parts keep their finger lines, in paper."""
    a = h.art.copy()
    if glove == "bare":
        return a
    p = np.pad(a, 1, constant_values=-1)
    out = p < 0
    rim = out[:-2, 1:-1] | out[2:, 1:-1] | out[1:-1, :-2] | out[1:-1, 2:]
    dark = np.where((a == 1) & ~rim, 0, np.where(a >= 0, 1, -1)).astype(np.int8)
    if glove == "fingerless":
        dark[: h.palm] = a[: h.palm]
        dark[h.palm :][a[h.palm :] >= 0] = 1
    return dark


def _put(cv, hands, x, y, d: Dress, to=None, turn: int = 0, flip: bool = False, clear: int = 1):
    """A hand with its `hot` pixel at (x, y), turned by quarter turns, its arm going to `to`."""
    h = hands[d.big]
    a, spots = _worn(h, d.glove), [h.hot, h.wrist]
    if flip:
        a, spots = a[:, ::-1], [(a.shape[1] - 1 - u, v) for u, v in spots]
    for _ in range(turn % 4):  # quarter turns to the left: up points left
        spots = [(v, a.shape[1] - 1 - u) for u, v in spots]
        a = np.rot90(a)
    (hx, hy), (wx, wy) = spots
    x0, y0 = round(x) - hx, round(y) - hy
    if to is not None:
        _arm(cv, (x0 + wx, y0 + wy), to, d)
    cv.art(x0, y0, "\n".join("".join(" .#"[v + 1] for v in row) for row in a), clear=clear)


def _eye(cv, x: int, y: int, open_: float, gaze: float = 0.0, big: int = 0) -> None:
    """A small eye that blinks, for where the ordinary one is covered or moved."""
    h = round((3 + big) * min(1.0, open_ * 1.3))
    if h < 1:
        cv.line([(x - 1, y), (x + 1, y)])
        return
    x += round(gaze)
    cv.box(x, y - h // 2, x + 1, y - h // 2 + h - 1, fill=1)


def _beats(r, low: int, high: int) -> int:
    """A whole-pixel to and fro between `low` and `high`, once per beat."""
    return round((low + high) / 2 + r.wave((high - low) / 2))


ROOM_BELOW = {"head_h": (0.0, 0.5), "at_y": (-1.0, -0.4), "tilt": (-0.4, 0.4)}
ROOM_LEFT = {"head_w": (0.0, 0.4), "at_x": (0.5, 1.0), "tilt": (-0.4, 0.4)}


@prop("hush_finger", replaces=("extras", "mouth"), wants=ROOM_BELOW)
def _hush(cv, f, r):
    s, d = r.side(), _dress(r, solid=False)
    x, y = f.at(15.5, 22)
    w = r.whole("lips", 5, 6) + round(f.width)
    cv.oval(x, y, w, 1.5 + f.open, fill=1) if f.open > 0.3 else cv.line(
        [(x - w, y - round(f.curve)), (x - w + 2, y), (x + w - 2, y), (x + w, y - round(f.curve))]
    )
    _put(cv, POINT, x, y - 3 + r.whole("high", -1, 0), d, (x + s * 5, 44), flip=s < 0)
    if r.chance("breath", 0.4):
        for i in range(2):
            u = x - s * (w + 3 + 2 * i + _beats(r, 0, 1))
            cv.line([(u, y - i), (u, y + i)])


@prop("facepalm", replaces=("extras", "eyes", "brows"), wants=ROOM_BELOW)
def _facepalm(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5 + s * r.whole("off", 0, 2), 12)
    lx, ly = f.at(15.5 - 6 * s, 13)
    _eye(cv, lx, ly, (f.open_l if s > 0 else f.open_r) * r.real("weary", 0.3, 0.8), f.gaze_x)
    if r.chance("brow", 0.6):
        cv.line([(lx - 2, ly - 3 - s), (lx + 2, ly - 3 + s)])
    _put(cv, OPEN, x + s, y + _beats(r, 0, 1), d, (x + s * 13, 46), flip=s > 0)


@prop("palm_over_mouth", replaces=("extras", "mouth"), wants={"at_x": (-0.6, 0.6), "tilt": 0.0})
def _palm_over_mouth(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5, 23)
    _put(cv, FLAT, x - s, y + round(f.open), d, (x + s * 24, y + r.whole("drop", 4, 16)),
         turn=1 if s > 0 else 3, flip=s < 0)  # fmt: skip


@prop("temple_tap", replaces=("extras",), wants=ROOM_LEFT)
def _temple_tap(cv, f, r):
    d = _dress(r)
    x, y = f.at(4, 10)
    tap = _beats(r, 0, 2)
    _put(cv, SLANT, x - tap, y + tap, d, (x - r.whole("elbow", 4, 12), 46))
    if tap == 0:
        for dx, dy in ((-4, 0), (-2, -4), (2, -5)):
            cv.line([(x + dx, y + dy), (x + round(dx * 1.5), y + round(dy * 1.4))])


@prop("chin_in_palm", replaces=("extras",), wants={**ROOM_BELOW, "tilt": (-0.5, 0.5)})
def _chin_in_palm(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5 + 9 * s, 24)
    _put(cv, OPEN, x, y, d, (x + s * r.whole("elbow", -3, 3), 44), flip=s < 0)


@prop("cheeks_squeezed", replaces=("extras", "mouth"),
      wants={"head_w": (0.0, 0.5), "at_x": (-0.3, 0.3), "tilt": 0.0})  # fmt: skip
def _cheeks(cv, f, r):
    d = _dress(r)
    press = _beats(r, 0, 1)
    for s in (-1, 1):
        x, y = f.at(15.5 + 12 * s, 21)
        _put(cv, FLAT, x - s * press, y, d, (x + 4 * s, 46), flip=s < 0)
    x, y = f.at(15.5, 23)
    if f.open > 0.25:
        cv.oval(x, y, 2, 2 + 2 * f.open, fill=1)
    else:
        cv.art(x, y, " # # \n#.#.#\n #.# \n#.#.#\n # # ", anchor="centre")


@prop("head_scratch", replaces=("extras", "hat"),
      wants={"head_h": (0.0, 0.4), "head_w": (0.0, 0.5), "at_y": 1.0, "at_x": (0.2, 1.0)})  # fmt: skip
def _head_scratch(cv, f, r):
    d = _dress(r)
    x, y = f.at(9, 3)
    _put(cv, OPEN, x + _beats(r, -1, 1), y - 1, d, (-9, 26), turn=2)
    for i in range(r.whole("marks", 1, 3)):
        u = x + 9 + 3 * i
        cv.line([(u, y - 5 + i), (u + 1, y - 3 + i)])


ROOM_BOTH = {"head_w": (0.0, 0.3), "at_x": (-0.3, 0.3), "tilt": 0.0}


@prop("cupped_ear", replaces=("extras", "ears"),
      wants={"head_w": (0.0, 0.2), "at_x": -1.0, "tilt": (-0.3, 0.3)})  # fmt: skip
def _cupped_ear(cv, f, r):
    d = _dress(r, 0)
    x, y = f.at(30.5, 15)
    y += _beats(r, 0, 1)
    _put(cv, FLAT, x + 4, y - 3, d, (x + r.whole("elbow", -5, 3), 46), flip=True)
    n = r.whole("ear", 3, 4)
    cv.oval(x + 1, y, 3.5, n + 1.5, edge=0)
    cv.oval(x + 1, y, 2.5, n + 0.5)
    cv.line([(x + 1, y - 1), (x + 2, y), (x + 1, y + 1)])
    for i in range(r.whole("sound", 0, 2)):
        cv.arc(33, 0, 4 + 3 * i, 4 + 3 * i, 100, 170)


@prop("peek_between_fingers", replaces=("extras", "eyes", "brows"),
      wants={"tilt": 0.0, "head_w": (0.3, 1.0), "at_x": (-0.3, 0.3)})  # fmt: skip
def _peek(cv, f, r):
    d = _dress(r, 0)
    y = f.at(15.5, 13)[1]
    peeks = r.pick("peeks", ((-1,), (1,), (-1, 1)))
    for s, open_ in ((-1, f.open_l), (1, f.open_r)):
        x = round(f.cx) + 7 * s
        if s not in peeks:
            _put(cv, FLAT, x - s, y - 1, d, (x + 6 * s, 46), flip=s > 0)
            continue
        _put(cv, PARTED, x, y, d, (x + 6 * s, 46))
        cv.box(x - 1, y - 3, x + 2, y + 1, 0, 0)
        h = min(3, round(4 * open_))
        look = (f.gaze_x > 0.4) - (f.gaze_x < -0.4)
        if h:
            cv.box(x + look, y + 1 - h, x + 1 + look, y, fill=1)
        else:
            cv.line([(x - 1, y), (x + 2, y)])


@prop("ears_plugged", replaces=("extras", "ears"), wants=ROOM_BOTH)
def _ears_plugged(cv, f, r):
    d = _dress(r)
    push = _beats(r, 0, 1)
    for s in (-1, 1):
        x, y = f.at(15.5 + 13.5 * s, 15)
        _put(cv, SLANT, x + s * push, y, d, (x + s * 8, 46), flip=s > 0)
        if r.chance("din", 0.7):
            z = [(x + s * 3, y - 10), (x + s * 5, y - 8), (x + s * 2, y - 7), (x + s * 4, y - 4)]
            cv.line(z)


@prop("eye_rub", replaces=("extras", "eyes"), wants={"tilt": (-0.4, 0.4)})
def _eye_rub(cv, f, r):
    d = _dress(r)
    who = r.pick("fists", ((-1,), (1,), (-1, 1)))
    turn = 2 * math.pi * r.beat
    for s, open_ in ((-1, f.open_l), (1, f.open_r)):
        x, y = f.at(15.5 + 5.5 * s, 13)
        if s not in who:
            _eye(cv, x, y, open_ * 0.5)
            cv.line([(x - 2, y + 3), (x + 1, y + 3)])
            continue
        dx, dy = round(math.cos(turn) * s), round(math.sin(turn))
        _put(cv, FIST, x + s + dx, y - 3 + dy, d, (x + s * 9, 46), flip=s < 0)


@prop("rest_on_folded_arms", replaces=("extras",),
      wants={"head_h": (0.0, 0.4), "at_y": (-0.2, 0.5), "at_x": (-0.5, 0.5)})  # fmt: skip
def _folded_arms(cv, f, r):
    s, d = r.side(), _dress(r)
    top = max(23, min(25, round(f.cy + f.ry * 0.62)))

    def at(u: float, v: float) -> tuple[float, float]:
        return (u if s > 0 else 31 - u), v

    low = [at(-3, 36), at(1, top + 4), at(6, top + 1), at(25, top + 1), at(30, top + 4), at(34, 36)]
    tone = 1 if d.sleeve == "dark" else 0
    cv.poly([(x, y - 1) for x, y in low], 0, 0)
    cv.poly(low, tone, 1)
    _put(cv, FLAT, *at(7, top + 2), d, at(36, top + 7), turn=1 if s > 0 else 3, flip=s < 0)


@prop("steepled_fingers", replaces=("extras", "mouth"), wants={**ROOM_BELOW, "tilt": 0.0})
def _steepled(cv, f, r):
    d = _dress(r)
    x, y = f.at(15.5, 19)
    w, lift = r.whole("smirk", 7, 8), round(2 * f.curve)
    for s in (-1, 1):
        cv.line([(x + s * (w - 4), y + 3), (x + s * (w - 2), y + 3), (x + s * w, y + 3 - lift)])
    y += _beats(r, 0, 1)
    for s in (-1, 1):
        _arm(cv, (x + s * (4 + d.big), y + 10 + d.big), (x + s * 15, 44), d)
    _put(cv, STEEPLE, x, y, d)


@prop("nose_pinch", replaces=("extras", "nose", "mouth"),
      wants={**ROOM_BELOW, "head_w": (0.4, 1.0), "tilt": (-0.3, 0.3)})  # fmt: skip
def _nose_pinch(cv, f, r):
    s, d = r.side(), _dress(r, big=0, solid=False)
    x, y = f.at(15.5, 18)
    mx, my = f.at(15.5 - 7 * s, 24)
    if f.open > 0.3:
        cv.oval(mx, my, 1.5, 1 + f.open, fill=1)
    else:
        cv.line([(mx - 2, my + 1), (mx - 1, my), (mx + 1, my + 1), (mx + 2, my)])
    cv.box(x - 1, y - 3, x + 1, y + 1, 0, 0)
    cv.line([(x, y - 3), (x, y - 1)])
    _put(cv, PINCH, x, y + 1, d, (x + s * r.whole("elbow", 0, 8), 44), flip=s < 0)
    if r.chance("smell", 0.7):
        for i in range(2):
            u, v = (2 if s > 0 else 28) + s * 3 * i, 8 - _beats(r, 0, 2) - i
            cv.line(
                [(u, v), (u + 1, v - 1), (u + 1, v - 2), (u, v - 3), (u, v - 4), (u + 1, v - 5)]
            )


@prop("fist_on_cheek", replaces=("extras", "mouth"),
      wants={**ROOM_BELOW, "lid_top": (0.3, 0.7), "tilt": (-0.5, 0.5)})  # fmt: skip
def _fist_on_cheek(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5 + 9 * s, 22)
    _put(cv, FIST, x, y, d, (x + s * r.whole("elbow", -4, 3), 44), flip=s < 0)
    cv.arc(x, y - 1, 5, 3, 200, 340)
    mx, my = f.at(15.5 - 3 * s, 23)
    if f.open > 0.3:
        cv.oval(mx, my, 2, 1 + 1.5 * f.open, fill=1)
    else:
        cv.line([(mx - 3 * s, my - round(f.curve)), (mx, my), (mx + 3 * s, my - 2)])


@prop("chin_stroke", replaces=("extras",),
      wants={"head_h": (0.0, 0.3), "head_w": (0.0, 0.6), "at_y": -1.0, "tilt": (-0.3, 0.3)})  # fmt: skip
def _chin_stroke(cv, f, r):
    s, d = r.side(), _dress(r, solid=False)
    x, y = f.at(15.5, 29)
    _put(cv, CRADLE, x, y + 1 + _beats(r, 0, 1), d, (x + s * 12, 44), flip=s < 0)


@prop("call_out", replaces=("extras", "mouth"), wants=ROOM_BOTH)
def _call_out(cv, f, r):
    d = _dress(r)
    x, y = f.at(15.5, 23)
    cv.oval(x, y, 2.5 + f.width, 2 + 3 * f.open, fill=1)
    if f.open > 0.5 and r.chance("tongue"):
        cv.line([(x - 1, y + 2), (x + 1, y + 2)], ink=0)
    for s in (-1, 1):
        _put(cv, CUPPED, x + 4 * s, y - 1, d, (x + s * 14, 44), flip=s > 0)
        for i in range(3):
            u = x + s * (12 + _beats(r, 0, 1))
            cv.line([(u, y - 6 + 3 * i), (u + 2 * s, y - 8 + 4 * i)])


@prop("peekaboo_hands", replaces=("extras",), wants=ROOM_BOTH)
def _peekaboo(cv, f, r):
    d = _dress(r)
    apart = _beats(r, 0, r.whole("apart", 6, 8))
    for s in (-1, 1):
        x, y = round(f.cx) + s * (4 + apart), f.at(15.5, 12)[1]
        _put(cv, FLAT, x, y, d, (x + 5 * s, 46), flip=s < 0)


@prop("brow_shading", replaces=("extras", "brows", "hat"),
      wants={"head_w": (0.0, 0.6), "at_x": (0.0, 1.0), "at_y": 1.0, "tilt": (-0.3, 0.3)})  # fmt: skip
def _brow_shading(cv, f, r):
    d = _dress(r, solid=False)
    x, y = f.at(9, 9)
    _put(cv, VISOR, x, y, d, (x - r.whole("elbow", 14, 24), y + 26))


@prop("sweat_wipe", replaces=("extras", "brows"), wants={"tilt": (-0.3, 0.3)})
def _sweat_wipe(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5, 6)
    x -= s * _beats(r, -2, 3)
    _put(cv, FLAT, x, y, d, (x + 26 * s, y + r.whole("elbow", 6, 26)),
         turn=1 if s > 0 else 3, flip=s < 0)  # fmt: skip
    u = 3 if s > 0 else 28
    for i in range(r.whole("drops", 1, 2)):
        cv.art(u + 2 * s * i, 11 + 7 * i + _beats(r, 0, 3), " # \n#.#\n#.#\n # ", clear=1,
               anchor="centre")  # fmt: skip


@prop("blown_kiss", replaces=("extras", "mouth"),
      wants={"head_w": (0.0, 0.4), "at_x": -1.0, "head_h": (0.0, 0.6), "tilt": (-0.4, 0.2)})  # fmt: skip
def _blown_kiss(cv, f, r):
    d = _dress(r, solid=False)
    x, y = f.at(17, 22)
    cv.art(x, y, "##\n  #\n##\n  #\n##", anchor="centre")
    _put(cv, VISOR, x + 4, y + 7, d, (x - 12, 46))
    small, large = "# #\n###\n # ", " # # \n#####\n#####\n ### \n  #  "
    hollow = " ## ## \n#..#..#\n#.....#\n #...# \n  #.#  \n   #   "
    for i in range(r.whole("hearts", 1, 2)):
        t = (r.beat + i / 2) % 1
        art = small if t < 0.35 else large if r.chance("solid") or t < 0.6 else hollow
        cv.art(x + 6 + 7 * t, y - 1 - 17 * t, art, clear=1, anchor="centre")


@prop("hand_spectacles", replaces=("extras", "eyes", "brows", "glasses"),
      wants={"head_w": (0.0, 0.8), "at_x": (-0.3, 0.3), "tilt": 0.0})  # fmt: skip
def _hand_spectacles(cv, f, r):
    d, n = _dress(r, 0), r.whole("ring", 4, 5)
    y = f.at(15.5, 13)[1]
    fan = r.whole("fan", 0, 1)
    for s, open_ in ((-1, f.open_l), (1, f.open_r)):
        x = round(f.cx) + s * (n + 1)
        _arm(cv, (x + 4 * s, y + n), (x + 9 * s, 46), d)
        for i in range(3):
            tip = (x + s * (1 + (2 + fan) * i), y - n - 5 + i)
            _tube(cv, (x + 2 * s * i, y - 2), tip, 3, 0, 1)
        cv.oval(x, y, n + 0.5, n + 0.5, fill=int(d.glove == "dark"))
        cv.oval(x, y, n - 1.5, n - 1.5)
        _eye(cv, x, y, open_, f.gaze_x)


@prop("mouth_corners_lifted", replaces=("extras", "mouth"), wants=ROOM_BOTH)
def _corners_lifted(cv, f, r):
    d = _dress(r)
    x, y = f.at(15.5, 23)
    lift, w = 1 + _beats(r, 0, 2), r.whole("wide", 5, 6)
    grin = [(x - w, y - lift), (x - w + 2, y + 1), (x + w - 2, y + 1), (x + w, y - lift)]
    if f.open > 0.3:
        cv.poly(grin, 1, 1)
    else:
        cv.line(grin)
    for s in (-1, 1):
        _put(cv, SLANT, x + s * (w + 2), y - lift + 1, d, (x + s * 15, 46), flip=s > 0)


@prop("yawn_pat", replaces=("extras", "mouth"), wants={**ROOM_BELOW, "lid_top": (0.4, 0.9)})
def _yawn_pat(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5, 21)
    x -= 2 * s
    cv.oval(x, y, 4.5 + f.width, 3 + 2 * f.open, fill=1)
    pat = _beats(r, 0, 3)
    _put(cv, FLAT, x + s * (5 + pat), y + 1, d, (x + s * 14, 46), flip=s > 0)


@prop("zipped_lips", replaces=("extras", "mouth"), wants={"tilt": 0.0})
def _zipped(cv, f, r):
    s, d = r.side(), _dress(r, big=0, solid=False)
    x, y = f.at(15.5, 21)
    w = 6
    at = _beats(r, -w, w) if r.chance("pulling", 0.7) else w - 2
    cv.box(x - w - 1, y - 2, x + w + 1, y + 2, 0, 0)
    for u in range(-w, w + 1):
        if u <= at:
            cv.set(x + s * u, y, 1)
            if u % 2 == 0:
                cv.set(x + s * u, y - 1, 1)
                cv.set(x + s * u, y + 1, 1)
        else:
            cv.set(x + s * u, y - 1, 1)
            cv.set(x + s * u, y + 1 + round(f.open), 1)
    u = x + s * at
    cv.box(u - 1, y - 1, u + 1, y + 1, 1)
    cv.line([(u, y + 2), (u, y + 4)])
    _put(cv, PINCH, u, y + 4, d, (u + s * 4, 46), flip=s < 0)


@prop("eyelid_pull", replaces=("extras", "mouth"), wants={"tilt": (-0.3, 0.3)})
def _eyelid_pull(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5 + 5.5 * s, 13)
    pull = _beats(r, 0, 1)
    cv.oval(x, y + 1, 3.5, 4 + pull)
    cv.disc(x + round(f.gaze_x), y, 1.3)
    _put(cv, SLANT, x + s, y + 5 + pull, d, (x + s * 8, 46), flip=s > 0)
    mx, my = f.at(15.5 - 3 * s, 22)
    cv.line([(mx - 4, my - round(f.curve)), (mx - 2, my), (mx + 2, my), (mx + 4, my - 1)])
    cv.art(mx - 1, my, "#####\n#.#.#\n#.#.#\n#...#\n ### " if f.open > 0.3 else
           "#####\n#.#.#\n ### ")  # fmt: skip


@prop("nail_biting", replaces=("extras", "mouth"), wants={"tilt": (-0.3, 0.3)})
def _nail_biting(cv, f, r):
    d = _dress(r)
    x, y = f.at(15.5, 21)
    chatter = _beats(r, 0, 1)
    w = r.whole("wide", 5, 6)
    cv.box(x - w, y - 2, x + w, y + 2, 0, 1)
    for u in range(-w + 2, w, 2):
        cv.line([(x + u, y - 1), (x + u, y)])
    sides = r.pick("hands", ((-1,), (1,), (-1, 1)))
    for s in sides:
        u = x + s * (5 if len(sides) == 2 else 2)
        _put(cv, FLAT, u, y + 3 + chatter, d, (u + s * 8, 46), flip=s > 0)


@prop("cheek_poke", replaces=("extras",),
      wants={"head_w": (0.0, 0.7), "at_x": (0.0, 1.0), "tilt": (-0.4, 0.4)})  # fmt: skip
def _cheek_poke(cv, f, r):
    d = _dress(r)
    x, y = f.at(7, 21)
    x += _beats(r, -1, 1)
    _put(cv, SLANT, x, y, d, (x - r.whole("elbow", 3, 10), 46))
    cv.arc(x + 1, y, 2, 2, -45, 45)


@prop("tear_wipe", replaces=("extras",), wants={"tilt": (-0.3, 0.3)})
def _tear_wipe(cv, f, r):
    s, d = r.side(), _dress(r)
    x, y = f.at(15.5 + 6 * s, 18)
    out = _beats(r, 0, 2)
    _put(cv, SLANT, x + s * out, y + 3, d, (x + s * 9, 46), flip=s > 0)
    drop = r.pick(
        "drop", ("  # \n #.#\n#..#\n#..#\n ## ", " # \n#.#\n#.#\n # ", " # \n # \n###\n###")
    )
    cv.art(x + s * (out - 1), y, drop, flip=s < 0, clear=1, anchor="centre")
    if r.chance("both", 0.6):
        u, v = f.at(15.5 - 6 * s, 17)
        cv.art(u, v + _beats(r, 0, 4), drop, clear=1, anchor="centre")
