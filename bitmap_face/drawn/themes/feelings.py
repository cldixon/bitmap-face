"""Feelings: the marks round and on a face that say what it feels.

Steam, gloom, weather, hearts, bubbles, stars, sweat, shivers, flames and small
companions. Most are drawn in two or three designs, picked by the dice, and many
move with `r.beat`. Places come from the head (`f.cx`, `f.head`, `f.at`), so the
marks stay with a head that is small, moved or turned.
"""

from __future__ import annotations

import math

import numpy as np

from bitmap_face.drawn.kit import prop

ANGRY = {"tilt_l": (0.4, 1.0), "tilt_r": (0.4, 1.0), "curve": (-1.0, -0.3)}
SAD = {"tilt_l": (-1.0, -0.4), "tilt_r": (-1.0, -0.4), "curve": (-1.0, -0.3)}
LOW = {"head_h": (0.0, 0.15), "at_y": (0.8, 1.0)}  # room above the head
SMALL = {"head_w": (0.0, 0.15), "head_h": (0.0, 0.15)}
ASIDE = {"head_w": (0.0, 0.15), "at_x": (-1.0, -0.7)}  # room on the right

HEART = """
 ## ##
#######
#######
 #####
  ###
   #
"""
HEART_OPEN = """
 ## ##
#..#..#
#.....#
 #...#
  #.#
   #
"""
HEART_SMALL = """
## ##
#####
 ###
  #
"""
HEART_TINY = """
# #
###
 #
"""
HEART_BIG = """
 ###   ###
##### #####
###########
###########
 #########
  #######
   #####
    ###
     #
"""
STAR = """
   #
   #
#######
 #####
  ###
 ## ##
 #   #
"""
STAR_SMALL = """
  #
#####
 ###
 # #
"""
SPARK = """
  #
  #
## ##
  #
  #
"""
SPARK_SMALL = """
 #
# #
 #
"""
BOLT = """
   ##
  ##
 ##
#####
  ##
 ##
 #
"""
DROP_SMALL = """
 #
###
###
"""
NOTE = """
  #
  ##
  # #
  #
###
###
"""
NOTE_PAIR = """
  #####
  #...#
  #...#
###.###
###.###
"""
NOTE_OPEN = """
   #
   #
   #
 ###
#..#
 ##
"""
QUESTIONS = (
    """
 ##
#  #
   #
  #
 #

 #
""",
    """
 ###
## ##
   ##
  ##
 ##

 ##
""",
    """
###
   #
   #
 ##
 #

 #
""",
    """
 ####
##  ##
##  ##
   ##
  ##
  ##

  ##
""",
)
EXCLAIM = """
##
##
##
##

##
"""
CLOUDS = (
    """
      ######   #####
  ####......###.....##
 #....................#
#......................##
#........................#
#........................#
 ########################
""",
    """
     #####    ######
   ##.....####......##
 ##...................##
#.......................#
#.......................#
 #######################
""",
    """
    ###
  ##...####
 #.........##
#............#
#............#
 ############
""",
    """
      ####
  ####....#
 #.........##
#............#
#............#
#............#
 ############
""",
)
SWEAT = """
  ##
 #..#
#...#
#..#
###
"""
SWEAT_SMALL = """
 ##
###
##
"""
WIND = (
    """
   ##
     #
#####

#######
       #
     ##
""",
    """
    ##
      #
 #####

 ######
       #
     ##
""",
)
FLAMES = (
    """
  #
  ##
 #.#
 #..#
#.#.#
#...#
""",
    """
 #
 ##
#.#
#..#
#..#
""",
    """
 #
#.#
#.#
""",
)
SNOW = """
# # #
 ###
#####
 ###
# # #
"""
SNOW_SMALL = """
 #
###
 #
"""
DEVIL = """
#     #
#.....#
#######    #
#.###.#   ###
##.#.##    #
#######    #
 #...#     #
  ###     #
 #####   #
 ##### ##
 ##.###
"""
DEVIL_FORK = """
#     # #.#.#
#.....# #.#.#
####### #####
#.###.#   #
##.#.##   #
#######   #
 #...#    #
  ###     #
 ######## #
 #####    #
 ##.##    #
"""
ANGEL = """
   #####

   #####
  #.....#
 ##.#.#.##
#.#.....#.#
#..#####..#
 ###...###
   #...#
  #.....#
  #######
"""
ANGEL_SOLID = """
   #####

   #####
  #.....#
 ##.#.#.##
#.#.....#.#
#..#####..#
 #########
   #####
  #######
  #######
"""


# --------------------------------------------------------------------------- helpers


def _rim(f, deg: float) -> float:
    """How far from the head's middle its edge is, looking along `deg` (0 right, 90 down)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    d = 3.0
    while d < 30:
        x, y = round(f.cx + c * d), round(f.cy + s * d)
        if not (0 <= x < 32 and 0 <= y < 32 and f.head[y, x]):
            break
        d += 0.5
    return d


def _out(f, deg: float, d: float) -> tuple[float, float]:
    """The point `d` pixels beyond the head's edge along `deg`."""
    d += _rim(f, deg)
    return f.cx + d * math.cos(math.radians(deg)), f.cy + d * math.sin(math.radians(deg))


def _top(f) -> int:
    """The row of the top of the head."""
    return round(f.cy - f.ry)


def _roomy(f, r, name: str = "side") -> int:
    """The side of the picture with more room beside the head: -1 left, 1 right."""
    left, right = f.cx - f.rx, 31 - (f.cx + f.rx)
    return r.side(name) if abs(left - right) < 2 else (1 if right > left else -1)


def _grow(mask: np.ndarray, n: int = 1) -> np.ndarray:
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def _put(cv, x, y, text: str, flip: bool = False, clear: int = 1) -> None:
    cv.art(x, y, text, flip=flip, clear=clear, anchor="centre")


def _toned(text: str, tone: str) -> str:
    """Hand art with its paper inside turned to solid ink or to a dither."""
    if tone == "open":
        return text
    rows = text.strip("\n").split("\n")
    return "\n".join(
        "".join(
            "#" if c == "." and (tone == "solid" or (i + j) % 2 == 0) else c
            for i, c in enumerate(row)
        )
        for j, row in enumerate(rows)
    )


def _cloud(cv, r, x: float, base: float, tone: str, big: bool = False) -> None:
    """A flat-bottomed cloud sitting on row `base`."""
    art = CLOUDS[r.whole("cloud", 0, 1) + (0 if big else 2)]
    h = len(art.strip("\n").split("\n"))
    _put(cv, x, base - (h - 1) / 2, _toned(art, tone), flip=r.chance("cloud flip"))


def _free(f, x: float, y: float, pad: int = 1) -> bool:
    """Whether a pixel is on the picture and off the head (and `pad` clear of it)."""
    x, y = round(x), round(y)
    if not (0 <= x < 32 and 0 <= y < 32):
        return False
    return not f.head[max(0, y - pad) : y + pad + 1, max(0, x - pad) : x + pad + 1].any()


# --------------------------------------------------------------------------- anger, heat


PUFFS = (
    "##\n##",
    """
 ##
#..#
#..#
 ##
""",
    """
  ##
 #..##
#.....#
#.....#
 #####
""",
)


@prop("steam_from_ears", wants={**SMALL, "at_x": 0, "at_y": (0.8, 1.0), **ANGRY})
def _steam(cv, f, r):
    design = r.pick("design", ("puffs", "jets", "trail"))
    tone = r.pick("tone", ("open", "open", "solid"))
    n = 2 if design == "jets" else 3
    for s in (-1, 1):
        ex, ey = f.cx + s * (f.rx + 1), f.at(15.5, 14)[1]
        late = r.pick("late", (0, 0.5)) * (s > 0) / n
        for i in range(n):
            t = ((i + r.beat) / n + late) % 1
            size = 0 if t < 0.25 else 1 if t < 0.6 else 2
            if design == "trail":
                size = min(size, 1)
            x = min(28.0, max(3.0, ex + s * (1 + 2 * t)))
            _put(cv, x, max(2, ey - 2 - 13 * t), _toned(PUFFS[size], tone))
        if design == "jets":
            for dy in (0, 2):
                d = 1 + (int(r.beat * 4) + dy) % 2
                cv.line([(ex + s * d, ey + dy), (ex + s * (d + 2), ey + dy)])


@prop("flames_on_head", replaces=("hat",), wants={**LOW, "tilt_l": (0.0, 1.0), "tilt_r": (0, 1)})
def _flames(cv, f, r):
    tone = r.pick("tone", ("open", "open", "solid", "dither"))
    n = r.whole("count", 3, 6)
    spread = r.real("spread", 50, 80)
    flick = int(r.beat * 4)
    for i in range(n):
        deg = -90 + spread * (2 * i / (n - 1) - 1)
        art = FLAMES[r.whole(f"size{i}", 0, 2) if n > 3 else min(i % 2, 1)]
        h = len(art.strip("\n").split("\n"))
        x, y = _out(f, deg, 0)
        lift = 1 if (i + flick) % 2 else 0
        cv.art(x - 2, y - h + 1 - lift, _toned(art, tone), flip=bool((i + flick) % 2), clear=0)
        if lift:
            cv.art(x - 1, y, "#.#" if tone != "solid" else "###")
    if r.chance("ember"):
        t = r.beat
        x, y = _out(f, -90 + r.real("ember at", -30, 30), 7 + 3 * t)
        cv.set(int(x), int(y))


@prop("storm_cloud_lightning", replaces=("hat",), wants={**LOW, **ANGRY, **ASIDE})
def _storm(cv, f, r):
    s = _roomy(f, r)
    w = 14
    x = f.cx + s * r.real("off", 4, 7)
    base = max(5, _top(f) - r.whole("gap", 0, 2))
    flash = r.beat < 0.55
    design = r.pick("bolt", ("long", "sprite", "fork"))
    bx = min(28, max(3, f.cx + s * (f.rx + r.real("bolt at", 3, 4.5))))
    if flash and design == "sprite":
        _put(cv, bx, base + 4, BOLT, flip=s < 0)
    elif flash:
        fall = r.whole("fall", 4, 6)
        pts = [(bx + 2, base), (bx - 1, base + fall), (bx + 2, base + fall)]
        pts += [(bx - 1, base + 2 * fall), (bx + 1, base + 2 * fall), (bx - 1, base + 3 * fall)]
        cv.line(pts, ink=0, thick=3)
        cv.line(pts, thick=2 if design == "long" else 1)
        if design == "fork":
            mx, my = pts[2]
            cv.line([(mx, my), (mx + s * 3, my + 3), (mx + s * 2, my + 6)])
    _cloud(cv, r, x, base, r.pick("tone", ("solid", "solid", "dither")))
    if not flash and r.chance("rumble"):
        for k in (-1, 1):
            cv.line([(x + k * (w / 2 + 2), base - 4), (x + k * (w / 2 + 3), base - 2)])


@prop(
    "rage_static_zigzag", replaces=("hat",), wants={**LOW, "open_l": (0.8, 1), "open_r": (0.8, 1)}
)
def _static(cv, f, r):
    design = r.pick("design", ("band", "sparks", "crown"))
    flip = int(r.beat * 4) % 2
    top = _top(f)
    if design == "band":
        for row in range(r.whole("rows", 1, 2)):
            y = top - 3 - 4 * row
            w = f.rx * r.real(f"reach{row}", 0.6, 1.0)
            xs = np.arange(f.cx - w, f.cx + w + 1, r.whole("pitch", 2, 3))
            cv.line([(x, y + (1.5 if (i + flip + row) % 2 else -1.5)) for i, x in enumerate(xs)])
    elif design == "sparks":
        for i in range(r.whole("count", 3, 5)):
            deg = -90 + (i - 2) * r.real("fan", 22, 34) + r.real(f"jit{i}", -6, 6)
            k = 1 if (i + flip) % 2 else -1
            pts = [_out(f, deg + k * j * 5 * (-1) ** j, 2 + 1.7 * j) for j in range(4)]
            cv.line(pts)
    else:
        degs = np.arange(-170, -9, r.whole("step", 9, 13))
        pts = [_out(f, d, 1 + (3.5 if (i + flip) % 2 else 0.5)) for i, d in enumerate(degs)]
        cv.line(pts)


# --------------------------------------------------------------------------- gloom, sorrow


@prop(
    "gloom_lines_forehead", replaces=("hat",), wants={**SAD, "raise_l": (-1, 0), "raise_r": (-1, 0)}
)
def _gloom(cv, f, r):
    design = r.pick("design", ("lines", "tone", "bars"))
    s = r.pick("where", (-1, 1, 0, 0))
    pitch = {"lines": 3, "bars": 4}.get(design) or r.whole("pitch", 2, 3)
    sink = 1 if r.beat > 0.5 else 0
    x0 = f.cx + s * f.rx * 0.3
    half = f.rx * (0.45 if s else 0.7)
    cols = [int(x) for x in np.arange(x0 - half, x0 + half + 1, pitch)]
    brow = f.at(15.5, 5)[1]
    for i, x in enumerate(cols):
        if not 0 <= x < 32 or not f.head[:, x].any():
            continue
        y0 = int(np.argmax(f.head[:, x])) + 2
        far = abs(x - x0) / half
        y1 = brow - 2 - int(2 * far * (i % 2)) - r.whole(f"short{i}", 0, 2) + sink * (i % 2)
        y1 = max(y1, y0 + 2 + i % 2)
        if design == "lines":
            cv.line([(x, y0), (x, y1)])
        elif design == "bars":
            cv.box(x, y0, x + 1, y1, fill=1)
        else:
            band = (cv._xs >= x - 1) & (cv._xs <= x + pitch - 2) & (cv._ys >= y0) & (cv._ys <= y1)
            cv.shade(band & f.head, 0.5)


@prop(
    "personal_rain_cloud",
    replaces=("hat",),
    wants={"head_w": 0, "head_h": 0, "at_y": 1, "curve": (-1.0, -0.2)},
)
def _rain(cv, f, r):
    s = r.side()
    w = 28
    x = 15.5 + (f.cx - 15.5) / 2 + s * r.real("off", 0, 2)
    base = max(6, _top(f) - r.whole("gap", 3, 4))
    design = r.pick("rain", ("dashes", "slant", "drops"))
    lean = s if design == "slant" else 0
    pitch = 5 if design == "drops" else r.whole("pitch", 3, 4)
    fall = 6 if design == "drops" else 4
    for i, cx in enumerate(np.arange(x - w / 2 + 2, x + w / 2 - 1, pitch)):
        shift = (r.beat * fall + i * 2.3) % fall
        for y in np.arange(base + 1 + shift, 32, fall):
            px = cx + lean * (y - base) * 0.5
            if not (_free(f, px, y, 0) and _free(f, px + lean, min(31, y + 1), 0)):
                if _free(f, px, y, 0) and r.chance("splash"):
                    cv.set(int(px) - 1, int(y) - 1)
                    cv.set(int(px) + 1, int(y) - 1)
                break
            if design == "drops":
                cv.art(px - 1, y - 1, " # \n###")
            else:
                cv.line([(px, y), (px + lean, y + 1)])
    _cloud(cv, r, x, base, r.pick("tone", ("open", "dither", "solid")), big=True)


@prop("broken_heart", replaces=("hat",), wants={**LOW, **SAD})
def _broken(cv, f, r):
    art = HEART_BIG
    rows = art.strip("\n").split("\n")
    h, w = len(rows), max(map(len, rows))
    solid = np.array([[c == "#" for c in row.ljust(w)] for row in rows])
    crack = [
        w // 2 + (0, -1, 0, 1, 0, -1, 0, 0, 0)[(j + r.whole("zig", 0, 3)) % 9] for j in range(h)
    ]
    apart = int(1.9 * abs(r.wave(1))) if r.chance("drifts", 0.7) else r.whole("gap", 0, 1)
    s = _roomy(f, r)
    x0 = int(f.cx + s * r.real("off", 0, 7)) - w // 2
    y0 = max(0, _top(f) - h - r.whole("lift", 0, 1))
    outline = r.chance("outline", 0.3)
    for side in (-1, 1):
        part = np.zeros((32, 32), bool)
        drop = 1 if side == r.side("sag") else 0
        for j in range(h):
            for i in range(w):
                on = solid[j, i] and (i < crack[j] if side < 0 else i > crack[j])
                px, py = x0 + i + side * apart, y0 + j + drop
                if on and 0 <= px < 32 and 0 <= py < 32:
                    part[py, px] = True
        cv.px[_grow(part)] = 0
        cv.shape(part, fill=0 if outline else 1)
    if r.chance("falling bit"):
        cv.set(x0 + w // 2, y0 + h + 1 + int(2 * r.beat))


@prop(
    "tear_streams",
    replaces=("extras",),
    wants={
        "tears": 0,
        "curve": (-1, -0.4),
        "open": (0.2, 0.9),
        "tilt_l": (-1, -0.3),
        "tilt_r": (-1, -0.3),
    },
)
def _streams(cv, f, r):
    design = r.pick("design", ("ribbons", "beads", "rivers"))
    full = 2.2 + 2.4 * f.eye_size
    for s in (-1, 1):
        ex, ey = f.at(15.5 + s * 6.5, 13)
        top = int(ey + full) + 1
        bottom = int(f.cy + f.ry * r.real("length", 0.55, 0.8))
        if design == "beads":
            for y in np.arange(top + (r.beat * 5 + (s > 0) * 2.5) % 5, bottom + 2, 5):
                cv.art(ex - 1, y - 1, DROP_SMALL, clear=1)
            continue
        wide = 4 if design == "rivers" else r.whole("wide", 2, 3)
        x0 = ex - wide // 2
        cv.box(x0 - 1, top, x0 + wide + 1, bottom, edge=None)
        for y in range(top, bottom):
            cv.set(x0, y)
            cv.set(x0 + wide, y)
            if design == "rivers" and (y - int(r.beat * 4)) % 4 < 2:
                cv.set(x0 + 2, y)
        cv.art(x0 - 1, bottom, "#" + "." * (wide + 1) + "#\n " + "#" * (wide + 1))


# --------------------------------------------------------------------------- joy, love


@prop("joy_sun_rays", wants={**SMALL, "curve": (0.4, 1.0)})
def _rays(cv, f, r):
    design = r.pick("design", ("lines", "long_short", "beads", "dashes"))
    n = r.whole("count", 5, 8) * 2
    arc = r.pick("arc", (360, 360, 220))
    turn = r.real("turn", 0, 30)
    swap = int(r.beat * 2)
    for i in range(n):
        deg = -90 - arc / 2 + arc * (i + 0.5) / n + (turn if arc == 360 else 0)
        long = (i + swap) % 2
        if design == "beads":
            if long:
                cv.art(*_out(f, deg, 3.5), "##\n##", anchor="centre")
            else:
                cv.line([_out(f, deg, 2), _out(f, deg, 4)])
        elif design == "dashes":
            d = 1.5 + 2 * r.beat
            cv.line([_out(f, deg, d), _out(f, deg, d + 1)])
            cv.line([_out(f, deg, d + 3)] * 2)
        else:
            far = 3 + long * (2 if design == "long_short" else 1)
            cv.line([_out(f, deg, 2 - (design == "long_short") * long), _out(f, deg, far)])


@prop("hearts_floating_up", replaces=("hat",), wants={**LOW, "curve": (0.3, 1.0)})
def _hearts(cv, f, r):
    n = r.whole("count", 2, 4)
    s = r.side()
    spread = r.chance("spread")
    big = r.pick("big", (HEART, HEART_OPEN))
    top = _top(f)
    for i in range(n):
        t = (i / n + r.beat) % 1
        x = f.cx + (s * (i - (n - 1) / 2) * 7 if spread else s * (4 + 5 * t)) + r.wave(1, i / n)
        y = top - 1 - t * (top + 1) if not spread else top - 3 - 5 * t
        art = HEART_TINY if t < 0.3 else HEART_SMALL if t < 0.62 else big
        _put(cv, x, y, art)


@prop(
    "laughing_tears",
    replaces=("extras",),
    wants={
        "curve": (0.6, 1),
        "open": (0.4, 1),
        "open_l": 0,
        "open_r": 0,
        "tears": 0,
        "closed_curve": (0.5, 1),
        "raise_l": (0.2, 0.8),
        "raise_r": (0.2, 0.8),
    },
)
def _laugh(cv, f, r):
    design = r.pick("design", ("drops", "spray", "one"))
    only = r.side("only")
    bob = round(r.wave(0.8))
    for s in (-1, 1):
        ex, ey = f.at(15.5 + s * 9, 15.5)
        if design == "spray":
            for k in range(3):
                t = (r.beat + k / 3) % 1
                x, y = ex + s * (1 + 4 * t), ey - 5 * t + 6 * t * t
                cv.art(x, y, "##\n##" if k % 2 else "#", clear=1)
        elif design == "drops" or s == only:
            art = "##\n#.##\n #..#\n #..#\n  ##" if r.chance("open") else "#\n ##\n ###\n ###\n  #"
            _put(cv, ex, ey + bob * s, art, flip=s < 0)


@prop("confetti_shower", wants={**SMALL, "curve": (0.5, 1.0), "open": (0.3, 1.0)})
def _confetti(cv, f, r):
    bits = (
        "##\n##",
        "#\n #\n  #",
        "  #\n #\n#",
        "###",
        "###\n#.#\n###",
        "#\n##\n###",
        " #\n###\n #",
        "##\n##",
        "#\n#\n#",
        " ##\n#",
    )
    step = r.whole("step", 3, 4)
    for i, x in enumerate(range(1, 31, step)):
        art = r.pick(f"bit{i}", bits)
        y0 = r.whole(f"y{i}", 0, 7)
        for y in np.arange((y0 + 8 * r.beat) % 8 - 2, 32, 8):
            px = x + r.whole(f"dx{i}", 0, step - 2) + round(math.sin(y / 3 + i))
            if _free(f, px + 1, y + 1, 2):
                cv.art(px, y, art)
    if r.chance("streamers", 0.4):
        for s in (-1, 1):
            x = 15.5 + s * 14
            cv.line(
                [(x + math.sin(y * 0.9 + r.beat * 6.283), y) for y in range(r.whole("len", 9, 16))]
            )


@prop(
    "musical_mood",
    replaces=("hat",),
    wants={
        **LOW,
        "curve": (0.2, 1),
        "open_l": (0, 0.3),
        "open_r": (0, 0.3),
        "closed_curve": (0.3, 1),
    },
)
def _music(cv, f, r):
    design = r.pick("design", ("bob", "staff", "rise"))
    notes = (NOTE, NOTE_PAIR, NOTE_OPEN)
    n = r.whole("count", 2, 3)
    top = _top(f)
    if design == "staff":
        for k in (0, 2):
            cv.line(
                [(x, top - 3 - k + math.sin(x / 3 + r.beat * 6.283) * 1.2) for x in range(1, 31)]
            )
    for i in range(n):
        art = r.pick(f"note{i}", notes)
        if design == "rise":
            t = (i / n + r.beat) % 1
            s = r.side()
            x, y = f.cx + s * (2 + 9 * t), top - 2 - 5 * t + r.wave(1, i / n)
        else:
            x = f.cx + (i - (n - 1) / 2) * (20 / n) + r.real(f"x{i}", -1, 1)
            y = top - 4 + r.wave(1.2, i / n)
        _put(cv, x, y, art, flip=r.chance(f"flip{i}", 0.3))


@prop("blush_hatching", replaces=("extras",), wants={"blush": 0, "curve": (-0.2, 1.0)})
def _blush(cv, f, r):
    design = r.pick("design", ("hatch", "tone", "ticks", "across", "swirl"))
    n = r.whole("strokes", 2, 4)
    lean = r.side("lean")
    if design == "across":
        x0, y = f.at(5.5, 19)
        x1, _ = f.at(25.5, 19)
        for x in range(x0, x1 + 1, 2):
            if abs(x - (x0 + x1) / 2) > 1.5:
                cv.line([(x, y + 1), (x + lean, y - 1)])
        return
    for s in (-1, 1):
        x, y = f.at(15.5 + s * 9.5, 19.5)
        if design == "tone":
            rx = r.real("rx", 2.2, 3.4)
            cv.shade(cv.ellipse_mask(x, y, rx, rx * 0.6) & f.head, r.pick("tone", (0.5, 0.5, 0.25)))
        elif design == "swirl":
            cv.art(x - 2, y - 2, " ###\n#   #\n# # #\n#  ##\n ##", flip=s < 0)
        else:
            for k in range(n):
                px = x + (k - (n - 1) / 2) * 2
                tall = 1 if design == "hatch" else 0.5 + (k % 2)
                cv.line([(px - (design == "hatch") * lean, y + tall), (px + lean * 0, y - tall)])


# --------------------------------------------------------------------------- shock, fear, cold


@prop(
    "shock_burst",
    wants={
        **SMALL,
        "at_y": (0.7, 1),
        "open": (0.3, 1),
        "open_l": (0.85, 1),
        "open_r": (0.85, 1),
        "raise_l": (0.4, 1),
        "raise_r": (0.4, 1),
    },
)
def _shock(cv, f, r):
    design = r.pick("design", ("burst", "strokes", "bangs"))
    pulse = int(r.beat * 2)
    if design == "burst":
        n = r.whole("points", 8, 11) * 2
        pts = [_out(f, 360 * i / n, 4.2 if (i + pulse) % 2 else 1.6) for i in range(n)]
        cv.line([*pts, pts[0]])
        return
    for g in range(r.whole("groups", 3, 5)):
        mid = -90 + (g - 1) * r.real("fan", 48, 60) + r.real("turn", -10, 10)
        if design == "bangs":
            if g < 3:
                x, y = _out(f, -90 + (g - 1) * 48, 4)
                art = EXCLAIM
                _put(cv, x, max(3, y - pulse), art)
            continue
        for k in (-1, 0, 1):
            deg, far = mid + k * 11, 3.5 + pulse * 0.8 - abs(k)
            cv.line([_out(f, deg, 1.5 + pulse * 0.8), _out(f, deg, far)])


@prop(
    "sweat_flying_off",
    replaces=("extras",),
    wants={**ASIDE, "sweat": 0, "raise_l": (0.2, 1), "raise_r": (0.2, 1)},
)
def _sweat(cv, f, r):
    tone = r.pick("tone", ("open", "solid"))
    s = _roomy(f, r)
    n = r.whole("count", 2, 3)
    mid = r.real("aim", -40, -20)
    for i in range(n):
        deg = mid + (i - (n - 1) / 2) * r.real("fan", 34, 42)
        x, y = _out(f, deg if s > 0 else 180 - deg, 3 + 2.5 * ((r.beat + i / n) % 1))
        big = i == r.whole("big", 0, 1)
        _put(cv, x, max(2, y), _toned(SWEAT if big else SWEAT_SMALL, tone), flip=s < 0)


@prop("shivering_double_outline", wants={"head_w": (0.0, 0.4), "head_h": (0.0, 0.4)})
def _shiver(cv, f, r):
    design = r.pick("design", ("ghost", "dashes", "marks"))
    step = int(r.beat * 4)
    rim = f.head & ~(
        f.head
        & np.roll(f.head, 1, 0)
        & np.roll(f.head, -1, 0)
        & np.roll(f.head, 1, 1)
        & np.roll(f.head, -1, 1)
    )
    near = _grow(f.head)
    if design == "ghost":
        shift = r.whole("shift", 2, 3) * (1 if step % 2 else -1)
        cv.px[np.roll(rim, shift, axis=1) & ~near] = 1
        if r.chance("both"):
            cv.px[np.roll(rim, -shift, axis=1) & ~near & (cv._ys % 2 == 0)] = 1
        return
    ring = _grow(f.head, 3) & ~_grow(f.head, 2)
    ang = np.degrees(np.arctan2(cv._ys - f.cy, cv._xs - f.cx))
    if design == "dashes":
        cv.px[ring & (((ang + step * 6) // 12) % 2 == 0)] = 1
    else:
        reach = r.real("reach", 22, 40)
        side = (np.abs(ang) < reach) | (np.abs(ang) > 180 - reach)
        cv.px[ring & side] = 1
        if step % 2:
            cv.px[
                _grow(f.head, 5)
                & ~_grow(f.head, 4)
                & side
                & (np.abs(np.sin(np.radians(ang))) < 0.4)
            ] = 1


@prop(
    "goosebumps",
    wants={"head_w": (0.0, 0.5), "head_h": (0.0, 0.5), "open_l": (0.7, 1), "open_r": (0.7, 1)},
)
def _goose(cv, f, r):
    design = r.pick("design", ("bumps", "hairs", "prickle"))
    pitch = r.whole("pitch", 9, 14)
    lo, hi = r.pick("arc", ((-180, 180), (-200, 20), (-180, 180)))
    twitch = int(r.beat * 2)
    for i, deg in enumerate(range(lo, hi, pitch)):
        if design == "bumps":
            x, y = _out(f, deg, 0.6)
            cv.set(round(x), round(y))
        elif design == "hairs":
            cv.line(
                [_out(f, deg, 1), _out(f, deg + 4 * (-1) ** (i + twitch), 2 + (i + twitch) % 2)]
            )
        else:
            x, y = _out(f, deg, 1.2 + (i + twitch) % 2)
            cv.set(round(x), round(y))
            x, y = _out(f, deg + pitch / 2, -2.6)
            cv.set(round(x), round(y))


@prop("cold_breath", wants={**ASIDE, "open": (0.1, 0.4), "tilt_l": (-0.8, 0), "tilt_r": (-0.8, 0)})
def _cold(cv, f, r):
    s = _roomy(f, r)
    mx, my = f.at(15.5, 22.5)
    design = r.pick("design", ("mist", "dotted"))
    n = r.whole("blobs", 2, 3)
    for i in range(n):
        t = (i + r.beat) / n
        x, y = mx + s * (f.rx - 4 + 9 * t), my - 1 - 4 * t + r.wave(0.5, i / n)
        blob = cv.ellipse_mask(x, y, 1.8 + 2.4 * t, 1.5 + 1.8 * t)
        if design == "mist":
            cv.px[_grow(blob)] = 0
            cv.shade(blob, 0.5)
        else:
            cv.px[blob] = 0
            cv.px[(_grow(blob) & ~blob) & ((cv._xs + cv._ys) % 2 == 0)] = 1
    flakes = r.whole("flakes", 0, 3)
    for k in range(flakes):
        x = f.cx + s * (f.rx + 2 + 2 * (k % 2)) + (k == 2) * -s * 14
        y = (r.whole(f"fy{k}", 0, 9) + 10 * r.beat) % 10 + (0 if k < 2 else -1)
        if k == 0:
            _put(cv, x, max(2, y), SNOW)
        elif _free(f, x, y, 2):
            _put(cv, x, y, SNOW_SMALL)


@prop(
    "sigh_puff",
    wants={
        "head_w": 0,
        "at_x": (-1, -0.9),
        "curve": (-0.6, 0),
        "open": (0.05, 0.25),
        "lid_top": (0.3, 0.8),
    },
)
def _sigh(cv, f, r):
    s = _roomy(f, r)
    y = f.at(15.5, 22.5)[1] + r.whole("drop", 0, 2)
    edge = f.cx + s * f.rx
    design = r.pick("design", ("cloud", "wind"))
    tone = r.pick("tone", ("open", "open", "dither"))
    t = r.beat
    if design == "wind":
        art = WIND[int(t * 2) % 2]
        cv.art(edge + s * 5.5, y, art, flip=s < 0, clear=1, anchor="centre")
        return
    if t < 0.5:
        cv.line([(edge + s * 1.5, y), (edge + s * 2.5, y)])
    _put(cv, edge + s * (5 + 1.5 * t), y + 1, _toned(PUFFS[2], tone), flip=s < 0)


@prop("spotlight_beam", wants={**SMALL, "at_y": (0.3, 1.0), "at_x": (-0.6, 0.6)})
def _spot(cv, f, r):
    ax, ay = 15.5 + r.pick("from", (-1, 0, 1)) * r.real("far", 10, 16), -3.0
    rad = max(f.rx, f.ry) + r.real("halo", 1.5, 3)
    dx, dy = f.cx - ax, f.cy - ay
    dist = math.hypot(dx, dy)
    half = math.asin(min(0.95, rad / dist))
    px, py = cv._xs - ax, cv._ys - ay
    along = (px * dx + py * dy) / dist
    off = np.abs(px * dy - py * dx) / dist
    beam = (along > 0) & (along < dist) & (off <= along * math.tan(half))
    beam |= cv.ellipse_mask(f.cx, f.cy, rad, rad)
    if r.chance("pool"):
        beam |= cv.ellipse_mask(f.cx, f.cy + f.ry + 1, rad + 2, 2.5)
    dark = ~beam & ~_grow(f.head)
    tone = r.pick("tone", (0.5, 0.75, 1.0, 0.5))
    if tone == 1.0:
        cv.px[dark] = 1
    else:
        cv.shade(dark, tone)
    if r.chance("dust"):
        k = int(r.beat * 4)
        x, y = ax + dx * (0.2 + 0.1 * k), ay + dy * (0.2 + 0.1 * k) - 2
        if _free(f, x, y, 2):
            cv.set(int(x), int(y))


# --------------------------------------------------------------------------- thinking, puzzling


@prop(
    "confusion_scribble",
    replaces=("hat",),
    wants={**LOW, "raise_l": (0.3, 1.0), "raise_r": (-1.0, -0.2)},
)
def _scribble(cv, f, r):
    design = r.pick("design", ("spiral", "pair"))
    x0, y0 = f.cx + r.real("off", -4, 4), max(4, _top(f) - 5)
    turn, way = r.beat * 2 * math.pi, r.side("way")
    turns = r.real("turns", 1.5, 2.1)
    spots = [(x0, way, 4.4)]
    if design == "pair":
        spots = [(x0 - 5, way, 4.4), (x0 + 5, -way, r.real("second", 2.8, 4.4))]
    for x, hand, size in spots:
        pts = [
            (
                x + size * t * hand * math.cos(turns * 6.283 * t + turn),
                y0 + size * t * math.sin(turns * 6.283 * t + turn),
            )
            for t in np.linspace(0, 1, 60)
        ]
        cv.line(pts)
    if design == "spiral":
        for i in range(r.whole("specks", 0, 2)):
            cv.art(x0 + (8 if i else -8), y0 + 1 - 2 * i, "##\n##", anchor="centre")


@prop(
    "question_marks",
    replaces=("hat",),
    wants={**LOW, "raise_l": (0.3, 1.0), "raise_r": (-0.6, 0.3)},
)
def _questions(cv, f, r):
    n = r.whole("count", 1, 3)
    top = _top(f)
    for i in range(n):
        art = QUESTIONS[r.whole(f"design{i}", 0, 3) if n > 1 else r.pick("big", (1, 3, 3, 0))]
        x = f.cx + (i - (n - 1) / 2) * r.real("gap", 7, 9) + r.real("off", -4, 4) * (n < 3)
        y = top - 5 + round(r.wave(1, i / 3)) + (1 if i == 1 else 0) * r.whole("dip", -1, 1)
        _put(cv, x, max(3.5, y), art, flip=r.chance(f"flip{i}", 0.3))


@prop("ellipsis_filling_up", replaces=("hat",), wants={**LOW, "gaze_y": (-1.0, -0.2)})
def _ellipsis(cv, f, r):
    shape = r.pick("shape", ("round", "square", "diamond"))
    full = {"round": " # \n###\n # ", "square": "###\n###\n###", "diamond": " # \n###\n # "}[shape]
    ring = {"round": " # \n#.#\n # ", "square": "###\n#.#\n###", "diamond": "...\n.#.\n..."}[shape]
    if shape == "round":
        full = " ## \n####\n####\n ## "
        ring = " ## \n#..#\n#..#\n ## "
    gap = r.whole("gap", 5, 6)
    lit = int(r.beat * 4)
    x0, y0 = f.cx + r.real("off", -5, 5), _top(f) - r.whole("up", 4, 5)
    if r.chance("bubble"):
        s = r.side()
        full, ring = "###\n###\n###", "#"
        cv.oval(x0, y0, gap + 4.5, 3.6)
        cv.art(x0 + s * 2 - 1, y0 + 3, "#.#\n## " if s < 0 else "#.#\n ##")
    for i in range(3):
        hop = 1 if i == lit - 1 and r.chance("hop") else 0
        _put(cv, x0 + (i - 1) * gap, y0 - hop, full if i < lit else ring, clear=0)


GEAR = (
    """
    ###
 ## ### ##
 #########
  #######
####...####
####...####
####...####
  #######
 #########
 ## ### ##
    ###
""",
    """
  ##   ##
  ### ###
###########
###########
  ##...##
  ##...##
  ##...##
###########
###########
  ### ###
  ##   ##
""",
)


@prop("gear_turning", replaces=("hat",), wants={**LOW, "head_w": (0.0, 0.5), "gaze_y": (-1, -0.3)})
def _gear(cv, f, r):
    s = _roomy(f, r)
    x, y = min(26.0, max(5.0, f.cx + s * r.real("off", 5, 9))), max(5, _top(f) - 4)
    wheels = [(x, y, 0)]
    if r.chance("two", 0.4):
        x = min(26.0, max(16.0, f.cx + 5.5))
        wheels = [(x, y, 0), (x - 11, y, 1)]
    for i, (gx, gy, phase) in enumerate(wheels):
        art = GEAR[(int(r.beat * 4) + phase) % 2]
        tone = r.pick(f"tone{i}", ("solid", "solid", "open"))
        _put(cv, gx, gy, art)
        if tone == "open":
            inside = np.zeros((32, 32), bool)
            x0, y0 = math.floor(gx - 4.5), math.floor(gy - 4.5)
            for j, row in enumerate(art.strip("\n").split("\n")):
                for k, c in enumerate(row):
                    if c != " " and 0 <= x0 + k < 32 and 0 <= y0 + j < 32:
                        inside[y0 + j, x0 + k] = True
            cv.shape(inside)
            cv.art(gx, gy, "###\n#.#\n###", anchor="centre")


FISH = """
#  ##
###.##
######
#  ##
"""
SMALL_Q = """
##
  #
 #

 #
"""
ZED = """
####
  #
 #
####
"""


@prop(
    "thought_bubble", replaces=("hat",), wants={**LOW, "head_w": (0.0, 0.3), "gaze_y": (-1.0, -0.3)}
)
def _thought(cv, f, r):
    s = _roomy(f, r)
    bx = min(24.0, max(7.0, f.cx + s * r.real("off", 4, 9)))
    by, rx, ry = 4.0, r.real("rx", 6.3, 7.5), 3.8
    for k, (d, rad) in enumerate(((0.5, 0.6), (2.6, 1.2))):
        if (k + int(r.beat * 2)) % 2 == 0 or r.chance("steady"):
            x, y = _out(f, -90 + s * (48 - 14 * k), d)
            cv.oval(x - s * k, y, rad, rad, fill=0)
    mask = cv.ellipse_mask(bx, by, rx, ry)
    if r.chance("cloudy"):
        for i in range(8):
            a = i * math.pi / 4 + r.real("lump", 0, 0.7)
            mask |= cv.ellipse_mask(
                bx + (rx - 1) * math.cos(a), by + (ry - 1) * math.sin(a), 2, 1.8
            )
    cv.px[_grow(mask)] = 0
    cv.shape(mask)
    inside = r.pick("inside", (HEART_SMALL, STAR_SMALL, FISH, SMALL_Q, ZED, SPARK))
    _put(cv, bx, by + round(r.wave(0.6)), inside, clear=0)


@prop("speech_bubble", replaces=("hat",), wants={**LOW, "head_w": (0.0, 0.4), "open": (0.2, 0.8)})
def _speech(cv, f, r):
    s = _roomy(f, r)
    w, h = r.whole("w", 12, 16), r.whole("h", 7, 8)
    x0 = int(min(31 - w, max(0, f.cx + s * r.real("off", 2, 8) - w / 2)))
    mask = (cv._xs >= x0) & (cv._xs <= x0 + w) & (cv._ys >= 0) & (cv._ys <= h)
    if r.chance("round"):
        mask = cv.ellipse_mask(x0 + w / 2, h / 2, w / 2 + 0.5, h / 2 + 0.5)
    else:
        for cx, cy in ((x0, 0), (x0 + w, 0), (x0, h), (x0 + w, h)):
            mask[cy, cx] = False
    cv.px[_grow(mask)] = 0
    cv.shape(mask)
    tx = x0 + w // 2 - s * r.whole("tail", 1, 3)
    cv.art(tx - 1, h, "#..#\n#.#\n##\n#" if s < 0 else "#..#\n #.#\n  ##\n   #", clear=0)
    says = r.pick("says", ("squiggle", "scrawl", "bang", "dots", "heart", "lines"))
    mx, my = x0 + w / 2, h / 2
    if says == "squiggle":
        ph = r.beat * 6.283
        cv.line([(x, my + 1.6 * math.sin(x * 1.3 + ph)) for x in range(x0 + 2, x0 + w - 1)])
    elif says == "scrawl":
        k = int(r.beat * 2)
        cv.line([(x0 + 2 + i * (w - 4) / 7, my + (2 if (i + k) % 2 else -2)) for i in range(8)])
    elif says == "bang":
        _put(cv, mx - 2, my, EXCLAIM, clear=0)
        _put(cv, mx + 2, my, r.pick("second", (EXCLAIM, QUESTIONS[2])), clear=0)
    elif says == "dots":
        for i in range(3):
            cv.art(mx - 5 + i * 4, my - (i == int(r.beat * 3)), "##\n##")
    elif says == "heart":
        _put(cv, mx, my, HEART_SMALL if r.beat < 0.5 else HEART, clear=0)
    else:
        for j in range(2, h - 1, 2):
            cv.line([(x0 + 2, j), (x0 + w - 2 - r.whole(f"short{j}", 0, 5), j)])


@prop(
    "stars_circling",
    replaces=("hat",),
    wants={**LOW, "open_l": (0.1, 0.5), "open_r": (0.5, 1.0), "curve": (-0.5, 0.2)},
)
def _circling(cv, f, r):
    design = r.pick("design", ("stars", "sparks", "big"))
    n = r.whole("count", 3, 4)
    a, b = r.real("wide", 8, 11), r.real("deep", 2.0, 2.8)
    y0 = _top(f) - 3
    way = r.side("way")
    if r.chance("trail"):
        for deg in range(180, 360, 30):
            cv.set(
                int(f.cx + a * math.cos(math.radians(deg))),
                int(y0 + b * math.sin(math.radians(deg))),
            )
    for i in range(n):
        th = way * 2 * math.pi * (i + r.beat) / n
        x, y, front = f.cx + a * math.cos(th), y0 + b * math.sin(th), math.sin(th) > -0.2
        if design == "stars":
            _put(cv, x, y, STAR_SMALL if front else SPARK_SMALL)
        elif design == "sparks":
            _put(cv, x, y, SPARK if front else "#")
        else:
            _put(cv, x, y - 1, STAR if front else STAR_SMALL)


# --------------------------------------------------------------------------- company


def _companion(cv, f, r, s: int, art: str, lift: int) -> tuple[int, int]:
    """A small figure standing in a bottom corner; gives back the middle of its head."""
    rows = art.strip("\n").split("\n")
    w, h = max(map(len, rows)), len(rows)
    x0, y0 = (32 - w if s > 0 else 0), 32 - h - lift
    cv.art(x0, y0, art, flip=s > 0, clear=1)
    return (x0 + w - 4 if s > 0 else x0 + 3), y0 + 3


def _whisper(cv, f, r, s: int, x: int, y: int) -> None:
    """Two small strokes from the companion towards the ear."""
    k = int(r.beat * 2)
    for i in range(2):
        px, py = x - s * (6 + 2 * i + k), y - 3 - 2 * i - k
        if _free(f, px, py, 1):
            cv.line([(px, py), (px - s, py - 1)])


@prop(
    "shoulder_devil",
    wants={
        **SMALL,
        "at_y": (-1.0, -0.8),
        "tilt_l": (0.2, 1.0),
        "tilt_r": (0.2, 1.0),
        "curve": (0.2, 1.0),
    },
)
def _devil(cv, f, r):
    s = r.side()
    art = r.pick("design", (DEVIL, DEVIL_FORK))
    x, y = _companion(cv, f, r, s, art, int(r.beat * 2) % 2)
    if r.chance("whisper", 0.7):
        _whisper(cv, f, r, s, x, y)


@prop(
    "shoulder_angel",
    wants={
        **SMALL,
        "at_y": (-1.0, -0.8),
        "tilt_l": (-0.6, 0.0),
        "tilt_r": (-0.6, 0.0),
        "curve": (0.0, 1.0),
    },
)
def _angel(cv, f, r):
    s = r.side()
    art = r.pick("design", (ANGEL, ANGEL, ANGEL_SOLID))
    x, y = _companion(cv, f, r, s, art, round(r.wave(0.8)))
    if r.chance("glint", 0.6) and r.beat < 0.5:
        _put(cv, x - s * 7, y - 2, SPARK_SMALL)
    elif r.chance("whisper", 0.5):
        _whisper(cv, f, r, s, x, y)


@prop(
    "angel_and_devil",
    wants={
        **SMALL,
        "at_y": (-1.0, -0.8),
        "curve": (-0.6, 0.0),
        "raise_l": (0.2, 1.0),
        "raise_r": (0.2, 1.0),
    },
)
def _both(cv, f, r):
    s = r.side()
    step = int(r.beat * 2) % 2
    _companion(cv, f, r, s, r.pick("devil", (DEVIL, DEVIL_FORK)), step)
    _companion(cv, f, r, -s, r.pick("angel", (ANGEL, ANGEL_SOLID)), 1 - step)
