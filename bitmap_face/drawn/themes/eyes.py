"""
Eyes and brows, and the feeling in them.

Every drawing here takes over the face's eyes (and mostly its brows) and draws
its own, one eye at a time, so that each lid follows `f.open_l` / `f.open_r`,
the pupils follow the gaze and the brows follow the face's own raise and tilt.

Eye art is written for the picture's left eye, outer corner on the left, and is
mirrored for the right one. Most designs come in two sizes: a small head has
room for eyes about five pixels wide, a big one for eight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bitmap_face.drawn.kit import prop
from bitmap_face.wide.space import _boundary

SIZE = 32
BOTH = ("eyes", "brows")
#: Openness at and above which an eye is drawn whole.
WIDE = 0.6


@dataclass(frozen=True)
class Eye:
    s: int  # -1 the picture's left, 1 its right
    x: float  # the middle, on a half pixel so that the two mirror exactly
    y: int
    open: float
    lift: float  # the brow's raise
    slant: float  # the brow's tilt: positive drops the inner end


def _a(text: str) -> np.ndarray:
    rows = text.strip("\n").split("\n")
    w = max(map(len, rows))
    lut = {"#": 1, ".": 0, " ": -1}
    return np.array([[lut[c] for c in row.ljust(w)] for row in rows], np.int8)


def _pair(f) -> tuple[list[Eye], bool]:
    """The two eyes, and whether there is room for the big designs."""
    big = f.sx * (1 - 0.12 * abs(f.turn_x)) >= 0.86
    eyes = []
    for s, o, lift, slant in (
        (-1, f.open_l, f.raise_l, f.tilt_l),
        (1, f.open_r, f.raise_r, f.tilt_r),
    ):
        x, y = f.at(15.5 + 5 * s, 13)
        eyes.append(Eye(s, x - 0.5, y, o, lift, slant))
    return eyes, big


def _layer(e: Eye, a: np.ndarray, dx: int = 0, dy: int = 0, out: int = 0) -> np.ndarray:
    """The art as a whole-canvas layer round the eye; `out` shifts it away from the nose."""
    a = a[:, ::-1] if e.s > 0 else a
    h, w = a.shape
    left = e.x - (w - 1) / 2
    x = (math.floor(left) if e.s < 0 else math.ceil(left)) + dx + e.s * out
    y = e.y - h // 2 + dy
    full = np.full((SIZE, SIZE), -1, np.int8)
    y0, y1, x0, x1 = max(y, 0), min(y + h, SIZE), max(x, 0), min(x + w, SIZE)
    if y0 < y1 and x0 < x1:
        full[y0:y1, x0:x1] = a[y0 - y : y1 - y, x0 - x : x1 - x]
    return full


def _put(cv, e: Eye, a: np.ndarray, dx=0, dy=0, out=0, within: np.ndarray | None = None):
    """Stamp the art; returns where it left paper (the white of an eye)."""
    layer = _layer(e, a, dx, dy, out)
    if within is not None:
        layer[~within] = -1
    cv.px[layer >= 0] = layer[layer >= 0]
    return layer == 0


def _lidded(a: np.ndarray, o: float, both: bool = False, floor: int = 2) -> np.ndarray | None:
    """The art with its lid as far down as `o` says; None when the eye is shut."""
    h = a.shape[0]
    if o >= WIDE:
        return a
    show = round(h * o / WIDE)
    if show < floor or o < 0.15:
        return None
    cut = h - show
    low = cut // 2 if both else 0
    top = cut - low
    b = a.copy()
    b[:top] = -1
    b[top] = np.where(a[top:].max(axis=0) >= 0, 1, -1)
    if low:
        b[h - low :] = -1
        b[h - low - 1] = np.where(a[: h - low].max(axis=0) >= 0, 1, -1)
    return b


SHUT = {
    "flat": ("#####", "#######"),
    "up": (" ### \n#   #", "  ###  \n #   # \n#     #"),
    "down": ("#   #\n ### ", "#     #\n ##### "),
    "deep": ("#   #\n#   #\n ### ", "#     #\n #   # \n  ###  "),
}


def _shut(cv, e: Eye, big: bool, bend: str = "flat", dy: int = 1) -> None:
    _put(cv, e, _a(SHUT[bend][big]), dy=dy)


def _eye(cv, e: Eye, big: bool, art, pupil, dx=0, dy=0, bend="flat", both=False) -> bool:
    """A white eye with a pupil in it, lidded by its own openness. False when it is shut."""
    a = _lidded(art[big], e.open, both)
    if a is None:
        _shut(cv, e, big, bend)
        return False
    white = _put(cv, e, a)
    need = min(2, int((pupil == 1).sum()))
    for drop in range(4):  # under a low lid the pupil sits lower, never out of sight
        if ((_layer(e, pupil, dx, dy + drop) == 1) & white).sum() >= need:
            break
    _put(cv, e, pupil, dx=dx, dy=dy + drop, within=white)
    return True


def _dot(cv, x: float, y: float, ink: int = 1) -> None:
    cv.set(math.floor(x + 0.5), math.floor(y + 0.5), ink)


def _gaze(f, reach_x: float = 1.0, reach_y: float = 1.0) -> tuple[int, int]:
    return round(f.gaze_x * reach_x), round(f.gaze_y * reach_y)


def _brow(cv, f, e: Eye, top: int, half: float = 3.0, thick: int = 2, peak: float = 0.0,
          slant: float | None = None, lift: float | None = None) -> None:  # fmt: skip
    """A brow `top` pixels above the eye's middle, from the face's raise and tilt.

    `peak` lifts the middle (an arch) or, negative, drops it.
    """
    lift = e.lift if lift is None else lift
    slant = e.slant if slant is None else slant
    y = e.y - top - (2 if lift > 0 else 1) * lift
    pts = []
    for i in range(9):
        t = i / 4 - 1  # -1 at the outer end, 1 at the inner
        dx = -e.s * t * half
        pts.append((e.x + dx, y + slant * 1.5 * t - peak * (1 - t * t) + dx * f._layout.slope))
    cv.line(pts)
    if thick > 1:
        cv.line([(px, py + 1) for px, py in pts])


def _brows(cv, f, eyes, top: int, **kw) -> None:
    for e in eyes:
        _brow(cv, f, e, top, **kw)


# -- almond eyes with an iris ----------------------------------------------------------

_LENS_LOW = "#......#\n #....# \n  ####  "
ALMOND = {
    "lens": (_a(" ### \n#...#\n#...#\n ### "), _a("  ####  \n #....# \n" + _LENS_LOW)),
    "liner": (_a(" ####\n##..#\n#...#\n ### "), _a("  ##### \n ##....#\n" + _LENS_LOW)),
    "open": (
        _a(" ### \n#...#\n.....\n ... "),
        _a("  ####  \n #....# \n#......#\n ...... \n  ....  "),
    ),
}
IRIS = (_a("#\n#"), _a("##\n##\n##"))


@prop("almond_iris_eyes", replaces=("eyes",))
def _almond(cv, f, r):
    eyes, big = _pair(f)
    style = r.pick("style", list(ALMOND))
    flick = r.chance("flick", 0.4)
    gx, gy = _gaze(f, 1.6 if big else 1, 0.8)
    for e in eyes:
        a = _lidded(ALMOND[style][big], e.open)
        if a is None:
            _shut(cv, e, big, "down", dy=1)
            continue
        white = _put(cv, e, a)
        _put(cv, e, IRIS[big], dx=gx, dy=gy, within=white)
        if flick and e.open >= WIDE:
            _put(cv, e, _a("#\n #"), out=3 + big, dy=-2)


# -- big wet pleading eyes -------------------------------------------------------------

PLEAD = {
    "two": (
        _a(" #### \n##..##\n#.####\n######\n####.#\n ####"),
        _a("  ####  \n ##..## \n##..####\n########\n########\n#####.##\n ###### \n  ####  "),
    ),
    "moon": (
        _a(" #### \n#..###\n#.####\n######\n###..#\n ####"),
        _a("  ####  \n #...## \n#...####\n#..#####\n########\n####..##\n #####. \n  ####  "),
    ),
    "tall": (
        _a(" ### \n#.###\n#.###\n#####\n###.#\n ### "),
        _a(" ##### \n##..###\n#...###\n##.####\n#######\n####.##\n###..##\n ##### "),
    ),
}


@prop("pleading_wet_eyes", replaces=BOTH)
def _plead(cv, f, r):
    eyes, big = _pair(f)
    gx, gy = _gaze(f, 1, 1)
    art = PLEAD[r.pick("style", list(PLEAD))][big]
    wet, thick = r.chance("wet", 0.6), r.whole("brow", 1, 2)
    for e in eyes:
        a = _lidded(art, e.open)
        if a is None:
            _shut(cv, e, big, "down", dy=2)
        else:
            _put(cv, e, a, dx=gx, dy=gy)
            if wet and e.open >= WIDE:  # the lower lid brims, and the brim trembles
                y = e.y + (5 if big else 4) + gy
                cv.line([(e.x - 2 + gx, y), (e.x + 2 + gx, y)])
                _dot(cv, round(e.x + gx + e.s * (0.5 if r.beat < 0.5 else -0.5)), y, 0)
        _brow(cv, f, e, 7 if big else 5, half=2.5, thick=thick, slant=min(e.slant, 0) - 1.2)


# -- heavy tired lids, with bags -------------------------------------------------------


TIRED = (
    _a("#####\n#####\n#...#\n ### "),
    _a("########\n########\n#......#\n #....# \n  ####  "),
)
HOODED = (
    _a(" ### \n#####\n#...#\n ### "),
    _a("  ####  \n ###### \n########\n#......#\n ###### "),
)


@prop("tired_baggy_eyes", replaces=BOTH)
def _tired(cv, f, r):
    eyes, big = _pair(f)
    gx, _ = _gaze(f, 1.5 if big else 1, 0)
    bags = r.pick("bags", ("line", "double", "tone"))
    art = r.pick("lid", (TIRED, HOODED))
    for e in eyes:
        if not _eye(cv, e, big, art, BLOCK, gx, 1):
            _put(cv, e, _a(SHUT["flat"][big]), dy=0)
        _bag(cv, e, big, bags, e.y + (5 if big else 4))
        _brow(cv, f, e, 5, thick=1, slant=min(e.slant, 0.0) - 0.5, lift=min(e.lift, 0.0))


def _bag(cv, e: Eye, big: bool, kind: str, y: int) -> None:
    w = 3 if big else 2
    if kind == "tone":
        cv.shade(cv.ellipse_mask(e.x, y, w + 0.5, 1.4) & (cv.px == 0), 0.5)
        return
    cv.line([(e.x - w, y - 1), (e.x - w + 1, y), (e.x + w - 1, y), (e.x + w, y - 1)])
    if kind == "double":
        cv.line([(e.x - 1 + e.s, y + 2), (e.x + 1 + e.s, y + 2)])


# -- round white eyes, and what the pupils do in them ----------------------------------

ROUND = (
    _a(" ### \n#...#\n#...#\n#...#\n ### "),
    _a("  ###  \n #...# \n#.....#\n#.....#\n#.....#\n #...# \n  ###  "),
)
OVAL = (
    _a(" ## \n#..#\n#..#\n#..#\n#..#\n ## "),
    _a(" #### \n#....#\n#....#\n#....#\n#....#\n#....#\n#....#\n #### "),
)
WIDE_ROUND = (
    _a(" #### \n#....#\n#....#\n#....#\n #### "),
    _a("  ####  \n #....# \n#......#\n#......#\n#......#\n #....# \n  ####  "),
)
DOT, BLOCK, BEAD = _a("#"), _a("##\n##"), _a(" # \n###\n###\n # ")


def _pupil(big: bool, size: int = 1) -> np.ndarray:
    return (DOT, BLOCK, _a("###\n###\n###") if big else BLOCK)[min(size, 2)]


@prop("one_wide_one_narrow", replaces=BOTH)
def _wide_narrow(cv, f, r):
    eyes, big = _pair(f)
    side = r.side()
    gx, gy = _gaze(f, 1.5 if big else 1, 1)
    slit = (_a("#####\n#...#\n ### "), _a("########\n#......#\n ###### "))
    pinch = r.chance("pinch", 0.5)
    for e in eyes:
        if e.s == side:
            _eye(cv, e, big, r.pick("shape", (ROUND, WIDE_ROUND)), _pupil(big, 1), gx, gy)
            _brow(cv, f, e, (6 if big else 5), thick=1, peak=1, lift=max(e.lift, 0.5), slant=0)
        else:
            _eye(cv, e, big, slit, _a("##"), gx, 0, both=True)
            _brow(cv, f, e, 4, peak=0, lift=0, slant=0.6 if pinch else 0.0, thick=1)


@prop("pinprick_shock_eyes", replaces=BOTH)
def _pinprick(cv, f, r):
    eyes, big = _pair(f)
    shape = r.pick("shape", (ROUND, OVAL, WIDE_ROUND))
    gx, gy = _gaze(f, 1.5 if big else 1, 1)
    jit = round(r.wave(0.6)) if r.chance("tremble", 0.5) else 0
    for e in eyes:
        _eye(cv, e, big, shape, DOT, gx + jit, gy)
        top = shape[big].shape[0] // 2
        _brow(cv, f, e, top + 3, half=2.5, thick=1, peak=1, lift=max(e.lift, 0.4))


@prop("crossed_eyes", replaces=("eyes",))
def _crossed(cv, f, r):
    eyes, big = _pair(f)
    shape = r.pick("shape", (ROUND, WIDE_ROUND))
    gx, gy = _gaze(f, 0.6, 1)
    reach = 1
    skew = r.pick("skew", (-1, 0, 0, 1))
    size = 2
    for e in eyes:
        _eye(cv, e, big, shape, _pupil(big, size), -e.s * reach + gx, gy + (skew if e.s > 0 else 0))


@prop("rolling_eyes", replaces=BOTH)
def _rolling(cv, f, r):
    eyes, big = _pair(f)
    shape = r.pick("shape", (ROUND, WIDE_ROUND))
    lean = r.side()
    a = math.radians(-90 + lean * (25 + 55 * math.sin(2 * math.pi * r.beat)) + 30 * f.gaze_x)
    reach = 2.4 if big else 1.6
    dx, dy = round(reach * math.cos(a)), round(reach * math.sin(a))
    lid = r.chance("lid", 0.5)
    for e in eyes:
        opened = _eye(cv, e, big, shape, _pupil(big, 2), dx, dy)
        if lid and opened and e.open >= WIDE:  # a bored lower lid
            cv.line([(e.x - 2, e.y + (2 if big else 1)), (e.x + 2, e.y + (2 if big else 1))])
        _brow(
            cv,
            f,
            e,
            (6 if big else 5),
            thick=1,
            peak=1,
            lift=max(e.lift, 0.2) if e.s == lean else e.lift,
        )


@prop("side_eye_glance", replaces=BOTH)
def _side_eye(cv, f, r):
    eyes, big = _pair(f)
    way = r.side()
    kind = r.pick("kind", ("slab", "half", "half"))
    art = {
        "slab": (_a("#####\n#...#\n ### "), _a("########\n#......#\n ###### ")),
        "half": (_a("#####\n#...#\n#...#\n ### "), _a("########\n#......#\n#......#\n ###### ")),
    }[kind]
    reach = (3 if big else 2) * way + round(f.gaze_x)
    pupil = _a("###\n###" if big else "##\n##") if kind == "half" else _a("###" if big else "##")
    for e in eyes:
        _eye(cv, e, big, art, pupil, reach, 0)
        near = e.s == way
        _brow(
            cv,
            f,
            e,
            4,
            thick=1,
            lift=e.lift if near else max(e.lift, 0.6),
            slant=0.4 if near else 0,
        )


# -- shut eyes: a real smile, peace, pain, a wince -------------------------------------

FEET = _a("#  \n # \n   \n## \n   \n # \n#  ")


@prop("crows_feet_smile", replaces=("eyes",))
def _crows_feet(cv, f, r):
    eyes, big = _pair(f)
    feet = FEET if r.chance("three", 0.6) else np.delete(FEET, 3, axis=0)
    cheek = r.chance("cheek", 0.5)
    for e in eyes:
        _shut(cv, e, big, "up", dy=0)
        if e.open > 0.85:
            _dot(cv, e.x - e.s * 0.5, e.y + 1 + big)
        if e.open > 0.3:
            _put(cv, e, feet[1:-1] if not big else feet, out=5 if big else 4, dy=1)
        if cheek:
            w = 2.5 if big else 1.5
            cv.line([(e.x - w, e.y + 4 + big), (e.x, e.y + 3 + big), (e.x + w, e.y + 4 + big)])


@prop("peaceful_shut_eyes", replaces=BOTH)
def _peaceful(cv, f, r):
    eyes, big = _pair(f)
    bend = r.pick("bend", ("down", "deep"))
    lashes = r.whole("lashes", 0, 3)
    for e in eyes:
        if e.open > 0.85:  # just waking: a sliver of eye under the lid
            _put(cv, e, _a(SHUT["flat"][big]), dy=0)
            cv.box(
                e.x - 0.5 + round(f.gaze_x), e.y + 1, e.x + 0.5 + round(f.gaze_x), e.y + 1, fill=1
            )
        else:
            _shut(cv, e, big, bend, dy=1)
            y = e.y + (3 if bend == "deep" else 2)
            for k in range(lashes if big else min(lashes, 2)):
                x = e.x + e.s * (k * 2 - (1.5 if big else 0.5))
                _dot(cv, x, y + 1 + (k == 2 or (k == 0 and bend == "down")) * -1)
        _brow(cv, f, e, 5 if big else 4, thick=1, peak=1.2, slant=-0.3, lift=max(e.lift, 0.0))


@prop("pained_shut_eyes", replaces=BOTH)
def _pained(cv, f, r):
    eyes, big = _pair(f)
    tear = r.pick("tear", (0, 0, -1, 1))
    crease, thick = r.chance("crease", 0.6), r.chance("thick", 0.5)
    grip = (_a("  ## \n##  #\n    #"), _a("   ###  \n ##   # \n#      #\n       #"))
    for e in eyes:
        if e.open > 0.85:
            _eye(
                cv,
                e,
                big,
                (_a("#####\n#...#\n ### "), _a(" ###### \n#......#\n ###### ")),
                _a("##"),
            )
        else:
            _put(cv, e, grip[big], dy=1)
        _brow(
            cv, f, e, 5 + thick, slant=min(e.slant, 0) - 0.8, lift=min(e.lift, 0), thick=1 + thick
        )
        if tear == e.s:
            _put(cv, e, _a(" # \n#.#\n # "), out=3 + big, dy=4)
    if crease and not thick:
        x, y = f.at(15.5, 9)
        cv.line([(x, y - 1), (x, y + 1)])
        cv.line([(x + 1, y - 1), (x + 1, y + 1)]) if not big else cv.line(
            [(x + 2, y), (x + 2, y + 1)]
        )


VEES = (
    (_a("#   \n ## \n   #\n ## \n#   "), _a("##    \n  ##  \n    ##\n  ##  \n##    ")),
    (_a("##  \n  ##\n####\n  ##\n##  "), _a("##     \n  ##   \n#######\n  ##   \n##     ")),
    (_a("##  \n  ##\n##  "), _a("###   \n  ####\n  ####\n###   ")),
)


@prop("wince_tight_lines", replaces=BOTH)
def _wince(cv, f, r):
    eyes, big = _pair(f)
    one = r.side() if r.chance("one", 0.35) else 0
    vee = r.pick("squeeze", VEES)
    for e in eyes:
        peek = e.open > 0.85 or (e.s == one and e.open > 0.3)
        if peek:
            _eye(
                cv,
                e,
                big,
                (_a("####\n#..#\n ## "), _a("######\n#....#\n #### ")),
                _a("##"),
                round(f.gaze_x),
            )
        else:
            _put(cv, e, vee[big])
        _brow(cv, f, e, 5, slant=max(e.slant, 0) + 0.7, lift=min(e.lift, 0.0), thick=1 + big)


# -- dark eyes: a lash, half moons, sparkle --------------------------------------------

DARK = {
    "dot": (_a("##\n##"), _a(" ## \n####\n####\n ## ")),
    "oval": (_a(" ## \n####\n####\n####\n ## "), _a(" ### \n#####\n#####\n#####\n#####\n ### ")),
    "shine": (_a(" ## \n#.##\n####\n ## "), _a(" ### \n#..##\n#.###\n#####\n#####\n ### ")),
}
LASH = (_a("#  \n ##"), _a("#   \n#   \n ###"))


@prop("single_lash_curl", replaces=("eyes",))
def _lash(cv, f, r):
    eyes, big = _pair(f)
    art = DARK[r.pick("eye", list(DARK))][big]
    only = r.side() if r.chance("one", 0.3) else 0
    gx, gy = _gaze(f, 1, 1)
    for e in eyes:
        a = _lidded(art, e.open)
        w = art.shape[1]
        if a is None:
            _shut(cv, e, big, "down", dy=1)
        else:
            _put(cv, e, a, dx=gx, dy=gy)
        if only in (0, e.s):
            lift = -1 if a is not None and e.open >= WIDE else 0
            _put(
                cv,
                e,
                LASH[big],
                out=w // 2 + 2 + (a is None) + abs(gx),
                dy=lift - big + gy * (a is not None),
            )


MOON = (_a("#####\n#####\n ### "), _a("########\n########\n ###### \n  ####  "))
MOON_PALE = (_a("#####\n#...#\n ### "), _a("########\n#......#\n #....# \n  ####  "))


@prop("sleepy_half_moons", replaces=BOTH)
def _half_moons(cv, f, r):
    eyes, big = _pair(f)
    pale, crease, lash = r.chance("pale", 0.4), r.chance("crease", 0.5), r.chance("lash", 0.3)
    nod = r.side() if r.chance("nod", 0.6) else 0
    gx, _ = _gaze(f, 1, 0)
    for e in eyes:
        o = e.open - (0.35 * max(0.0, r.wave()) if e.s == nod else 0.0)
        art = (MOON_PALE if pale else MOON)[big]
        rows = art.shape[0] if o >= WIDE else 2 if o >= 0.3 else 1
        cut = np.vstack([art[:1], art[art.shape[0] - rows + 1 :]]) if rows > 1 else art[:1]
        white = _put(cv, e, cut, dy=1)
        if pale and rows > 1:
            _put(cv, e, BLOCK, dx=gx, dy=1, within=white)
        if crease:  # the fold of a lid that has come a long way down
            cv.line([(e.x - 2 - big, e.y - 2), (e.x + 2 + big, e.y - 2)])
        if lash:
            _dot(cv, e.x + e.s * (3.5 + big), e.y - 1)
        _brow(cv, f, e, 5, thick=1, peak=0.8, slant=min(e.slant, 0) - 0.4, lift=min(e.lift, 0.2))


STAR = (
    _a(" #### \n##.###\n#...##\n##.###\n####.#\n #### "),
    _a("  ####  \n ##.### \n##...###\n###.####\n########\n#####.##\n ###### \n  ####  "),
)
STAR_DIM = (
    _a(" #### \n######\n##.###\n######\n####.#\n #### "),
    _a("  ####  \n ###### \n###.####\n########\n########\n#####.##\n ###### \n  ####  "),
)


@prop("sparkling_wonder_eyes", replaces=BOTH)
def _sparkle(cv, f, r):
    eyes, big = _pair(f)
    gx, gy = _gaze(f, 1, 1)
    side = r.side()
    lit = r.beat < 0.5
    for e in eyes:
        a = _lidded((STAR if lit or e.s != side else STAR_DIM)[big], e.open)
        if a is None:
            _shut(cv, e, big, "up", dy=0)
        else:
            _put(cv, e, a, dx=gx, dy=gy)
        _brow(cv, f, e, 7 if big else 5, thick=1, half=2.5, peak=1.2, lift=max(e.lift, 0.3))
    x, y = f.at(15.5 + side * r.whole("far", 9, 10), r.whole("low", 21, 22))
    cv.art(
        x,
        y,
        "  #  \n  #  \n## ##\n  #  \n  #  " if lit == big else " # \n# #\n # ",
        clear=1,
        anchor="centre",
    )


# -- tears welling at the lower lid ----------------------------------------------------

DROP = (_a(" # \n#.#\n # "), _a(" # \n#.#\n#.#\n # "))


def _tear(cv, e: Eye, low: int, t: float, big: bool) -> None:
    """One tear's life in a beat: it gathers on the lid, swells, lets go and falls."""
    stage = int(t * 4)
    fall = (0, 0, 1, 3)[stage]
    drop = DROP[min(stage, 1)]
    _put(cv, e, drop, out=1 + big, dy=low - e.y + drop.shape[0] // 2 + fall)


@prop("welling_tears", replaces=BOTH)
def _welling(cv, f, r):
    eyes, big = _pair(f)
    gx, gy = _gaze(f, 1, 1)
    both, side, ring = r.chance("both", 0.4), r.side(), r.chance("ring", 0.5)
    thick = 2 if r.chance("brow", 0.3) else 1
    for e in eyes:
        if ring:
            _eye(cv, e, big, ROUND, _pupil(big, 2), gx, gy, bend="down")
        else:
            a = _lidded(DARK["shine"][big], e.open)
            _shut(cv, e, big, "down") if a is None else _put(cv, e, a, dx=gx, dy=gy)
        if both or e.s == side:
            _tear(cv, e, e.y + (4 if big else 3), (r.beat + 0.5 * (e.s != side)) % 1, big)
        _brow(cv, f, e, 7 if big else 6, thick=thick, slant=min(e.slant, 0) - 1.0, half=2.5)


# -- lids and brows that do the talking ------------------------------------------------


@prop("deadpan_flat_lids", replaces=BOTH)
def _deadpan(cv, f, r):
    eyes, big = _pair(f)
    gx, _ = _gaze(f, 1.5 if big else 1, 0)
    heavy, under, soft = r.chance("heavy", 0.4), r.chance("under", 0.4), r.chance("soft", 0.5)
    hw, pw = (3.5, 1.5) if big else (2.0, 0.5)
    for e in eyes:
        top = e.y - 1
        cv.box(e.x - hw, top - heavy, e.x + hw, top, fill=1)
        rows = 0 if e.open < 0.15 else 1 if e.open < WIDE else 2 + big
        for k in range(rows):
            trim = 1 if soft and big and k == rows - 1 and rows > 1 else 0
            cv.line([(e.x - pw + trim + gx, top + 1 + k), (e.x + pw - trim + gx, top + 1 + k)])
        if under and rows:
            cv.line([(e.x - hw + 1, top + rows + 2), (e.x + hw - 1, top + rows + 2)])
        _brow(cv, f, e, 5 + heavy, thick=1, slant=0, lift=min(max(e.lift, -0.5), 0.5))


FURY = (
    (_a("##   \n ### \n   ###"), _a("###     \n ####   \n   #### \n     ###")),
    (
        _a("##    \n ###  \n  ####\n  #..#\n   ## "),
        _a("###     \n ####   \n  ##### \n  #..###\n   #####"),
    ),
    (
        _a("##    \n ###  \n #.###\n #...#\n  ### "),
        _a("###     \n ####   \n #.#### \n #...###\n  #....#\n   #### "),
    ),
)


@prop("furious_merged_brows", replaces=BOTH)
def _furious(cv, f, r):
    eyes, big = _pair(f)
    gx, _ = _gaze(f, 1, 0)
    thick = r.chance("thick", 0.5)
    bead = r.pick("bead", (DOT, BLOCK))
    for e in eyes:
        a = FURY[0 if e.open < 0.15 else 1 if e.open < WIDE else 2][big]
        if thick:  # a heavier brow: the same slab again, one row higher
            a = np.vstack([a[:1], np.maximum(a[1:], np.where(a[:-1] == 1, 1, -1))])
        white = _put(cv, e, a, dy=-round(max(e.lift, 0)))
        _put(
            cv,
            e,
            bead,
            dx=gx - e.s * (1 if big else 0),
            dy=1 - round(max(e.lift, 0)),
            within=white,
        )
    if r.chance("furrow", 0.4):  # the skin bunched up over the nose
        x, y = f.at(15.5, 9)
        cv.art(x, y, "#.#\n#.#", anchor="centre")


@prop("worried_peaked_brows", replaces=BOTH)
def _worried(cv, f, r):
    eyes, big = _pair(f)
    gx, gy = _gaze(f, 1, 1)
    kind = r.pick("eye", ("dot", "oval", "ring"))
    thick = r.whole("brow", 1, 2) if kind == "dot" else 1
    steep = r.real("steep", 0.8, 1.4)
    for e in eyes:
        if kind == "ring":
            _eye(cv, e, big, ROUND, _pupil(big, 1), gx, gy)
        else:
            a = _lidded(DARK[kind][big], e.open)
            _shut(cv, e, big, "flat") if a is None else _put(cv, e, a, dx=gx, dy=gy)
        top = (6 if big else 5) + (kind != "dot")
        _brow(cv, f, e, top, thick=thick, slant=min(e.slant, 0) - steep, peak=-0.6)


@prop("up_under_brows", replaces=BOTH)
def _under_brows(cv, f, r):
    eyes, big = _pair(f)
    gx, _ = _gaze(f, 1, 0)
    bowl = (_a("#...#\n#...#\n ### "), _a("#.....#\n#.....#\n #...# \n  ###  "))[big]
    glower = r.real("glower", 0.0, 0.7)
    for e in eyes:
        rows = bowl.shape[0] if e.open >= WIDE else 2 if e.open >= 0.15 else 0
        if rows:
            white = _put(cv, e, np.vstack([bowl[:1], bowl[-(rows - 1) :]]), dy=1)
            top = e.y + 1 - rows // 2
            pw = 1 if big else 0.5
            cv.box(e.x - pw + gx, top, e.x + pw + gx, top + (1 if rows > 2 else 0), fill=1)
            del white
        _brow(cv, f, e, 2 + (rows > 2), half=4 if big else 3, thick=2 + big,
              slant=max(e.slant, 0) * 0.6 + glower, lift=min(e.lift, 0.0))  # fmt: skip


# -- one eye does one thing, the other another -----------------------------------------


@prop("wink_cheek_lift", replaces=BOTH)
def _wink(cv, f, r):
    eyes, big = _pair(f)
    side = r.side()
    kind = r.pick("other", ("ring", "oval", "shine"))
    gx, gy = _gaze(f, 1, 1)
    cheek = r.chance("cheek", 0.7)
    for e in eyes:
        if e.s != side:
            if kind == "ring":
                _eye(cv, e, big, ROUND, _pupil(big, 2), gx, gy)
            else:
                a = _lidded(DARK[kind][big], e.open)
                _shut(cv, e, big, "up") if a is None else _put(cv, e, a, dx=gx, dy=gy)
            _brow(cv, f, e, 6 if big else 5, thick=1, peak=1.2, lift=max(e.lift, 0.3))
            continue
        tight = e.open < 0.3
        _put(
            cv,
            e,
            _a(("#  \n ##\n#  ", "##   \n  ###\n##   ")[big]) if tight else _a(SHUT["up"][big]),
        )
        if cheek:  # it comes up under a real wink
            _put(cv, e, _a((" ### \n#   #", "  ###  \n##   ##")[big]), dy=5 if big else 4)
        _brow(cv, f, e, 5 if big else 4, thick=1, slant=0.3, lift=min(e.lift, 0.0))


QUIVER = (_a("##  #\n  ## "), _a("##  ## \n  ##  #"))


@prop("twitching_eye", replaces=BOTH)
def _twitch(cv, f, r):
    eyes, big = _pair(f)
    side = r.side()
    gx, gy = _gaze(f, 1, 1)
    hop = r.beat % 0.5 < 0.25
    calm = r.pick("calm", (ROUND, WIDE_ROUND))
    slab = (_a("#####\n#...#\n ### "), _a("########\n#......#\n #....# \n  ####  "))
    for e in eyes:
        if e.s != side:
            _eye(cv, e, big, calm, _pupil(big, 1), gx, gy)
            _brow(cv, f, e, 6 if big else 5, thick=1, peak=1, lift=max(e.lift, 0.3))
            continue
        low = Eye(e.s, e.x, e.y - hop, min(e.open, 0.45 if hop else 0.7), e.lift, e.slant)
        _eye(cv, low, big, slab, BLOCK, gx, 0)
        if e.open >= 0.15:  # the skin under it jumps along
            _put(cv, e, QUIVER[big][:, :: -1 if hop else 1], dy=5 if big else 4)
        _brow(cv, f, e, 5 if big else 4, slant=0.6, lift=0, peak=0, thick=1)


@prop("mismatched_dazed_eyes", replaces=BOTH)
def _dazed(cv, f, r):
    eyes, big = _pair(f)
    side = r.side()
    spin = r.real("phase", 0, 1) + r.beat
    large = (ROUND[1], _a(" ##### \n#.....#\n#.....#\n#.....#\n#.....#\n#.....#\n ##### "))[big]
    large = (
        _a("  ####  \n #....# \n#......#\n#......#\n#......#\n#......#\n #....# \n  ####  ")
        if big
        else large
    )
    for e in eyes:
        a = 2 * math.pi * spin * e.s + (0 if e.s == side else 2.0)
        dx, dy = round(1.4 * math.cos(a) + f.gaze_x), round(1.4 * math.sin(a))
        if e.s == side:
            _eye(cv, e, big, (large, large), _pupil(big, 2), dx, dy)
        else:
            _eye(
                cv,
                e,
                big,
                (ROUND[0], ROUND[0]),
                DOT if not big else BLOCK,
                min(dx, 0) if e.s > 0 else max(dx, 0),
                dy,
            )
        _brow(cv, f, e, 6 if e.s == side else 4, thick=1, slant=-0.6 * e.s * side, peak=0.8)


# -- tone, glass, toys and slits -------------------------------------------------------


def _shade_of(cv, f, eyes, kind: str, side: int, big: bool) -> np.ndarray:
    """The part of the head that lies in shadow."""
    xs, ys = cv._xs, cv._ys
    low = max(e.y for e in eyes) + (5 if big else 4)
    if kind == "hood":  # light from below: a shadow from the crown down, rounded on the cheeks
        return f.head & (ys < low - 3 * ((xs - f.cx) / f.rx) ** 2)
    if kind == "slant":
        return f.head & (ys < low + side * (xs - f.cx) * 0.5)
    return f.head & ((xs - f.cx) * side > 0)


@prop("shadowed_dither_eyes", replaces=BOTH)
def _shadowed(cv, f, r):
    eyes, big = _pair(f)
    gx, gy = _gaze(f, 2 if big else 1, 1)
    kind, tone = r.pick("kind", ("hood", "slant", "half")), r.pick("tone", (0.25, 0.5, 0.5))
    dark = _shade_of(cv, f, eyes, kind, r.side(), big)
    rim = _boundary(f.head)
    ink = np.pad((cv.px == 1) & ~rim, 1)
    near = ink[1:-1, 1:-1] | ink[:-2, 1:-1] | ink[2:, 1:-1] | ink[1:-1, :-2] | ink[1:-1, 2:]
    cv.shade(dark & ~near & ~rim, tone)
    shape = r.pick("shape", (ROUND, WIDE_ROUND))
    for e in eyes:
        a = _lidded(shape[big], e.open)
        seen = _a(SHUT["flat"][big]) if a is None else a
        solid = np.pad(np.where(seen >= 0, 0, -1).astype(np.int8), 1, constant_values=-1)
        grown = solid.copy()
        for axis in (0, 1):
            for d in (-1, 1):
                grown = np.maximum(grown, np.roll(solid, d, axis))
        _put(cv, e, grown, dy=1 if a is None else 0)  # a rim of light, so the tone never touches
        _eye(cv, e, big, shape, _pupil(big, 1), gx, gy)


@prop("glassy_stare", replaces=BOTH)
def _glassy(cv, f, r):
    eyes, big = _pair(f)
    shape = r.pick("shape", (ROUND, WIDE_ROUND))
    gx, gy = _gaze(f, 1, 1)
    tone, glint = r.pick("tone", (0.25, 0.5)), r.chance("glint", 0.6)
    for e in eyes:
        a = _lidded(shape[big], e.open)
        if a is None:
            _shut(cv, e, big, "flat")
        else:
            white = _put(cv, e, a)
            rad = 2.3 if big else 1.3
            cv.shade(cv.ellipse_mask(e.x + gx, e.y + gy, rad, rad) & white, tone)
            if glint and big:
                cv.line([(e.x - 1 + gx, e.y + gy), (e.x + gx, e.y - 1 + gy)], ink=0)
        top = shape[big].shape[0] // 2 + 2
        _brow(cv, f, e, top, thick=1, slant=0, peak=0, lift=min(max(e.lift, -0.3), 0.3))


@prop("round_toy_eyes", replaces=("eyes",))
def _toy(cv, f, r):
    eyes, big = _pair(f)
    odd = r.side() if r.chance("odd", 0.6) else 0
    swing = round(f.gaze_x + f.tilt * 1.5 + (r.wave(0.8) if r.chance("loose", 0.7) else 0))
    for e in eyes:
        rad = (3.5 if big else 2.5) + (0.5 if e.s == odd else 0) - (0.5 if e.s == -odd else 0)
        ring = cv.ellipse_mask(e.x, e.y, rad, rad)
        if e.open < 0.15:
            cv.line([(e.x - rad, e.y), (e.x + rad, e.y)])
            continue
        cv.shape(ring)
        inside = ring & (cv.px == 0)
        pr = max(0.8, rad - 2.2)
        drop = rad - pr - 1 + round(f.gaze_y)
        cv.px[
            cv.ellipse_mask(e.x + max(-1, min(1, swing)), e.y + max(drop, 0), pr, pr) & inside
        ] = 1
        if e.open < WIDE:  # the lid is a shutter, like a doll's
            cv.px[ring & (cv._ys < e.y - 0.5)] = 1


SLIT = {
    "cat": (_a("#\n#\n#"), _a("#\n#\n#\n#\n#")),
    "fat": (_a("#\n#\n#"), _a(" # \n###\n###\n###\n # ")),
    "goat": (_a("###"), _a("####\n####")),
}


@prop("slit_pupil_eyes", replaces=("eyes",))
def _slit(cv, f, r):
    eyes, big = _pair(f)
    kind = r.pick("kind", list(SLIT))
    shape = r.pick("shape", (ROUND, WIDE_ROUND, ALMOND["lens"] if kind != "goat" else WIDE_ROUND))
    gx, gy = _gaze(f, 1.5 if big else 1, 0.6)
    for e in eyes:
        _eye(cv, e, big, shape, SLIT[kind][big], gx, gy if kind == "goat" else 0)
