"""
Gestures: hands and arms beside or below the face, never on it.

Hands are drawn as rows of characters: '#' ink, '.' skin, ':' a crease, '_' a
hole, ' ' nothing. An outlined hand shows skin as paper and creases as ink; a
gloved (solid) hand is the other way round, so every hand comes in two styles.
"""

from __future__ import annotations

from bitmap_face.drawn.kit import prop

_OUTLINE = str.maketrans({":": "#", "_": "."})
_SOLID = str.maketrans({".": "#", ":": ".", "_": "."})
SLEEVES = ("bare", "bare", "cuff_dark", "cuff_light", "dark", "stripe", "tone")

ONE = {"head_w": (0.0, 0.4), "head_h": (0.0, 0.35), "at_y": (-1.0, -0.5), "at_x": (-1.0, 1.0)}
TWO = {"head_w": (0.0, 0.2), "head_h": (0.0, 0.3), "at_y": (-1.0, -0.6), "at_x": (-0.2, 0.2)}
MID = {"head_w": (0.0, 0.5), "head_h": (0.0, 0.2), "at_y": (-1.0, -0.7), "at_x": (-0.5, 0.5)}

THUMB = (
    "  ##    ",
    " #..#   ",
    " #..#   ",
    "##..### ",
    "#......#",
    "#..::::#",
    "#......#",
    "#..::::#",
    "#......#",
    " ###### ",
)
FIST = (
    " ####### ",
    "#.:.:.:.#",
    "#.:.:.:.#",
    "##::::..#",
    "#....:..#",
    "#:::::.# ",
    " #....#  ",
    "  ####   ",
)
KNUCKLES = (
    "  # # # #  ",
    " #.#.#.#.# ",
    "##.:.:.:.# ",
    "#.#:::::::#",
    "#.#.......#",
    " ##......# ",
    "  #######  ",
)
POINT = (
    "  ###       ",
    " #...###### ",
    "#..........#",
    "#...:###### ",
    "#...:..#    ",
    "#...:..#    ",
    " ######     ",
)
AT_YOU = (
    "  #####  ",
    " #.....# ",
    "#..###..#",
    "#.#___#.#",
    "#:#___#:#",
    "#.#___#.#",
    "#..###..#",
    " #.:.:.# ",
    "  #####  ",
)
OK_RING = (
    "    # # # ",
    "   #.#.#.#",
    "   #.:.:.#",
    " ###.:.:.#",
    "#___#....#",
    "#___#....#",
    " ###....# ",
    "   #...#  ",
    "   ####   ",
)
CROSSED = (
    "   ##   ",
    "  #..#  ",
    " ##..#  ",
    "#.#:.#  ",
    "#..#.#  ",
    " #.:.#  ",
    " #.:.###",
    "##.:.:.#",
    "#......#",
    " #....# ",
    "  ####  ",
)
PEACE = (
    " #     # ",
    "#.#   #.#",
    "#.#   #.#",
    " #.# #.# ",
    " #.# #.# ",
    "  #.#.###",
    " ##.:.:.#",
    "#.:....:#",
    " #.....# ",
    "  #####  ",
)
MITTEN = (
    "   ## ",
    "  #..#",
    "  #..#",
    " #...#",
    "##...#",
    "#.:..#",
    "#...# ",
    " #..# ",
    " ###  ",
)
PRAY = (
    "   #   ",
    "  #:#  ",
    "  #:#  ",
    " #.:.# ",
    " #.:.# ",
    " #.:.# ",
    "#..:..#",
    "#..:..#",
    " #.:.# ",
)
HEART = (
    "  ###   ###  ",
    " #.:.#:#.:.# ",
    "#..##...##..#",
    "#:#__#.#__#:#",
    "#.#___#___#.#",
    "#..#_____#..#",
    " #..#___#..# ",
    "  #..#_#..#  ",
    "   #..#..#   ",
    "    #.:.#    ",
    "     ###     ",
)
FLEX = (
    "  ###       ",
    " #.:.#      ",
    " #...#      ",
    " #..#  ##   ",
    " #..###..#  ",
    " #........# ",
    " #.........#",
    "  #........#",
    "   #########",
)
GRIP = (
    " # # # ",
    "#.#.#.#",
    "#.#.#.#",
    "#.#.#.#",
    " # # # ",
)
PINCH = (
    "###  ",
    "#..# ",
    "###  ",
    "#..# ",
    "###  ",
    "#..# ",
    "###  ",
)


def _clamp(v, low, high):
    return max(low, min(high, v))


def _rows(text) -> list[str]:
    w = max(map(len, text))
    return [row.ljust(w) for row in text]


def _put(cv, x, y, text, flip=False, solid=False, lean=0, up=False) -> tuple[int, int]:
    """Stamp a hand with its bottom row centred on (x, y). Gives its top-left corner."""
    rows = _rows(text)
    if up:
        rows.reverse()
    if flip:
        rows = [row[::-1] for row in rows]
    n, w, pad = len(rows), len(rows[0]), abs(lean)
    if lean:
        rows = [
            " " * (pad + round(lean * (n - 1 - i) / (n - 1))) + row for i, row in enumerate(rows)
        ]
    x0, y0 = round(x) - w // 2 - pad, round(y) - n + 1
    cv.art(x0, y0, "\n".join(rows).translate(_SOLID if solid else _OUTLINE), clear=1)
    return x0 + pad, y0


def _palm(ups=(1, 1, 1, 1), long=1.0, thumb=True, palm=5) -> list[str]:
    """A hand seen palm-on, thumb on the left; `ups` says which of four fingers stand."""
    lens = [max(2, round(n * long)) if up else 0 for n, up in zip((4, 5, 4, 3), ups)]
    top, ox = max(lens), 3
    h, skin = top + palm, set()
    for i, n in enumerate(lens):
        c = ox + 1 + 2 * i
        cells = {(x, y) for x in (c - 1, c, c + 1) for y in range(top - n, top)}
        skin |= cells - {(c - 1, top - n), (c + 1, top - n)}
    skin |= {(x, y) for x in range(ox, ox + 9) for y in range(top, h)}
    skin -= {(ox, h - 1), (ox + 8, h - 1)}
    if thumb:
        skin |= {(ox - 1 - k, top + 1 - k + j) for k in range(3) for j in range(3)}
    g = [[" "] * 12 for _ in range(h)]
    for x, y in skin:
        inside = {(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)} <= skin
        g[y][x] = "." if inside else "#"
    for i in range(3):
        a, b = lens[i], lens[i + 1]
        for y in range(top - min(a, b) + 1, top + (1 if a and b else 2)):
            g[y][ox + 2 + 2 * i] = ":"
    if not thumb:
        for x in range(ox + 1, ox + 5):
            g[top + 3][x] = ":"
        g[top + 2][ox + 5] = ":"
    return ["".join(row) for row in g]


def _sideways(rows: list[str]) -> list[str]:
    """Turn a hand a quarter: fingers that stood now point right, the thumb is on top."""
    h, w = len(rows), len(rows[0])
    return ["".join(rows[h - 1 - c][r] for c in range(h)) for r in range(w)]


def _sleeve(cv, x, y, r, half=3, lean=0.0, kind=None) -> None:
    """An arm from a wrist at (x, y) down and off the picture."""
    kind = kind or r.pick("sleeve", SLEEVES)
    for row in range(y, 32):
        d = row - y
        mid = x + round(lean * d)
        wide = half + (1 if kind.startswith("cuff") and d < 2 else 0) - (kind == "bare")
        a, b = mid - wide, mid + wide
        for px in range(a - 1, b + 2):
            cv.set(px, row, 0)
        for px in range(a, b + 1):
            fill = {
                "bare": False, "dark": True, "stripe": d % 2 == 1, "tone": (px + row) % 2 == 0,
                "cuff_dark": d >= 2, "cuff_light": d == 2,
            }[kind]  # fmt: skip
            cv.set(px, row, int(fill or px in (a, b)))


def _side(f, r) -> int:
    """The side of the head with more room."""
    return r.side() if abs(f.cx - 15.5) < 1 else (1 if f.cx < 15.5 else -1)


def _spot(f, r, w=9, h=10) -> tuple[int, int, int]:
    """Side, middle x and bottom y for one hand: beside the head if it fits, else low by the chin."""
    s = _side(f, r)
    edge = f.cx + s * f.rx
    room = 31 - edge if s > 0 else edge
    if room >= w:
        x = edge + s * (1 + w // 2 + r.whole("out", 0, int(room - w)))
        y = f.cy + 0.4 * f.ry + r.whole("low", 0, 7)
    else:
        x, y = edge + s * r.whole("out", 0, 2), 29 - r.whole("low", 0, 1)
    return s, _clamp(round(x), w // 2 + 1, 30 - w // 2), _clamp(round(y), h, 29)


def _pair(f) -> tuple[int, int]:
    """Middle x of a hand on either side of a centred head."""
    return max(4, round(f.cx - f.rx - 1)), min(27, round(f.cx + f.rx + 1))


def _dots(cv, f, x, y, points) -> None:
    """Loose marks (motion, shine), left out altogether where they would touch the head."""
    spots = [(x + dx, y + dy) for dx, dy in points]
    near = [f.head[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2].any() for u, v in spots
            if 0 <= u < 32 and 0 <= v < 32]  # fmt: skip
    if len(near) == len(spots) and not any(near):
        for u, v in spots:
            cv.set(u, v, 1)


def _one(cv, f, r, text, w=9, lean=0, up=False, flip=None, half=3) -> tuple[int, int, int]:
    """One hand on its sleeve where there is room. Gives the side and the art's top-left."""
    rows = _rows(text)
    s, x, y = _spot(f, r, max(w, len(rows[0]) - 2), len(rows))
    _sleeve(cv, x, y, r, half)
    flip = s < 0 if flip is None else flip
    x0, y0 = _put(cv, x, y, rows, flip, r.chance("glove", 0.3), lean, up)
    return s, x0, y0


@prop("wave_hello", wants=ONE)
def _wave(cv, f, r):
    lean = round(r.wave(1.4))
    rows = _palm(long=r.pick("long", (0.75, 1.0)), palm=r.whole("palm", 4, 5))
    _, x0, y0 = _one(cv, f, r, rows, lean=lean)
    mid = x0 + 6 + lean
    for k in (-1, 1):
        if lean != k:
            _dots(cv, f, mid + 7 * k, y0 + 1, [(0, 0), (k, 1), (k, 2), (0, 3)])


@prop("stop_palm", wants=ONE)
def _stop(cv, f, r):
    rows = _palm(long=1.25, palm=6)
    _, x0, y0 = _one(cv, f, r, rows, w=11, half=4)
    if r.chance("halt"):
        for k in (-1, 1):
            _dots(cv, f, x0 + 6 + 8 * k, y0 + 4, [(0, 0), (0, 1), (0, 3), (0, 4)])


@prop("point_up", wants=ONE)
def _point_up(cv, f, r):
    rows = _palm((1, 0, 0, 0), long=r.pick("long", (1.0, 1.25, 1.5)), thumb=r.chance("thumb", 0.3))
    s, x0, y0 = _one(cv, f, r, rows, w=8)
    tip = x0 + (7 if s < 0 else 4)
    if r.chance("idea", 0.6) and y0 > 3:
        _dots(cv, f, tip, y0, [(0, -2), (0, -3), (-3, -1), (-4, -2), (3, -1), (4, -2)])


@prop("finger_wag", wants=ONE)
def _wag(cv, f, r):
    lean = round(r.wave(1.4))
    rows = _palm((1, 0, 0, 0), long=1.25, thumb=False)
    s, x0, y0 = _one(cv, f, r, rows, w=8, lean=lean)
    tip = x0 + (7 if s < 0 else 4)
    for k in (-1, 1):
        if lean != k:
            _dots(cv, f, tip + 3 * k, y0, [(0, -1), (k, 0), (k, 1), (0, 2)])


@prop("counting_fingers", wants=ONE)
def _count(cv, f, r):
    n = r.whole("count", 1, 5)
    thumb = n == 5 or (n <= 3 and r.chance("thumb first", 0.35))
    k = n - 1 if thumb else n
    rows = _palm(tuple(i < k for i in range(4)), long=r.pick("long", (0.8, 1.0)), thumb=thumb)
    _one(cv, f, r, rows)


@prop("peace_sign", wants=ONE)
def _peace(cv, f, r):
    _one(cv, f, r, PEACE)


@prop("thumbs_up", wants=ONE)
def _thumbs_up(cv, f, r):
    s, x0, y0 = _one(cv, f, r, THUMB, w=8)
    if r.chance("shine", 0.4) and y0 > 2:
        _dots(cv, f, x0 + (5 if s < 0 else 2), y0, [(-3, 0), (3, 0), (0, -2), (-2, -2), (2, -2)])


@prop("thumbs_down", wants=ONE)
def _thumbs_down(cv, f, r):
    rows = _rows(THUMB)
    s, x, y = _spot(f, r, 8, len(rows))
    y = min(y, 28)
    if r.chance("arm", 0.6):
        cv.box(x, y - 8, 15 + 17 * s, y - 4, fill=1 if r.chance("dark") else 0)
    _put(cv, x, y, rows, s < 0, r.chance("glove", 0.3), up=True)


@prop("ok_ring", wants=ONE)
def _ok(cv, f, r):
    _one(cv, f, r, OK_RING)


@prop("crossed_fingers", wants=ONE)
def _crossed(cv, f, r):
    _one(cv, f, r, CROSSED, w=8)


@prop("fist_raised", wants=ONE)
def _fist(cv, f, r):
    _, x0, y0 = _one(cv, f, r, FIST, half=r.whole("arm", 2, 3))
    if r.chance("vim", 0.5):
        _dots(cv, f, x0 + 4, y0 - 2, [(0, 0), (0, -1), (-4, 0), (-5, -1), (4, 0), (5, -1)])


@prop("fist_bump", wants=ONE)
def _bump(cv, f, r):
    _, x0, y0 = _one(cv, f, r, KNUCKLES, w=10)
    far = 1 if r.beat < 0.5 else 2
    for k in (-1, 1):
        _dots(cv, f, x0 + 5 + k * (6 + far), y0 - far, [(0, 0), (k, -1)])
    _dots(cv, f, x0 + 5, y0 - 1 - far, [(0, 0), (0, -1)])


@prop("point_sideways", wants=ONE)
def _point_side(cv, f, r):
    rows = _rows(POINT)
    s, x, y = _spot(f, r, 11, len(rows))
    y -= r.whole("lift", 0, 2)
    _sleeve(cv, x - 3 * s, y, r)
    _put(cv, x, y, rows, s < 0, r.chance("glove", 0.3))
    if r.chance("dash", 0.5):
        _dots(cv, f, x + 8 * s, y - 4, [(0, 0), (s, 0)])


@prop("point_at_you", wants=ONE)
def _at_you(cv, f, r):
    _, x0, y0 = _one(cv, f, r, AT_YOU)
    far = 1 if r.beat < 0.5 else 2
    for kx, ky in ((-1, -1), (1, -1)):
        _dots(cv, f, x0 + 4 + kx * (5 + far), y0 + 4 + ky * (5 + far), [(0, 0), (kx, ky)])


def _both(cv, f, r, rows, y, lean=(0, 0), lift=(0, 0)) -> tuple[int, int]:
    """The same hand on both sides of the head, mirrored, on matching sleeves."""
    xs, glove, kind = _pair(f), r.chance("glove", 0.3), r.pick("sleeve", SLEEVES)
    for i, x in enumerate(xs):
        _sleeve(cv, x, y - lift[i], r, kind=kind)
        _put(cv, x, y - lift[i], rows, i == 0, glove, lean[i])
    return xs


@prop("jazz_hands", wants=TWO)
def _jazz(cv, f, r):
    k = round(r.wave(1.4))
    xl, xr = _both(cv, f, r, _palm(long=0.75, palm=4), 29 - r.whole("low", 0, 1), lean=(-k, k))
    if r.chance("sparkle", 0.6):
        for x, d in ((xl, 0), (xr, 1)):
            _dots(cv, f, x + (2 if d else -2), 16 + d, [(0, -1), (-1, 0), (1, 0), (0, 1)])


@prop("fists_cheer", wants=TWO)
def _cheer(cv, f, r):
    k = round(r.wave(1.0))
    lift = (1 + k, 1 - k) if r.chance("in turn") else (1 + k, 1 + k)
    xl, xr = _both(cv, f, r, FIST, 28, lift=lift)
    for x, up in ((xl, lift[0]), (xr, lift[1])):
        if up == 2:
            _dots(cv, f, x, 28 - up - 9, [(0, 0), (0, -1), (-3, 0), (3, 0)])


@prop("shrug_palms", wants=TWO)
def _shrug(cv, f, r):
    rows = _sideways(_palm(long=0.75, palm=4))
    xl, xr = _pair(f)
    y, glove = 30 - r.whole("low", 0, 2), r.chance("glove", 0.25)
    wide = r.chance("thick arms")
    for x, s in ((xl, -1), (xr, 1)):
        elbow = (f.cx + 4 * s, 31)
        for k in range(1 + wide):
            cv.line([(x - 3 * s, y - 2 + 2 * k), (elbow[0] - 2 * k * s, 31)])
        _put(cv, x, y, rows, s < 0, glove)


def _two_sleeves(cv, x, y, r, gap=3, lean=0.6, half=2) -> None:
    kind = r.pick("sleeve", SLEEVES)
    for s in (-1, 1):
        _sleeve(cv, x + s * gap, y, r, half, s * lean, kind)


@prop("applause", wants=MID)
def _applause(cv, f, r):
    apart = 0 if r.beat < 0.5 else 2
    x, y, glove = round(f.cx), 31 - r.whole("low", 0, 1), r.chance("glove", 0.3)
    _two_sleeves(cv, x, y, r, gap=4 + apart)
    _put(cv, x - 2 - apart, y, MITTEN, False, glove)
    _put(cv, x + 3 + apart, y - 1, MITTEN, True, glove)
    if not apart:
        _dots(cv, f, x, y - 11, [(0, 0), (0, -1), (-4, 1), (-5, 0), (4, 1), (5, 0)])


@prop("praying_hands", wants=MID)
def _pray(cv, f, r):
    x, y = round(f.cx), 31 - r.whole("low", 0, 2)
    _two_sleeves(cv, x, y, r, gap=2, lean=r.pick("elbows", (0.5, 1.0)))
    _put(cv, x, y, PRAY, solid=r.chance("glove", 0.3))
    if r.chance("glow", 0.4):
        k = 1 if r.beat < 0.5 else 2
        for s in (-1, 1):
            _dots(cv, f, x + s * (4 + k), y - 8, [(0, 0), (s, -1)])


@prop("hand_heart", wants=MID)
def _heart(cv, f, r):
    x, y = round(f.cx), 31 - r.whole("low", 0, 1)
    kind = r.pick("sleeve", SLEEVES)
    for s in (-1, 1):
        _sleeve(cv, x + 5 * s, y - 3, r, half=2, lean=0.5 * s, kind=kind)
    _put(cv, x, y, HEART, solid=r.chance("glove", 0.3))
    if r.chance("beat", 0.5) and r.beat < 0.5:
        cv.art(x, y - 5, "#.#\n###\n.#.", anchor="centre")


@prop("blank_card", wants=MID)
def _card(cv, f, r):
    half, x = r.whole("half", 6, 10), _clamp(round(f.cx), 11, 20)
    top = max(round(f.cy + f.ry) + r.whole("gap", 0, 2), 20)
    bottom = min(31, top + r.whole("tall", 7, 11))
    style = r.pick("card", ("plain", "shadow", "fold", "tone"))
    cv.box(x - half - 1, top - 1, x + half + 1, bottom + 1, edge=None)
    cv.box(x - half, top, x + half, bottom)
    if style == "shadow":
        cv.line([(x - half + 1, bottom + 1), (x + half + 1, bottom + 1), (x + half + 1, top + 1)])
    elif style == "fold":
        cv.art(x + half - 3, top, "#...\n##..\n#.#.\n####", clear=0)
        cv.art(x + half - 2, top - 1, "...\n ..\n  .")
    elif style == "tone":
        cv.shade(cv.mask(lambda u, v: (abs(u - x) < half - 1) & (v > top + 1) & (v < bottom - 1)),
                 0.25)  # fmt: skip
    grip = min(bottom, top + 2 + r.whole("grip", 4, 6))
    glove = r.chance("glove", 0.3)
    for s in (-1, 1):
        if s == 1 or not r.chance("one hand", 0.2):
            _put(cv, x + s * (half - 1), grip, PINCH, s > 0, glove)


@prop("flexed_arm", wants=ONE)
def _flex(cv, f, r):
    rows = list(_rows(FLEX))
    pumped = r.beat >= 0.5
    if pumped:
        rows[3:5] = [" #..#  ###  ", " #..###...# "]
    s, x, y = _spot(f, r, 11, len(rows))
    y = max(y, 28)
    x0, y0 = _put(cv, x, y, rows, s > 0, r.chance("glove", 0.2))
    if r.chance("sleeve", 0.6):
        a = x0 + (0 if s > 0 else 9)
        cv.shade(cv.mask(lambda u, v: (u >= a) & (u <= a + 2) & (v > y0 + 5) & (v < y)), 0.5)
    if pumped:
        _dots(cv, f, x0 + (3 if s > 0 else 8), y0 + 1, [(0, 0), (0, -1), (2 * s, 1), (3 * s, 0)])


@prop("reaching_out", wants=ONE)
def _reach(cv, f, r):
    rows = _sideways(_palm(long=1.0, palm=4))
    s = _side(f, r)
    go = 1 if r.beat >= 0.5 else 0
    x = (26 if s > 0 else 5) + s * go
    y = 31 - r.whole("low", 0, 2)
    kind = r.pick("sleeve", ("bare", "dark", "tone"))
    a, b = sorted((round(f.cx) - 2 * s, x - 4 * s))
    cv.box(a, y - 9, b, y - 2, edge=None)
    cv.box(a, y - 8, b, y - 3, fill=1 if kind == "dark" else 0)
    if kind == "tone":
        cv.shade(cv.mask(lambda u, v: (u > a) & (u < b) & (v > y - 8) & (v < y - 3)), 0.5)
    _put(cv, x, y, rows, s < 0, r.chance("glove", 0.3))


def _wall(cv, top, style) -> None:
    cv.box(-1, top, 32, 33, fill=1 if style == "night" else 0)
    if style == "brick":
        for y in range(top + 3, 32, 3):
            cv.line([(0, y), (31, y)])
            for x in range((y // 3 % 2) * 3 + 1, 32, 6):
                cv.line([(x, y - 2), (x, y - 1)])
    elif style == "planks":
        for x in range(4, 32, 5):
            cv.line([(x, top), (x, 31)])
    elif style == "hedge":
        cv.shade(cv.mask(lambda u, v: v > top), 0.5)


@prop("wall_peek", wants={"head_w": (0.0, 0.5), "head_h": (0.0, 0.4), "at_y": (-1.0, -0.3)})
def _peek(cv, f, r):
    top = min(f.at(15.5, 26)[1], 25)
    style = r.pick("wall", ("plain", "brick", "planks", "night", "hedge"))
    _wall(cv, top, style)
    reach = round(f.rx * 0.75) + r.whole("out", 2, 4)
    glove = r.chance("glove", 0.3) and style != "night"
    for s in (-1, 1):
        if s == 1 or not r.chance("one hand", 0.15):
            _put(cv, _clamp(round(f.cx) + s * reach, 3, 28), top + 3, GRIP, solid=glove)
