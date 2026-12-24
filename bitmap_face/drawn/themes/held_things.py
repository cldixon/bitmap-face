"""Everyday things held by, next to or in front of a face: mugs, phones, fans, balloons."""

import math

import numpy as np

from bitmap_face.drawn.kit import prop

#: A small head to one side, which leaves about ten pixels beside it and overlaps the rest.
BESIDE = {
    "head_w": (0.0, 0.3), "head_h": (0.0, 0.5), "at_x": (-1.0, 1.0), "tilt": (-0.7, 0.7),
}  # fmt: skip
#: A small head pushed up, for things held under the chin.
ABOVE = {
    "head_w": (0.0, 0.7), "head_h": 0.0, "at_y": -1.0, "at_x": (-0.6, 0.6), "tilt": (-0.5, 0.5),
}  # fmt: skip

FIST = """
 ####
#....#
###..#
#....#
###..#
 ####
"""

HEART = "## ##\n#####\n ###\n  #"
FLAME = (" #\n #\n###\n#.#\n ##", "#\n ##\n###\n#.#\n##", "  #\n #\n###\n#.#\n###")


def _rows(text: str) -> list[str]:
    rows = [line for line in text.split("\n") if line.strip()]
    wide = max(map(len, rows))
    return [line.ljust(wide) for line in rows]


def _side(f, r) -> int:
    """Where there is more room: 1 for the picture's right."""
    return r.side() if abs(f.at_x) < 0.2 else (1 if f.at_x < 0 else -1)


def _put(cv, x, y, text, s=1, clear=1) -> tuple[int, int, np.ndarray]:
    """Art by its middle, kept on the canvas and mirrored for the left side. Gives its corner."""
    rows = _rows(text)
    h, w = len(rows), len(rows[0])
    x0 = int(np.clip(round(x - (w - 1) / 2), 0, max(0, 32 - w)))
    y0 = int(np.clip(round(y - (h - 1) / 2), 0, max(0, 32 - h)))
    cv.art(x0, y0, "\n".join(rows), flip=s < 0, clear=clear)
    a = np.array([list(line) for line in rows])
    return x0, y0, a[:, ::-1] if s < 0 else a


def _inside(cv, corner) -> np.ndarray:
    """The paper pixels of a piece of art that was just put down."""
    x0, y0, a = corner
    m = np.zeros_like(cv.px, bool)
    for j, i in np.argwhere(a == "."):
        if 0 <= y0 + j < 32 and 0 <= x0 + i < 32:
            m[y0 + j, x0 + i] = True
    return m


def _grid(cv) -> tuple[np.ndarray, np.ndarray]:
    return cv._xs, cv._ys


def _tint(cv, mask, tone=0.25) -> None:
    """Tone on bare paper only, a pixel away from every line, so the face stays readable."""
    p = np.pad(cv.px, 1).astype(bool)
    near = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    cv.shade(mask & ~near, tone)


def _fist(cv, x, y, s) -> None:
    _put(cv, x, y, FIST, s, clear=0)


def _wisp(cv, x, y, h, r, phase=0.0) -> None:
    """A curl of steam, climbing from (x, y)."""
    for i in range(h):
        dx = round(1.1 * math.sin(2 * math.pi * (i / 6 + r.beat + phase)))
        for k in (-1, 1):
            cv.set(x + dx + k, y - i, 0)
        cv.set(x + dx, y - i, 1)


def _flame(cv, x, y, r, phase=0) -> None:
    """A flame standing on (x, y)."""
    art = FLAME[int(r.beat * 6 + phase) % 3]
    cv.art(x - 1, y - 4, art)


def _mini_mouth(cv, x, y, w, f) -> None:
    """A small mouth that smiles, frowns and talks with the real one."""
    if f.open > 0.25:
        cv.oval(x, y, w * 0.7, 0.8 + 1.4 * f.open, fill=1)
        return
    k = round(1.4 * f.curve)
    cv.line([(x - w, y - k), (x - w / 2, y), (x + w / 2, y), (x + w, y - k)])


MUGS = (
    "#########\n#.......#\n#.......####\n#.......#..#\n#.......#..#\n#.......####\n#.......#\n#########",
    "##########\n#........#\n#........###\n#........# #\n#........###\n #......#\n  ######",
    " #######\n#.......#\n#.......###\n#.......#..#\n#.......#..#\n#.......###\n#.......#\n #######",
)  # fmt: skip


@prop("steaming_mug", wants=BESIDE)
def _mug(cv, f, r):
    s = _side(f, r)
    y = f.at(0, 25)[1] + r.whole("drop", 0, 3)
    corner = _put(cv, f.cx + s * (f.rx + 2), y, r.pick("shape", MUGS), s)
    body, (xs, ys) = _inside(cv, corner), _grid(cv)
    x0, y0, a = corner
    mid = x0 + (4 if s > 0 else a.shape[1] - 5)
    body &= np.abs(xs - mid) < 5
    style = r.pick("style", ("plain", "dark", "band", "heart", "tone", "stripes"))
    if style == "dark":
        cv.px[body & (ys > y0 + 1)] = 1
    elif style == "band":
        cv.px[body & (abs(ys - y0 - 4) < 1.1)] = 1
    elif style == "heart":
        cv.art(mid - 2, y0 + 2, HEART)
    elif style == "tone":
        cv.shade(body & (ys > y0 + 2), 0.5)
    elif style == "stripes":
        cv.px[body & ((xs - mid) % 2 == 0) & (ys > y0 + 1)] = 1
    for i in range(n := r.whole("wisps", 1, 2)):
        _wisp(cv, mid + (4 * i - 2 if n > 1 else 0), y0 - 2, r.whole("steam", 5, 8), r, i / 2)


GLASSES = (
    "#.......#\n#.......#\n#.......#\n#.......#\n #.....#\n  #...#\n   ###\n    #\n    #\n    #\n  #####",
    "#.....#\n#.....#\n#.....#\n#.....#\n#.....#\n#.....#\n #...#\n  ###\n   #\n   #\n   #\n #####",
    "###########\n #.......#\n  #.....#\n   #...#\n    #.#\n     #\n     #\n     #\n     #\n   #####",
)  # fmt: skip


@prop("wine_glass", wants=BESIDE)
def _wine(cv, f, r):
    s = _side(f, r)
    kind = r.pick("glass", (0, 0, 1, 2))
    y = f.at(0, 23)[1] + r.whole("lift", -5, 2)
    corner = _put(cv, f.cx + s * (f.rx + 3), y, GLASSES[kind], s)
    xs, ys = _grid(cv)
    x0, y0, a = corner
    mid = x0 + (a.shape[1] - 1) / 2
    tip = 0.28 * r.wave()
    drink = _inside(cv, corner) & (ys > y0 + r.whole("level", 1, 3) + tip * (xs - mid))
    if kind == 1:
        cv.shade(drink, 0.25)
        for i in range(3):
            up = (r.beat + i / 3) % 1
            cv.set(int(mid) + (-1, 1, 0)[i], y0 + 5 - round(7 * up))
    else:
        cv.px[drink] = 1
    if kind == 2:
        cv.line([(mid, y0 + 2), (mid + 5 * s, y0 - 4)])
        cv.disc(mid, y0 + 2, 1.5, ink=1 if r.chance("olive") else 0)


@prop("ice_cream", wants=BESIDE)
def _ice(cv, f, r):
    s = _side(f, r)
    x = round(min(max(f.cx + s * (f.rx + 2), 5), 26))
    y = f.at(0, 24)[1] + r.whole("lift", -1, 2)
    if r.chance("stick", 0.3):
        cv.box(x - 5, y - 13, x + 5, y + 1, edge=0)
        cv.box(x - 2, y, x + 2, y + 9, edge=0)
        cv.box(x - 1, y + 1, x + 1, y + 7)
        body = _pill(cv, x, y - 12, y + 1, 4.4) & (cv._ys <= y)
        cv.shape(body)
        style = r.pick("dip", ("dark", "tone", "ribs"))
        if style == "dark":
            cv.px[body & (cv._ys < y - 4 + (cv._xs - x) % 2)] = 1
            cv.line([(x - 2, y - 9), (x - 2, y - 7)], ink=0)
        elif style == "tone":
            cv.shade(_pill(cv, x, y - 10, y - 2, 2.4), 0.5)
        else:
            cv.line([(x - 1, y - 9), (x - 1, y - 2)])
            cv.line([(x + 1, y - 9), (x + 1, y - 2)])
        _drip(cv, x + 3 * s, y + 2, r)
        return
    cone = [(x - 5, y), (x + 5, y), (x, y + 9)]
    n = r.pick("scoops", (1, 2, 2, 3))
    for i in range(n):
        cv.oval(x, y - 3 - 4 * i, 6, 5, edge=0)
    cv.poly([(x - 6, y), (x + 6, y), (x, y + 11)], edge=0)
    for i in range(n):
        rx = 5 - 0.6 * i
        cv.oval(x, y - 2 - 4 * i, rx, 3.6)
        tone = r.pick(f"taste{i}", (0, 0.5, 1))
        m = cv.ellipse_mask(x, y - 2 - 4 * i, rx - 1.2, 2.4)
        cv.px[m] = tone == 1
        if 0 < tone < 1:
            cv.shade(m, tone)
    cv.poly(cone)
    if r.chance("waffle", 0.6):
        cv.line([(x + 2, y + 1), (x - 2, y + 5)])
    else:
        cv.line([(x - 4, y + 2), (x + 4, y + 2)])
    if r.chance("cherry") and n < 3:
        cv.art(x - 1, y - 4 - 4 * n, "##\n##\n##", clear=1)


def _pill(cv, x, y0, y1, w) -> np.ndarray:
    xs, ys = _grid(cv)
    dy = np.maximum(np.maximum(y0 + w - 1 - ys, ys - y1 + 1), 0)
    return np.hypot(xs - x, dy) <= w


def _drip(cv, x, y, r) -> None:
    drop = y + round(6 * r.beat)
    cv.set(x, drop)
    cv.set(x, drop + 1)


PIZZA = (
    """
 ###########
#...........#
#############
 #.........#
 #.........#
  #.......#
  #.......#
   #.....#
   #.....#
    #...#
    #...#
     #.#
      #""",
    """
 #########
#.........#
###########
 #.......#
 #.......#
  #.....#
  #.....#
   #...#
   #...#
    #.#
     #""",
)


@prop("pizza_slice", wants=BESIDE)
def _pizza(cv, f, r):
    s = _side(f, r)
    art = r.pick("size", PIZZA)
    y = f.at(0, 23)[1] + r.whole("low", -1, 2)
    x0, y0, a = _put(cv, f.cx + s * (f.rx + 1), y, art, s)
    mid, tall = x0 + a.shape[1] // 2, a.shape[0]
    top = r.pick("topping", ("salami", "salami", "olives", "herbs"))
    if top == "salami":
        for dx, dy in ((-2, 4), (2, 6 if tall > 11 else 5), (-1, 8)):
            if tall > 11 or dy < 8:
                cv.art(mid + dx - 1, y0 + dy, "##\n##")
    elif top == "olives":
        cv.art(mid - 3, y0 + 4, "##\n##")
        cv.art(mid + 1, y0 + 4, " #\n#.#\n #")
    else:
        body = _inside(cv, (x0, y0, a)) & (cv._ys > y0 + 2)
        cv.px[body & ((cv._xs + 2 * cv._ys) % 5 == 0)] = 1
    if r.chance("dark_crust"):
        cv.line([(x0 + 1, y0 + 1), (x0 + a.shape[1] - 2, y0 + 1)])
    if r.chance("bitten", 0.4):
        cv.box(mid - 3, y0 + tall - 3, mid + 3, y0 + tall, edge=0)
        cv.art(mid - 2, y0 + tall - 4, "#...#\n ###")
    elif r.chance("cheese", 0.7):
        low = y0 + tall - 5
        cv.line([(mid + 2 * s, low), (mid + 2 * s, low + 2 + round(r.wave(1)))])


@prop("phone_at_ear", wants={**BESIDE, "head_h": (0.0, 0.8)})
def _call(cv, f, r):
    s = _side(f, r)
    x, y = round(f.cx + s * (f.rx + 1)), round(f.cy + 1)
    x = min(max(x, 4), 27)
    kind = r.pick("kind", ("slab", "receiver", "receiver", "brick"))
    if kind == "receiver":
        art = " ####\n######\n######\n###\n###\n ##\n ##\n ##\n###\n###\n######\n######\n ####"
        _put(cv, x, y, art, -1 * s)
        if r.chance("cord", 0.7):
            for i in range(32 - y - 7):
                cv.set(x + s * (2 + (i // 2) % 2), y + 7 + i)
    elif kind == "slab":
        cv.box(x - 3, y - 8, x + 3, y + 7, edge=0)
        cv.box(x - 2, y - 7, x + 2, y + 6, fill=r.pick("fill", (0, 1)))
        _put(cv, x + s, y + 4, FIST, s, clear=0)
    else:
        cv.line([(x + 2 * s, y - 13), (x + 2 * s, y - 6)])
        cv.box(x - 4, y - 7, x + 4, y + 8, edge=0)
        cv.box(x - 3, y - 6, x + 3, y + 7)
        cv.box(x - 1, y - 4, x + 1, y - 2, fill=1)
        for i in range(6):
            cv.set(x - 1 + 2 * (i % 2), y + 1 + 2 * (i // 2))
    if r.chance("ring", 0.6):
        for i in range(1 + int(2.99 * r.beat)):
            cv.arc(x + s, y - 7, 3 + 2 * i, 3 + 2 * i, -90, -90 + 80 * s)


@prop("lit_by_phone", replaces=("extras", "hat"), wants=ABOVE)
def _glow(cv, f, r):
    xs, ys = _grid(cv)
    x = round(f.cx + r.whole("off", -2, 2))
    top = min(round(f.cy + f.ry), 23)
    wide = 6 + (top - ys) * r.real("spread", 0.25, 0.6)
    lit = (np.abs(xs - x) < wide) & (ys < top)
    if r.chance("night", 0.5):
        cv.px[~f.head & (ys < 32) & (cv.px == 0)] = 1
        cv.px[lit & ~f.head] = 0
    _tint(cv, f.head & ~lit, 0.5)
    _tint(cv, f.head & lit & (ys < f.at(0, 11)[1]), 0.25)
    cv.box(x - 5, top - 1, x + 5, 31, edge=0)
    cv.box(x - 4, top, x + 4, 31, fill=r.pick("case", (0, 1)))
    lens = 1 - int(cv.px[top + 2, x])
    cv.box(x - 2, top + 2, x - 1, top + 3, fill=lens, edge=lens)
    for s in (-1, 1):
        _put(cv, x + 6 * s, 29, FIST, s, clear=1)


PLATES = ("text", "text", "photo", "advert")


@prop("newspaper", replaces=("extras",), wants={**ABOVE, "at_y": (-1.0, -0.5), "turn_y": -0.4})
def _paper(cv, f, r):
    top = f.at(15.5, 18)[1] + r.whole("low", 0, 1)
    half = r.whole("half", 12, 14)
    x = min(max(f.cx, half), 31 - half)
    x = round(x)
    cv.box(x - half - 1, top - 1, x + half + 1, 31, edge=0)
    cv.box(x - half, top, x + half, 32)
    cv.line([(x, top), (x, 31)])
    cv.box(x - half + 2, top + 2, x - 2 if r.chance("split") else x + half - 2, top + 3, fill=1)
    for s in (-1, 1):
        a, b = sorted((x + 2 * s, x + (half - 2) * s))
        if r.pick(f"plate{s}", PLATES) == "photo":
            cv.box(a, top + 5, b, top + 10)
            cv.shade(cv.ellipse_mask((a + b) / 2, top + 10, 4, 3) & (cv._ys < top + 10), 0.5)
        else:
            for i in range(4):
                short = r.whole(f"short{s}{i}", 0, 4) if i % 2 else 0
                cv.line([(a, top + 5 + 2 * i), (b - short, top + 5 + 2 * i)])
        _put(cv, x + s * half, top + 7, " ##\n#..#\n ###\n#..#\n ##", s, clear=0)


EMBLEMS = {
    "star": "  #\n  #\n#####\n ###\n## ##",
    "heart": HEART,
    "moon": " ##\n##\n##\n###\n ###",
    "eye": "  ###\n #...#\n#..#..#\n #...#\n  ###",
    "drop": "  #\n  #\n ###\n#####\n ###",
    "tick": "      #\n     ##\n#   ##\n## ##\n ###\n  #",
    "cross": "#   #\n ###\n  #\n ###\n#   #",
    "exclaim": "##\n##\n##\n\n##",
    "sun": "#  #  #\n  ###\n ##### \n#######\n #####\n  ###\n#  #  #",
    "arrow": "   #\n  ###\n #####\n   #\n   #\n   #",
    "note": " ####\n #  #\n #  #\n## ##\n## ##",
}


@prop("reading_book", replaces=("extras",), wants={**ABOVE, "turn_y": (-0.7, 0.0)})
def _book(cv, f, r):
    top = f.at(15.5, 20)[1] + r.whole("low", 0, 1)
    half, tall = r.whole("half", 9, 12), r.whole("tall", 9, 11)
    x = round(min(max(f.cx, half + 1), 30 - half))
    dark = r.pick("cover", ("dark", "dark", "plain", "tone"))
    for s in (-1, 1):
        edge = [(x, top + 2), (x + half * s, top), (x + half * s, top + tall), (x, top + tall + 2)]
        out = [(x, top), (x + (half + 1) * s, top - 2), (x + (half + 1) * s, top + tall + 1)]
        cv.poly([*out, (x, top + tall + 3)], edge=0)
        cv.poly(edge)
        inner = [(x + s, top + 4), (x + (half - 1) * s, top + 2)]
        inner += [(x + (half - 1) * s, top + tall - 1), (x + s, top + tall + 1)]
        if dark == "dark":
            cv.poly(edge, fill=1)
        elif dark == "tone":
            m = np.zeros((32, 32), bool)
            xs, ys = _grid(cv)
            m |= ((xs - x) * s > 1) & ((xs - x) * s < half - 1)
            m &= (ys > top + 2) & (ys < top + tall)
            cv.shade(m, 0.5)
        else:
            cv.line(inner)
        cv.line([(x, top), (x + half * s, top - 2 + 1)])
    cv.line([(x, top), (x, top + tall + 2)], ink=0 if dark == "dark" else 1)
    art = EMBLEMS[r.pick("emblem", ("star", "heart", "moon", "eye", "drop"))]
    if dark == "dark":
        art = art.replace(".", " ").replace("#", ".")
    if dark != "plain" or half > 9:
        _put(cv, x + half / 2 + 0.5, top + 6, art, clear=0)
    for s in (-1, 1):
        _put(cv, x + s * (half + 1), top + 7, " ##\n#..#\n ###\n#..#\n ##", s, clear=0)


@prop("love_letter", wants=BESIDE)
def _letter(cv, f, r):
    s = _side(f, r)
    y = f.at(0, 25)[1] + round(r.wave(0.6))
    w, h = r.whole("w", 13, 15), r.whole("h", 9, 10)
    x0 = round(min(max(f.cx + s * (f.rx + 2) - w / 2, 1), 31 - w))
    y0 = min(round(y - h / 2), 31 - h)
    mid = x0 + (w - 1) / 2
    cv.box(x0 - 1, y0 - 1, x0 + w, y0 + h, edge=0)
    if r.chance("open", 0.4):
        cv.poly([(x0, y0), (mid, y0 - 5), (x0 + w - 1, y0)])
        cv.box(x0 + 2, y0 - 7, x0 + w - 3, y0 + 3)
        for i in range(3):
            cv.line(
                [(x0 + 4, y0 - 5 + 2 * i), (x0 + w - 5 - r.whole(f"l{i}", 0, 3), y0 - 5 + 2 * i)]
            )
        cv.box(x0, y0, x0 + w - 1, y0 + h - 1, fill=None)
        cv.poly([(x0, y0), (mid, y0 + 4), (x0 + w - 1, y0), (x0 + w - 1, y0 + 8), (x0, y0 + 8)])
        cv.box(x0, y0 + 1, x0 + w - 1, y0 + h - 1, fill=None)
        return
    cv.box(x0, y0, x0 + w - 1, y0 + h - 1)
    if r.chance("stamp", 0.35):
        cv.box(x0 + w - 5, y0 + 2, x0 + w - 3, y0 + 4, fill=1)
        for i in range(2):
            cv.line([(x0 + 3, y0 + 4 + 2 * i), (x0 + 7 + i, y0 + 4 + 2 * i)])
        return
    cv.line([(x0, y0), (mid, y0 + 5), (x0 + w - 1, y0)])
    if r.chance("seal", 0.7):
        _put(cv, mid, y0 + 5, HEART if r.chance("heart", 0.7) else " ###\n#####\n#####\n ###")


@prop(
    "umbrella_in_rain", replaces=("hat", "extras"),
    wants={"head_w": (0.0, 0.2), "head_h": 0.0, "at_y": 1.0, "at_x": (-0.7, 0.7)},
)  # fmt: skip
def _umbrella(cv, f, r):
    s = _side(f, r)
    xs, ys = _grid(cv)
    x = round(min(max(f.cx + 2 * s, 14), 17))
    half, low = r.whole("half", 12, 14), r.whole("low", 10, 11)
    pole = min(max(x + s * 11, 2), 29)
    n = r.whole("rain", 5, 8)
    for i in range(n):
        dx = round(i * 31 / (n - 1))
        for k in range(4):
            y = (r.whole(f"drop{i}", 0, 10) + 11 * k + round(11 * r.beat)) % 44 - 4
            if not f.head[min(max(y, 0), 31)].any() or not f.cx - 12 < dx < f.cx + 12:
                cv.line([(dx, y), (dx, y + 2)])
    dome = ((xs - x) / half) ** 2 + ((ys - low) / (low - 1)) ** 2 <= 1
    dome &= ys <= low
    cv.box(x - half - 1, 0, x + half + 1, low + 1, edge=0)
    scallop = np.abs(np.sin((xs - x + half) * math.pi / (2 * half / 4))) * 2.2
    dome &= ys < low - scallop + 1.2
    cv.shape(dome)
    style = r.pick("panels", ("wedge", "dark", "ribs", "dots"))
    u = np.abs(xs - x) / np.maximum(np.sqrt(np.clip(1 - ((ys - low) / low) ** 2, 0.02, 1)), 0.1)
    if style == "wedge":
        cv.px[dome & (u < half / 2)] = 1
        cv.px[dome & (u < 1)] = 0
    elif style == "dark":
        cv.px[dome] = 1
        cv.px[dome & (ys > 1) & (ys < low - 2) & (np.abs(u - half / 2) < 0.8)] = 0
    elif style == "dots":
        cv.px[dome & ((xs - x) % 4 == 0) & ((ys + (xs - x) // 4 * 2) % 4 == 0)] = 1
    else:
        cv.px[dome & (np.abs(u - half / 2) < 0.6)] = 1
        cv.px[dome & (xs == x)] = 1
    cv.line([(x, 0), (x, 1)])
    cv.box(pole - 1, low, pole + 1, 27, edge=0)
    cv.line([(pole, low - 1), (pole, 29)])
    _put(cv, pole, 26, FIST, s, clear=1)


@prop("balloon_on_string", wants=BESIDE)
def _balloon(cv, f, r):
    s = _side(f, r)
    kind = r.pick("kind", ("round", "round", "long", "heart", "pair"))
    rx = r.real("rx", 4, 5.2)
    ry = rx + (0.8 if kind != "long" else 3.5)
    x = min(max(f.cx + s * (f.rx + 3), 6), 25)
    y = ry + 1.4 + r.whole("low", 0, 3) + round(r.wave(1))
    hx, hy = min(max(round(f.cx + s * (f.rx + 1)), 3), 28), 28
    cv.line([(x, y + ry), (x + round(r.wave(1.4, 0.2)), (y + hy + ry) / 2), (hx, hy - 2)])
    dark = r.chance("dark", 0.55)
    if kind == "pair":
        cv.oval(x - 4 * s, y + 3, rx, ry, edge=0)
        cv.oval(x - 4 * s, y + 3, rx - 1, ry - 1, fill=1 - dark)
    if kind == "heart":
        big = "  ##   ##\n #..# #..#\n#....#....#\n#.........#\n #.......#\n  #.....#\n   #...#\n"
        big += "    #.#\n     #"
        _put(cv, x, y, big.replace(".", "#") if dark else big)
    else:
        cv.oval(x, y, rx + 1, ry + 1, edge=0)
        cv.oval(x, y, rx, ry, fill=int(dark))
        cv.art(round(x) - 1, round(y + ry), " #\n###")
    if dark or kind != "heart":
        cv.line([(x - 2, y - 1), (x - 1, y - ry / 2)], ink=1 - int(dark))
    _put(cv, hx, hy, FIST, s)


@prop("magnifying_glass", replaces=("glasses",), wants={"head_w": (0.2, 0.9), "tilt": (-0.5, 0.5)})
def _lens(cv, f, r):
    s = r.side()
    ex, ey = f.at(15.5 + 5.5 * s, 13)
    n = r.whole("size", 6, 8)
    ex, ey = min(max(ex + s, n), 31 - n), max(ey, n)
    end = (ex + s * n * 1.35, ey + n * 1.9)
    cv.line([(ex + s * n * 0.6, ey + n * 0.8), end], ink=0, thick=3)
    cv.oval(ex, ey, n + 1, n + 1, edge=0)
    cv.line([(ex + s * n * 0.6, ey + n * 0.8), end], thick=2)
    cv.oval(ex, ey, n, n, fill=1)
    n -= r.pick("rim", (1, 1, 2))
    cv.oval(ex, ey, n, n, edge=0)
    opened = f.open_l if s < 0 else f.open_r
    h = (n - 1.5) * opened
    if h < 1:
        cv.arc(ex, ey - 2, n - 2.5, 3, 20, 160)
        for d in (-3, 0, 3):
            cv.line([(ex + d, ey + 2 - (d != 0)), (ex + d * 1.3, ey + 3)])
        return
    px, py = round(ex + 1.4 * f.gaze_x), round(ey + f.gaze_y)
    cv.px[cv.ellipse_mask(px, py, n - 2.4, h) & cv.ellipse_mask(ex, ey, n - 1, n - 1)] = 1
    if h > 2:
        cv.art(px - 2, py - 2, "..\n..")
        cv.set(px + 1, py + 1, 0)


@prop("camera_at_eye", replaces=("glasses",), wants={"head_w": (0.0, 0.7), "tilt": (-0.4, 0.4)})
def _camera(cv, f, r):
    both = r.chance("both", 0.4)
    s = 0 if both else r.side()
    half, tall = r.pick("half", (7, 8, 9)), r.whole("tall", 9, 10)
    x, y = f.at(15.5 + 5.5 * s, 13)
    x = min(max(x + 2 * s, half + 1), 30 - half)
    dark = r.pick("body", ("dark", "plain", "strip"))
    top = max(y - tall // 2, 3)
    cv.box(x - half - 1, top - 1, x + half + 1, top + tall + 1, edge=0)
    cv.box(x - 4, top - 3, x + 3, top, fill=int(dark != "plain"))
    cv.box(x - half, top, x + half, top + tall, fill=int(dark == "dark"))
    if dark == "strip":
        cv.box(x - half, top + 3, x + half, top + tall - 2, fill=1)
    cy = top + tall // 2
    cv.oval(x, cy, 4.3, 4.3, edge=0 if dark != "plain" else 1)
    shut = max(f.open_l, f.open_r) < 0.2
    if shut:
        cv.line([(x - 3, cy + 2), (x + 3, cy - 2)])
        cv.line([(x - 3, cy - 2), (x + 3, cy + 2)])
    else:
        cv.disc(x + round(f.gaze_x), cy + round(f.gaze_y), 2)
        cv.set(x + round(f.gaze_x) - 1, cy + round(f.gaze_y) - 1, 0)
    side = s or r.side("button")
    cv.box(x + side * (half - 3), top - 1, x + side * (half - 1), top - 1, fill=1)
    if r.chance("flash", 0.6) and r.beat < 0.5:
        fx, fy = x - side * (half - 1), top - 1
        n = 3 + round(4 * r.beat)
        for a in range(150, 400, 40):
            t = math.radians(a)
            c, d = math.cos(t), math.sin(t)
            cv.line([(fx + 2 * c, fy + 2 * d), (fx + n * c, fy + n * d)])


@prop("candle_light", replaces=("extras",), wants=BESIDE)
def _candle(cv, f, r):
    s = _side(f, r)
    xs, ys = _grid(cv)
    x = round(min(max(f.cx + s * (f.rx + 2), 5), 26))
    top = 28 - r.whole("tall", 6, 10)
    if r.chance("shade", 0.75):
        far = np.hypot((xs - x), (ys - top) * 0.9) > r.whole("reach", 17, 20)
        _tint(cv, f.head & far, 0.5)
    cv.box(x - 3, top - 7, x + 3, 27, edge=0)
    cv.box(x - 5, 25, x + 5, 31, edge=0)
    cv.box(x - 2, top, x + 2, 28)
    if r.chance("drips"):
        cv.line([(x - 1, top), (x - 1, top + 3)])
        cv.line([(x + 1, top), (x + 1, top + 1)])
    elif r.chance("twist"):
        for y in range(top + 2, 27, 3):
            cv.line([(x - 2, y + 1), (x + 2, y - 1)])
    if r.chance("dish", 0.6):
        cv.art(x - 5, 28, "###########\n#.........#\n #########")
        cv.arc(x + s * 5, 27, 2, 2, 0, 360)
    else:
        _put(cv, x, 28, FIST, s, clear=1)
    _flame(cv, x, top - 1, r)
    if r.chance("rays"):
        n = round(6 + r.wave(0.6))
        for a in (-150, -120, -60, -30):
            c, d = math.cos(math.radians(a)), math.sin(math.radians(a))
            cv.set(round(x + n * c), round(top - 3 + n * d))


@prop("torch_under_chin", replaces=("hat", "extras", "ears"), wants={**ABOVE, "at_x": (-0.3, 0.3)})
def _torch(cv, f, r):
    xs, ys = _grid(cv)
    x, top = round(f.cx + r.whole("off", -2, 2)), min(round(f.cy + f.ry), 22) + 1
    wide = 4 + (top - ys) * r.real("spread", 0.5, 0.8)
    beam = (np.abs(xs - x) < wide) & (ys <= top)
    dark = ~f.head & ~beam
    style = r.pick("night", ("black", "black", "dots", "dusk"))
    if style == "black":
        cv.px[dark] = 1
    elif style == "dots":
        cv.shade(dark, 0.5)
    _tint(cv, f.head & (~beam | (ys < f.at(0, 8)[1])), 0.5)
    cv.px[beam & ~f.head] = 0
    lens = "#########\n#.......#\n #.....#\n  #...#\n  #...#\n  #.#.#\n  #...#\n  #...#\n  #####"
    if r.chance("dark"):
        lens = (
            "#########\n#.......#\n #######\n  #####\n  #####\n  ##.##\n  #####\n  #####\n  #####"
        )
    x0, y0, _ = _put(cv, x, top + 4.5, lens)
    _put(cv, x0 + 6, y0 + 7, FIST, r.side("hand"), clear=0)


BLOOMS = {
    "bell": "  ###\n #...#\n #...#\n#.....#\n#.#.#.#\n ## ##",
    "dark": " ## ##\n#######\n##...##\n #...#\n##...##\n#######\n ## ##",
    "tulip": "#.###.#\n#.###.#\n###.###\n###.###\n #####\n  ###",
    "sun": "#..#..#\n.#####.\n.#...#.\n##.#.##\n.#...#.\n.#####.\n#..#..#",
}
#: The same garden, small enough for a bunch.
POSIES = {
    "round": " ###\n#...#\n#.#.#\n#...#\n ###",
    "dark": " # #\n#####\n ###\n#####\n # #",
    "tulip": "#.#.#\n#####\n#####\n ###",
    "star": "  #\n #.#\n#.#.#\n #.#\n  #",
    "berry": " ##\n####\n####\n ##",
}


def _leaf(cv, x, y, s) -> None:
    cv.art(x if s > 0 else x - 3, y, " ##\n####\n##", flip=s < 0)


@prop("smelling_flower", replaces=("nose",), wants={**BESIDE, "turn_y": (-0.7, 0.3)})
def _smell(cv, f, r):
    s = _side(f, r)
    nx, ny = f.at(15.5 + 5 * s, 20)
    nx, ny = nx + round(r.wave(0.6)) * s, ny + r.whole("low", 0, 2)
    ex = round(min(max(f.cx + s * (f.rx + 3), 3), 28))
    stem = [(nx + s, ny + 3), (nx + 4 * s, ny + 6), (ex, 28)]
    cv.line(stem, ink=0, thick=3)
    cv.line(stem)
    _leaf(cv, nx + 5 * s, min(ny + 5, 24), s)
    _put(cv, nx, ny, BLOOMS[r.pick("bloom", tuple(BLOOMS))], s)
    _put(cv, ex, 29, FIST, s)
    if r.chance("petal"):
        fall = ny + 4 + round(8 * r.beat)
        cv.art(nx - 4 * s + round(r.wave(1)), fall, "##", clear=1)


@prop("wrapped_gift", replaces=("extras",), wants={**ABOVE, "turn_y": (-1.0, -0.3)})
def _gift(cv, f, r):
    half, tall = r.whole("half", 6, 9), r.whole("tall", 7, 9)
    shake = round(r.wave(1)) if r.chance("shake", 0.6) else 0
    x, y = round(min(max(f.cx, half + 4), 27 - half)) + shake, 31 - tall
    xs, ys = _grid(cv)
    cv.box(x - half - 1, y - 1, x + half + 1, 31, edge=0)
    cv.box(x - half, y, x + half, 31)
    inner = (np.abs(xs - x) < half) & (ys > y) & (ys < 31)
    wrap = r.pick("wrap", ("dark", "dots", "stripes", "tone", "plain"))
    if wrap == "dark":
        cv.px[inner] = 1
    elif wrap == "dots":
        cv.px[inner & ((xs - x) % 4 == 0) & ((ys - y) % 4 == 2)] = 1
        cv.px[inner & ((xs - x) % 4 == 2) & ((ys - y) % 4 == 0)] = 1
    elif wrap == "stripes":
        cv.px[inner & ((xs + ys) % 4 == 0)] = 1
    elif wrap == "tone":
        cv.shade(inner, 0.5)
    light = wrap in ("dark", "tone")
    cv.px[inner & (np.abs(xs - x) <= 2)] = 0
    cv.px[inner & (np.abs(xs - x) <= (0 if light else 1))] = 0 if light else 1
    if r.chance("lid"):
        cv.box(x - half - 1, y - 1, x + half + 1, y + 2)
        cv.box(x - 1, y - 1, x + 1, y + 2, fill=1)
    bow = r.pick("bow", (" ##   ##\n#..# #..#\n#...#...#\n ##.#.##\n   ###",
                         " ##   ##\n#### ####\n#########\n ### ###\n#   #   #",
                         "  #####\n #.#.#.#\n #######\n  #.#.#\n   ###"))  # fmt: skip
    _put(cv, x, y - 3, bow)
    for s in (-1, 1):
        _put(cv, x + s * (half + 1), y + tall - 3, " ##\n#..#\n ###\n#..#\n ##", s, clear=0)


@prop("handkerchief", replaces=("extras",), wants={"head_w": (0.2, 0.8), "head_h": (0.0, 0.8)})
def _hanky(cv, f, r):
    s = r.side()
    if r.chance("dab", 0.65):
        _dab(cv, f, r, s)
        return
    x, y = f.at(15.5, 20)
    y = min(y + round(abs(r.wave(1))), 23)
    w, h = r.whole("w", 6, 8), r.whole("h", 9, 11)
    points = [(x - w, y), (x - 2, y - 2), (x + 2, y - 2), (x + w, y)]
    points += [(x + w - 1, y + h - 3), (x + w // 2, y + h - 1), (x, y + h - 3)]
    points += [(x - w // 2, y + h - 1), (x - w + 1, y + h - 3)]
    cv.oval(x, y + 3, w + 1.5, 6, edge=0)
    cv.poly(points)
    _cloth(cv, r, x, y + 3, w - 1.5, 3.5)
    _put(cv, x + s * (w - 1), y + h - 2, FIST, s)
    for k in (-1, 1):
        if r.beat > 0.5:
            cv.line([(x + k * (w + 4), y - 2), (x + k * (w + 6), y - 4)])


def _cloth(cv, r, x, y, w, h) -> None:
    """Folds, spots or a check, in a box round (x, y)."""
    xs, ys = _grid(cv)
    m = (np.abs(xs - x) <= w) & (np.abs(ys - y) <= h)
    style = r.pick("cloth", ("folds", "dots", "dots"))
    if style == "folds":
        for i in (-1, 1):
            cv.line([(x + i, y - h + 1), (x + i * 3, y + h - 1)])
    else:
        cv.px[m & ((xs - x) % 3 == 0) & ((ys - y) % 3 == 0)] = 1


def _dab(cv, f, r, s) -> None:
    """A corner of the cloth at one eye, while the other one runs."""
    x, y = f.at(15.5 + 6 * s, 18)
    x, y = x + s, min(y + round(r.wave(0.8)), 21)
    cloth = [(x - 3 * s, y - 3), (x + 2 * s, y - 4), (x + 5 * s, y + 3), (x + 7 * s, y + 9)]
    cloth += [(x + 2 * s, y + 8), (x - 2 * s, y + 10), (x - 3 * s, y + 4)]
    cv.oval(x + s, y + 2, 5.5, 7, edge=0)
    cv.poly(cloth)
    dx, dy = (3, 2) if r.chance("small spots") else (2, 3)
    for i in range(6):
        cv.set(x + s * (i % 2 * dx - 1 + i // 2), y - 1 + i // 2 * dy)
    _put(cv, x + 3 * s, y + 4, FIST, s, clear=1)
    tx, ty = f.at(15.5 - 5 * s, 18)
    cv.art(tx - 1, ty + round(5 * r.beat), " #\n###\n###", clear=1)


@prop("folding_fan", replaces=("extras",), wants={"head_w": (0.1, 0.8), "head_h": (0.0, 0.8)})
def _fan(cv, f, r):
    s = r.side()
    px, py = f.cx + s * r.whole("off", 2, 5), min(f.at(0, 30)[1] + 2, 29)
    big = min(r.real("big", 11, 13), py - f.at(0, 17)[1] + 1)
    turn = r.wave(8) - 90 + s * r.whole("lean", 0, 15)
    n, spread = r.whole("ribs", 5, 7), r.whole("spread", 66, 80)
    xs, ys = _grid(cv)
    ang = (np.degrees(np.arctan2(ys - py, xs - px)) - turn + 180) % 360 - 180
    dist = np.hypot(xs - px, ys - py)
    leaf = (np.abs(ang) <= spread) & (dist <= big)
    cv.px[(np.abs(ang) <= spread + 6) & (dist <= big + 1.2)] = 0
    cv.shape(leaf)
    style = r.pick("paper", ("band", "dark", "tone", "plain", "wedges"))
    outer = leaf & (dist > big * 0.5) & (dist < big - 0.8) & (np.abs(ang) < spread - 4)
    step = 2 * spread / n
    if style == "band":
        cv.px[leaf & (np.abs(dist - big * 0.75) < 1)] = 1
    elif style == "dark":
        cv.px[outer] = 1
    elif style == "tone":
        cv.shade(outer, 0.5)
    elif style == "wedges":
        cv.px[outer & (((ang + spread) // step) % 2 == 0)] = 1
    for i in range(n + 1):
        t = math.radians(turn - spread + i * step)
        reach = big if style in ("band", "plain") else big * 0.5
        cv.line([(px, py), (px + reach * math.cos(t), py + reach * math.sin(t))])
        if style == "dark":
            c, d = math.cos(t), math.sin(t)
            a, b = big * 0.5, big - 1.5
            cv.line([(px + a * c, py + a * d), (px + b * c, py + b * d)], ink=0)
    _put(cv, px, py + 1, FIST, s, clear=0)


@prop("hand_mirror", wants=BESIDE)
def _mirror(cv, f, r):
    s = _side(f, r)
    n = r.pick("size", (6, 6, 7))
    x = min(max(f.cx + s * (f.rx + 3), n + 0.5), 30.5 - n)
    y = min(max(f.at(0, 16)[1] + r.whole("low", -2, 3), n + 1), 20)
    x, y = round(x), round(y)
    cv.box(x - 2, y + n, x + 2, 31, edge=0)
    cv.box(x - 1, y + n - 1, x + 1, 31, fill=int(r.chance("dark")))
    tall = r.pick("tall", (0, 1))
    cv.oval(x, y, n + 1, n + 1 + tall, edge=0)
    cv.oval(x, y, n, n + tall, fill=1)
    cv.oval(x, y, n - 1.2, n - 1.2 + tall, edge=0)
    gap = 2
    for k, o in ((-1, f.open_r), (1, f.open_l)):
        ex, ey = x + k * gap - round(f.gaze_x), y - 1
        cv.line([(ex, ey - (o > 0.3)), (ex, ey)])
        if o < 0.15:
            cv.line([(ex - 1, ey), (ex + 1, ey)])
    _mini_mouth(cv, x, y + 2, 2, f)
    if r.chance("glint"):
        cv.art(x + s * (n - 2) - 1, y - n - 1 + (y < n + 3), " #\n###\n #", clear=1)
    _put(cv, x, min(y + n + 5, 29), FIST, s, clear=0)


@prop("hand_microphone", wants=BESIDE)
def _mic(cv, f, r):
    s = _side(f, r)
    mx, my = f.at(15.5 + 6 * s, 24)
    n = r.pick("size", (3.4, 4, 4.5))
    x, y = mx + 2 * s, min(my, 24)
    end = (x + 8 * s, y + 9)
    grip = [(x + s, y + 4), (x + 4 * s, y + 1), (end[0] + s, end[1] - 2), (end[0] - 2 * s, end[1])]
    cv.line([(x + 2 * s, y + 2), end], ink=0, thick=3)
    cv.poly(grip, fill=int(r.chance("dark", 0.6)))
    cv.oval(x, y, n + 1, n + 1, edge=0)
    cv.oval(x, y, n, n)
    head = cv.ellipse_mask(x, y, n - 0.8, n - 0.8)
    if r.chance("mesh", 0.7):
        cv.shade(head, 0.5)
    else:
        cv.px[head & (cv._ys < y)] = 1
    _put(cv, x + 8 * s, y + 8, FIST, s, clear=0)
    for i in range(r.whole("notes", 0, 2)):
        up = (r.beat + i / 2) % 1
        nx = min(max(f.cx + s * (f.rx + 3 + (i % 2)), 3), 28)
        _put(cv, nx, my - 9 - 7 * up, " ###\n #.#\n #.#\n##.#\n##", clear=1)


@prop(
    "megaphone", replaces=("extras",), wants={**BESIDE, "head_h": (0.0, 0.6), "tilt": (-0.3, 0.3)}
)
def _megaphone(cv, f, r):
    s = _side(f, r)
    mx, my = f.at(15.5 + 2 * s, 23)
    long = min(r.whole("long", 13, 16), (29 - mx) if s > 0 else mx - 2)
    wide = r.whole("wide", 5, 7)
    lift = r.whole("lift", 0, 3)
    ex, ey = mx + s * long, my - lift
    ey = min(max(ey, wide + 1), 30 - wide)
    cv.poly([(mx - s, my - 4), (ex + s, ey - wide - 3), (ex + s, ey + wide + 3), (mx - s, my + 4)],
            edge=0)  # fmt: skip
    cone = [(mx + 2 * s, my - 1), (ex, ey - wide), (ex, ey + wide), (mx + 2 * s, my + 2)]
    style = r.pick("paint", ("plain", "dark", "band"))
    cv.line([(mx + 6 * s, my + 2), (mx + 6 * s, my + 6), (mx + 9 * s, my + 6)], thick=2)
    cv.poly(cone, fill=int(style == "dark"))
    if style == "band":
        xs, _ = _grid(cv)
        m = np.zeros((32, 32), bool)
        k = (xs - mx) * s
        m |= (k > long * 0.45) & (k < long * 0.7)
        cv.px[m & (np.abs(_grid(cv)[1] - (my - lift * k / long)) < 1.2 + wide * k / long)] = 1
    cv.box(mx, my - 2, mx + s, my + 3, fill=1)
    cv.oval(ex, ey, 1.6, wide + 0.4)
    loud = f.open > 0.15 or r.chance("shout", 0.4)
    if loud:
        for i in range(1 + int(2.99 * r.beat)):
            k = 3 + 2 * i
            for d in (-1, 0, 1):
                x, y = ex + s * k, ey + d * (wide + k * 0.4)
                cv.line([(x, y), (x + s, y + d)])


@prop("birthday_cake", replaces=("extras",), wants={**ABOVE, "turn_y": (-1.0, -0.6)})
def _cake(cv, f, r):
    half, tall = r.whole("half", 8, 11), r.whole("tall", 5, 6)
    x, top = round(min(max(f.cx, half + 2), 29 - half)), 30 - tall
    xs, ys = _grid(cv)
    n = r.whole("candles", 1, 3)
    step = min(r.whole("gap", 5, 7), (2 * half - 3) // max(n - 1, 1))
    x0 = x - step * (n - 1) / 2
    cv.box(x - half - 1, top - 1, x + half + 1, 31, edge=0)
    for i in range(n):
        cx = round(x0 + step * i)
        cv.box(cx - 2, top - 7, cx + 2, top, edge=0)
        cv.line([(cx, top - 2), (cx, top)])
        lean = round(math.sin(2 * math.pi * (r.beat + i / 3)))
        cv.art(cx - 1, top - 5, "###\n #")
        cv.set(cx + lean, top - 6)
    cv.box(x - half, top, x + half, 30)
    icing = r.pick("icing", ("drip", "smooth", "zigzag"))
    wave = np.sin((xs - x) * r.pick("drips", (0.8, 1.0, 1.3)) + r.real("shift", 0, 6))
    drop = {"drip": 1.5 + wave * 1.4, "zigzag": np.abs((xs - x) % 4 - 2), "smooth": 1}[icing]
    cv.px[(np.abs(xs - x) <= half) & (ys > top) & (ys <= top + drop)] = 1
    if r.chance("layer", 0.6):
        cv.px[(np.abs(xs - x) < half) & (ys == 28) & ((xs - x) % r.whole("dots", 2, 3) == 0)] = 1
    cv.line([(x - half - 2, 30), (x + half + 2, 30)])


@prop("bunch_of_flowers", wants={**BESIDE, "at_y": (-1.0, 0.0)})
def _bunch(cv, f, r):
    s = _side(f, r)
    x = round(min(max(f.cx + s * (f.rx + 1), 8), 23))
    y = 23 + r.whole("low", 0, 1)
    dark = r.chance("dark")
    cv.poly([(x - 7, y - 2), (x + 7, y - 2), (x + 2, 33), (x - 2, 33)], edge=0)
    cv.oval(x, y - 3, 8, 5.5, edge=0)
    cv.poly([(x - 6, y), (x + 6, y), (x + 1, 32), (x - 1, 32)], fill=int(dark))
    heads = [(-5, -3), (5, -3), (0, -6)] + ([(0, -1)] if r.chance("fourth") else [])
    same = r.chance("same", 0.4)
    for i, (dx, dy) in enumerate(heads):
        cv.line([(x + dx, y + dy), (x, y + 3)], ink=1)
        kind = r.pick("kind" if same else f"kind{i}", tuple(POSIES))
        bob = round(r.wave(0.6)) if i == 2 else 0
        _put(cv, x + dx, y + dy + bob, POSIES[kind], clear=1)
    _put(cv, x, 29, FIST, s, clear=0)


@prop("teacup_and_pinkie", wants={**BESIDE, "tilt": (-0.4, 0.4)})
def _teacup(cv, f, r):
    s = _side(f, r)
    y = f.at(0, 24)[1] + round(r.wave(0.7))
    cup = "#########\n#.......#\n#.......#\n#.......#\n#.......#\n #.....#\n  #####"
    x0, y0, a = _put(cv, min(max(f.cx + s * (f.rx - 3), 11), 20), y, cup, s)
    xs, ys = _grid(cv)
    body = _inside(cv, (x0, y0, a))
    style = r.pick("china", ("dots", "dark", "rim", "sprig"))
    if style == "dots":
        cv.px[body & (xs % 3 == x0 % 3) & (ys % 2 == y0 % 2)] = 1
    elif style == "dark":
        cv.px[body & (ys > y0 + 1)] = 1
    elif style == "rim":
        cv.px[body & (ys == y0 + 2)] = 1
    else:
        cv.art(x0 + 3, y0 + 2, " #\n###\n #")
    hand = "      #\n     ##\n    ##\n #####\n#....#\n###..#\n#....#\n###..#\n ####"
    x = x0 + (11 if s > 0 else -3)
    _put(cv, x, y0 + 1, hand, s)
    if r.chance("saucer", 0.6):
        low = y0 + 9 + r.whole("gap", 0, 1)
        mid = x0 + 4
        cv.box(mid - 7, low - 1, mid + 7, low + 2, edge=0)
        cv.line([(mid - 6, low), (mid + 6, low)])
        cv.line([(mid - 4, low + 1), (mid + 4, low + 1)])
    for i in range(r.whole("wisps", 0, 2)):
        _wisp(cv, x0 + 2 + 3 * i, y0 - 2, r.whole("steam", 3, 4), r, i / 2)


@prop("swinging_pocket_watch", wants=BESIDE)
def _pocket_watch(cv, f, r):
    s = _side(f, r)
    px = round(min(max(f.cx + s * (f.rx + 2), 4), 27))
    py, long = r.whole("top", 4, 7), r.whole("chain", 12, 15)
    t = math.radians(r.wave(r.pick("arc", (12, 20, 26))))
    n = r.pick("size", (4.5, 5, 5.5))
    x, y = px - s * 2 + long * math.sin(t), py + long * math.cos(t)
    x = min(max(x, n + 1), 30 - n)
    x, y = round(x), round(min(y, 30 - n))
    cv.line([(px, py), (x, y - n)], ink=0, thick=3)
    for i in range(12):
        if i % 4 != 3:
            cv.set(round(px + (x - px) * i / 11), round(py + (y - n - py) * i / 11))
    cv.disc(x, y - n - 1, 2, ink=0)
    cv.oval(x, y - n - 0.6, 1.4, 1.4)
    cv.oval(x, y, n + 1, n + 1, edge=0)
    cv.oval(x, y, n, n, fill=int(r.chance("rim")))
    cv.oval(x, y, n - 1, n - 1, edge=0)
    a = math.radians(90 * r.whole("hour", 0, 3))
    b = math.radians(r.pick("minute", (-90, -45, 0, 135)))
    cv.line([(x, y), (x + 1.6 * math.cos(a), y + 1.6 * math.sin(a))])
    cv.line([(x, y), (x + (n - 2) * math.cos(b), y + (n - 2) * math.sin(b))])
    _put(cv, px, py - 1, FIST, s)


KEYS = (
    "  ###\n #...#\n#.....#\n#.....#\n #...#\n  ###\n   #\n   #\n   #\n   #\n   ###\n   # #\n   ###",
    "#######\n#.....#\n#.###.#\n#.....#\n#######\n  ###\n   #\n   #\n   #\n   #\n   ####\n   # #\n   ####",
    " #####\n#######\n##...##\n##...##\n#######\n #####\n  ###\n  ##\n  ###\n  ##\n  ###\n  ##\n   #",
)  # fmt: skip


@prop("old_key", wants=BESIDE)
def _key(cv, f, r):
    s = _side(f, r)
    x = f.cx + s * (f.rx + 3) + round(r.wave(1))
    y = f.at(0, 21)[1] + r.whole("low", -2, 3)
    x0, y0, _ = _put(cv, x, y, r.pick("kind", KEYS), s, clear=1)
    mid = x0 + 3
    if r.chance("tag", 0.4):
        cv.line([(mid, y0), (mid - 2 * s, y0 - 3)])
        _put(cv, mid - 2 * s, y0 - 5, "#####\n#.#.#\n#...#\n#####", clear=0)
    else:
        cv.line([(mid, y0), (mid, y0 - 2)])
        _put(cv, mid, y0 - 4, FIST, s)
    if r.beat < 0.5 and r.chance("glint", 0.7):
        n = 1 + int(4 * r.beat)
        gx, gy = mid + s * 4, y0 + 8
        cv.line([(gx - n, gy), (gx + n, gy)])
        cv.line([(gx, gy - n), (gx, gy + n)])


BUBBLES = (
    " #\n#.#\n #",
    " ##\n#..#\n#..#\n ##",
    "  ##\n #..#\n#.#..#\n#....#\n #..#\n  ##",
    "  ###\n #...#\n#.#...#\n#.....#\n#.....#\n #...#\n  ###",
)


@prop("blowing_bubbles", replaces=("mouth", "extras"), wants={**BESIDE, "at_y": (0.0, 1.0)})
def _bubbles(cv, f, r):
    s = _side(f, r)
    mx, my = f.at(15.5 + 3 * s, 23)
    cv.oval(mx - s, my, 1.4, 1.5 + (f.open > 0.4), fill=1 if f.open > 0.2 else 0)
    x = min(max(mx + 6 * s, 3), 28)
    cv.line([(x, my + 3), (x + 2 * s, 31)], ink=0, thick=3)
    cv.line([(x, my + 3), (x + 2 * s, 31)])
    _put(
        cv,
        x,
        my,
        r.pick("ring", (" ###\n#...#\n#...#\n#...#\n ###", " # #\n#.#.#\n#...#\n #.#\n  #")),
    )
    n = r.whole("many", 2, 3)
    for i in range(n):
        up = (r.beat + i / n) % 1
        art = BUBBLES[min(int(up * 6), r.whole(f"size{i}", 1, 3))]
        bx = x + s * r.real(f"way{i}", 0, 4) + 1.2 * math.sin(6 * up + i)
        _put(cv, bx, my - 5 - up * (my - 1), art, clear=1)


@prop("mask_on_a_stick", replaces=("eyes", "brows", "glasses"), wants={"head_w": (0.1, 0.8)})
def _mask(cv, f, r):
    s = r.side()
    (xl, yl), (xr, yr) = f.at(10.5, 13), f.at(20.5, 13)
    ex, ey = (xr, yr) if s > 0 else (xl, yl)
    hold = [(ex + s * 6, ey + 1), (ex + s * 7, 28)]
    cv.line(hold, ink=0, thick=3)
    cv.line(hold)
    tone = r.pick("cloth", ("dark", "sequins", "outline"))
    m = np.zeros((32, 32), bool)
    for x, y, k in ((xl, yl, -1), (xr, yr, 1)):
        m |= cv.ellipse_mask(x, y, 6, 4.6)
        if r.chance("cat"):
            m |= cv.ellipse_mask(x + k * 4, y - 3, 2.4, 3)
    grown = np.pad(m, 1)
    cv.px[grown[1:-1, 1:-1] | grown[:-2, 1:-1] | grown[2:, 1:-1]] = 0
    cv.shape(m, fill=int(tone != "outline"))
    if tone == "sequins":
        cv.px[m & (cv._xs.astype(int) % 3 == 0) & (cv._ys.astype(int) % 3 == 0)] = 0
    for x, y, o in ((xl, yl, f.open_l), (xr, yr, f.open_r)):
        h = 0.5 + 2.6 * o
        cv.oval(x, y, 4.2, h + 0.8, edge=0)
        if o > 0.2:
            cv.px[
                cv.ellipse_mask(x + 1.4 * f.gaze_x, y, 1.5, 1.5) & cv.ellipse_mask(x, y, 3, h)
            ] = 1
    if r.chance("plume"):
        for i in range(3):
            cv.line(
                [
                    (ex + s * 3, ey - 4),
                    (ex + s * (3 + i), ey - 7),
                    (ex + s * (1 + 3 * i), ey - 9 + i),
                ]
            )
    _put(cv, ex + s * 7, 27, FIST, s)


@prop("little_sign", replaces=("extras",), wants={**BESIDE, "at_y": (-1.0, 0.6)})
def _sign(cv, f, r):
    s = _side(f, r)
    shape = r.pick("board", ("box", "round", "box", "diamond"))
    n = 6
    x = round(min(max(f.cx + s * (f.rx + 3), 7), 24))
    y = f.at(0, 23)[1] + round(r.wave(1)) - r.whole("lift", 0, 5)
    y = min(max(y, 8), 22)
    cv.box(x - 2, y, x + 2, 31, edge=0)
    cv.box(x - 1, y, x + 1, 31)
    dark = r.chance("dark", 0.45)
    if shape == "box":
        cv.box(x - n - 1, y - n, x + n + 1, y + n, edge=0)
        cv.box(x - n, y - n + 1, x + n, y + n - 1, fill=int(dark))
    elif shape == "round":
        cv.oval(x, y, n + 1.4, n + 1.4, edge=0)
        cv.oval(x, y, n + 0.4, n + 0.4, fill=int(dark))
    else:
        k = n + 1
        cv.poly([(x, y - k - 1), (x + k + 1, y), (x, y + k + 1), (x - k - 1, y)], edge=0)
        cv.poly([(x, y - k), (x + k, y), (x, y + k), (x - k, y)], fill=int(dark))
    art = EMBLEMS[r.pick("emblem", tuple(EMBLEMS))]
    if dark:
        art = art.replace(".", " ").replace("#", ".")
    _put(cv, x, y, art, clear=0)
    _put(cv, x, 28, FIST, s, clear=0)
