"""
A face as seven groups of knobs and choices, and the function that draws it.

    head   outline, nose, ears           mouth  style and shape
    pose   where the head is and faces   wear   hair, hats, glasses
    eyes   style, lids, gaze             extra  tears, blush, symbols, hands
    brows  style, height, slope

A *knob* is a number, and halfway between two values is a real face. A *choice*
picks one of several drawings and has no halfway. The groups matter as much as
the knobs: because each is drawn on its own, this file can say what face A looks
like with face B's mouth, and that is what teaches the tokenizer to keep parts
in separate codes.

Each knob is drawn at a few steps, about one pixel apart. Without that, two
faces nobody could tell apart differ in hundreds of pixels -- a head a third of a
pixel wider is a new outline all the way round -- and a tokenizer spends its codes
on the difference. The knob itself stays continuous, so a move still eases.

The head, eyes, brows and mouth follow `face32.parts`, so the 93 keyframes are
points in this space, give or take those steps.

Moving parts are placed on whole pixels. A shape drawn at a fractional position
changes form as it travels, which at this size reads as a wobble.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from bitmap_face.face32 import SIZE
from bitmap_face.face32.canvas import Canvas
from bitmap_face.face32.parts import EYE_DX, EYE_Y, HEAD_R, MOUTH_Y, C, FaceParams, _boundary

GROUPS = ("head", "pose", "eyes", "brows", "mouth", "wear", "extra")

# (group, name, low, high, default, steps)
KNOBS: tuple[tuple[str, str, float, float, float, int], ...] = (
    ("head", "head_w", 0.0, 1.0, 1.0, 5),  # 11 .. 15.2 pixels from centre to side
    ("head", "head_h", 0.0, 1.0, 1.0, 5),
    ("head", "square", 0.0, 1.0, 0.0, 3),  # circle .. rounded box
    ("head", "jaw", -1.0, 1.0, 0.0, 3),  # narrow chin .. heavy jaw
    ("pose", "at_x", -1.0, 1.0, 0.0, 5),  # position, as a share of the room left on the canvas
    ("pose", "at_y", -1.0, 1.0, 0.0, 5),
    ("pose", "turn_x", -1.0, 1.0, 0.0, 7),  # features slide across the head: a turn, a nod
    ("pose", "turn_y", -1.0, 1.0, 0.0, 7),
    ("pose", "tilt", -1.0, 1.0, 0.0, 7),
    ("eyes", "open_l", 0.0, 1.0, 0.7, 8),
    ("eyes", "open_r", 0.0, 1.0, 0.7, 8),
    ("eyes", "eye_size", 0.0, 1.0, 0.3, 4),
    ("eyes", "pupil", 0.0, 1.0, 0.5, 3),
    ("eyes", "gaze_x", -1.0, 1.0, 0.0, 5),
    ("eyes", "gaze_y", -1.0, 1.0, 0.0, 5),
    ("eyes", "closed_curve", -1.0, 1.0, 0.0, 5),
    ("eyes", "lid_top", 0.0, 1.0, 0.0, 5),
    ("eyes", "lid_tilt", -1.0, 1.0, 0.0, 5),
    ("eyes", "lid_bottom", 0.0, 1.0, 0.0, 3),
    ("brows", "raise_l", -1.0, 1.0, 0.0, 5),
    ("brows", "raise_r", -1.0, 1.0, 0.0, 5),
    ("brows", "tilt_l", -1.0, 1.0, 0.0, 5),
    ("brows", "tilt_r", -1.0, 1.0, 0.0, 5),
    ("brows", "brow_curve", -1.0, 1.0, 0.2, 5),
    ("mouth", "curve", -1.0, 1.0, 0.0, 7),
    ("mouth", "open", 0.0, 1.0, 0.0, 7),
    ("mouth", "width", 0.0, 1.0, 0.5, 7),
    ("mouth", "skew", -1.0, 1.0, 0.0, 5),
    ("mouth", "slide", -1.0, 1.0, 0.0, 3),
    ("wear", "wear_size", 0.0, 1.0, 0.5, 3),
    ("wear", "wear_side", -1.0, 1.0, 0.0, 5),
    ("extra", "tears", 0.0, 1.0, 0.0, 4),
    ("extra", "sweat", 0.0, 1.0, 0.0, 2),
    ("extra", "blush", 0.0, 1.0, 0.0, 2),
    ("extra", "float", 0.0, 1.0, 0.0, 4),  # how far the symbol or hand has bobbed
)

# (group, name, options); the first option is the default
CHOICES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("head", "nose", ("none", "dot", "hook", "wedge", "round")),
    ("head", "ears", ("none", "small", "big")),
    (
        "eyes",
        "eye_style",
        ("solid", "outlined", "shiny", "dot", "ring", "lashes", "star", "heart", "cross",
         "squeeze", "spiral", "shades"),
    ),
    ("brows", "brow_style", ("thin", "thick", "none", "short")),
    (
        "mouth",
        "mouth_style",
        ("line", "bold", "teeth", "tongue", "wave", "zigzag", "grid", "cat", "kiss", "fangs",
         "lick", "moustache"),
    ),
    (
        "wear",
        "hat",
        ("none", "fringe", "bangs", "bob", "curls", "spikes", "tuft", "cap", "beanie", "tophat",
         "cone", "crown", "bow", "catears", "antenna", "halo", "horns", "headphones"),
    ),
    ("wear", "glasses", ("none", "round", "square", "half")),
    (
        "extra",
        "symbol",
        ("none", "question", "exclaim", "note", "sleep", "love", "bulb", "sparkle", "dots",
         "anger", "wave_hand", "thumb", "chin_hand"),
    ),
    ("extra", "side", ("right", "left")),
)  # fmt: skip

KNOB_NAMES = tuple(k[1] for k in KNOBS)
CHOICE_NAMES = tuple(c[1] for c in CHOICES)
OPTIONS = {c[1]: c[2] for c in CHOICES}
LOW = np.array([k[2] for k in KNOBS], np.float32)
HIGH = np.array([k[3] for k in KNOBS], np.float32)
DEFAULT = np.array([k[4] for k in KNOBS], np.float32)
STEPS = np.array([k[5] for k in KNOBS], np.float32)
KNOB_GROUP = np.array([GROUPS.index(k[0]) for k in KNOBS])
CHOICE_GROUP = np.array([GROUPS.index(c[0]) for c in CHOICES])
_KI = {n: i for i, n in enumerate(KNOB_NAMES)}
_CI = {n: i for i, n in enumerate(CHOICE_NAMES)}


@dataclass(frozen=True)
class Face:
    knobs: np.ndarray  # (len(KNOBS),) float32
    choices: np.ndarray  # (len(CHOICES),) int64

    def __getitem__(self, name: str) -> float | str:
        if name in _KI:
            return float(self.knobs[_KI[name]])
        return OPTIONS[name][self.choices[_CI[name]]]

    def with_(self, **kw: float | str) -> Face:
        k, c = self.knobs.copy(), self.choices.copy()
        for name, v in kw.items():
            if name in _KI:
                k[_KI[name]] = v
            else:
                c[_CI[name]] = OPTIONS[name].index(v)
        return Face(np.clip(k, LOW, HIGH), c)

    def lerp(self, other: Face, t: float) -> Face:
        """Knobs move in a straight line; choices change hands halfway."""
        k = self.knobs + (other.knobs - self.knobs) * t
        return Face(k.astype(np.float32), (self if t < 0.5 else other).choices)

    def take(self, other: Face, groups) -> Face:
        """This face with some groups replaced by another face's."""
        ids = [GROUPS.index(g) if isinstance(g, str) else int(g) for g in groups]
        return Face(
            np.where(np.isin(KNOB_GROUP, ids), other.knobs, self.knobs),
            np.where(np.isin(CHOICE_GROUP, ids), other.choices, self.choices),
        )


BASE = Face(DEFAULT.copy(), np.zeros(len(CHOICES), np.int64))


def from_params(p: FaceParams) -> Face:
    """A `face32` face as a point in this space."""
    mouth = "line"
    if p.mouth_open >= 0.15:
        mouth = "teeth" if p.teeth >= 0.5 else "tongue" if p.tongue >= 0.5 else "line"
    elif p.mouth_weight >= 0.5:
        mouth = "bold"
    return BASE.with_(
        open_l=p.eye_open_l, open_r=p.eye_open_r, eye_size=p.eye_size, pupil=p.pupil,
        gaze_x=p.gaze_x, gaze_y=p.gaze_y, closed_curve=p.closed_curve, lid_top=p.lid_top,
        lid_tilt=p.lid_tilt, lid_bottom=p.lid_bottom,
        eye_style="outlined" if p.eye_style >= 0.5 else "solid",
        raise_l=p.brow_raise_l, raise_r=p.brow_raise_r, tilt_l=p.brow_tilt, tilt_r=p.brow_tilt,
        brow_curve=p.brow_curve, brow_style="thick" if p.brow_weight >= 0.5 else "thin",
        curve=p.mouth_curve, open=p.mouth_open, width=p.mouth_width, skew=p.mouth_skew,
        mouth_style=mouth, tears=p.tears, sweat=p.sweat, blush=p.blush,
    )  # fmt: skip


# -- drawings by hand -------------------------------------------------------------
# '#' is ink, '.' is paper, a space leaves what is underneath alone.


def _art(text: str) -> np.ndarray:
    rows = text.strip("\n").split("\n")
    w = max(map(len, rows))
    lut = {"#": 1, ".": 0, " ": -1}
    return np.array([[lut[c] for c in r.ljust(w)] for r in rows], np.int8)


EYE_ART = {
    "star": (_art("  #\n #.#\n#...#\n #.#\n  #"), _art("   #\n  ###\n#######\n ##### \n  ###\n ## ##\n #   #")),
    "heart": (_art("## ##\n#####\n#####\n ###\n  #"), _art(" #   #\n### ###\n#######\n#######\n #####\n  ###\n   #")),
    "cross": (_art("#  #\n ## \n ## \n#  #"), _art("#    #\n #  # \n  ##  \n  ##  \n #  # \n#    #")),
    "spiral": (_art(" ### \n#   #\n# # #\n# ## \n#    \n ### "), _art("  ####\n #    #\n#  ##  #\n# #  # #\n# # ## #\n# #    #\n #  ###\n  #")),
}  # fmt: skip
SQUEEZE = (_art("#\n ##\n   #\n ##\n#"), _art("##\n  ##\n    ##\n  ##\n##"))

SYMBOL_ART = {
    "question": _art(" ####\n##  ##\n    ##\n   ##\n  ##\n\n  ##\n  ##"),
    "exclaim": _art("##\n##\n##\n##\n##\n\n##\n##"),
    "note": _art("  ####\n  #  #\n  #  #\n  #  #\n### ##\n### ##"),
    "sleep": _art("  #####\n     #\n    #\n   #\n  #####\n###\n #\n###"),
    "love": _art(" ## ##\n#..#..#\n#.....#\n #...#\n  #.#\n   #"),
    "bulb": _art("  ###\n #...#\n#.....#\n#.#.#.#\n#..#..#\n #.#.#\n  ###\n  ###"),
    "sparkle": _art("   #\n   #\n  #.#\n##...##\n  #.#\n   #\n   #"),
    "dots": _art("## ## ##\n## ## ##"),
    "anger": _art(" # #\n # #\n##  ##\n\n##  ##\n # #\n # #"),
}
HAND_ART = {
    "wave_hand": _art(" # # #\n#.#.#.#\n#.#.#.#\n#.....###\n#.....#.#\n#......#\n #....#\n  ####"),
    "thumb": _art("   ##\n  #.#\n  #.#\n ##.####\n#......#\n#...####\n#......#\n #######"),
    "chin_hand": _art(" #########\n#.........#\n#....#####\n#....#\n#....#\n #...#"),
}


def _stamp(cv: Canvas, x: int, y: int, art: np.ndarray, flip: bool = False) -> None:
    if flip:
        art = art[:, ::-1]
    h, w = art.shape
    y0, y1, x0, x1 = max(y, 0), min(y + h, SIZE), max(x, 0), min(x + w, SIZE)
    if y0 >= y1 or x0 >= x1:
        return
    a = art[y0 - y : y1 - y, x0 - x : x1 - x]
    view = cv.px[y0:y1, x0:x1]
    view[a >= 0] = a[a >= 0]


def _clear_behind(cv: Canvas, x: int, y: int, art: np.ndarray, flip: bool) -> None:
    """Paper under a stamp and one pixel around its ink, so it never tangles with the head."""
    a = art[:, ::-1] if flip else art
    ink = np.pad(a >= 0, 2)
    grown = ink.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(ink, dy, 0), dx, 1)
    _stamp(cv, x - 2, y - 2, np.where(grown, 0, -1).astype(np.int8))


def _solid(cv: Canvas, mask: np.ndarray, ink: bool) -> None:
    """A shape in front of whatever is there: filled, or paper with an outline."""
    cv.px[mask] = 1 if ink else 0
    if not ink:
        cv.px[_boundary(mask)] = 1


# -- the groups --------------------------------------------------------------------


def _layout(f: SimpleNamespace) -> SimpleNamespace:
    """Where everything goes: the head's box, and the shift each feature takes with it."""
    rx, ry = 11 + (HEAD_R - 11) * f.head_w, 11 + (HEAD_R - 11) * f.head_h
    cx = C + round(f.at_x * (C - rx))
    cy = C + round(f.at_y * (C - ry))
    sx, sy = rx / HEAD_R, ry / HEAD_R
    fx, fy = cx + f.turn_x * 3.2 * sx, cy + f.turn_y * 3.0 * sy
    angle = f.tilt * 0.32
    ca, sa = math.cos(angle), math.sin(angle)

    def place(x: float, y: float) -> tuple[float, float]:
        """A home position on the default head -> a whole-pixel move of it on this one."""
        u, v = (x - C) * sx * (1 - 0.12 * abs(f.turn_x)), (y - C) * sy
        return (
            x + round(fx + u * ca - v * sa - x),
            y + round(fy + u * sa + v * ca - y),
        )

    return SimpleNamespace(rx=rx, ry=ry, cx=cx, cy=cy, sx=sx, sy=sy, fx=fx, place=place, slope=sa)


def _head(cv: Canvas, f, at) -> np.ndarray:
    n = 2.0 + 3.5 * f.square
    v = (cv._ys - at.cy) / at.ry
    wide = at.rx * np.clip(1 + 0.24 * f.jaw * np.clip(v, -1, 1), 0.5, 1.0)
    mask = np.abs((cv._xs - at.cx) / wide) ** n + np.abs(v) ** n <= 1.0
    if f.ears != "none":
        r = 2.6 if f.ears == "small" else 3.8
        for side in (-1, 1):
            ear = cv.ellipse_mask(at.cx + side * (at.rx - 0.4), at.cy, r, r * 1.25)
            _solid(cv, ear & ~mask, False)
    _solid(cv, mask, False)
    return mask


def _nose(cv: Canvas, f, at) -> None:
    if f.nose == "none":
        return
    x, y = at.place(C, 18.0)
    x, y = round(x + 0.01), round(y)
    if f.nose == "dot":
        _stamp(cv, x - 1, y, _art("##"))
    elif f.nose == "hook":
        _stamp(cv, x - 1, y - 3, _art(" #\n #\n  #\n##"))
    elif f.nose == "wedge":
        _stamp(cv, x - 2, y - 2, _art("  #\n #.#\n#####"))
    else:
        _stamp(cv, x - 2, y - 2, _art(" ## \n#..#\n#..#\n ## "))


def _shut(cv: Canvas, f, cx: float, cy: float, rx: float, slope: float) -> None:
    ts = np.linspace(-1, 1, 25)
    pts = [
        (cx + t * rx, cy + 0.6 - f.closed_curve * 1.8 * (1 - t * t) + t * rx * slope) for t in ts
    ]
    cv.stroke(pts)


def _eyes(cv: Canvas, f, at) -> None:
    style = f.eye_style
    if style == "shades":
        lens = _art("###########\n##.########\n#.#########\n #########\n  #######")
        xl, y = at.place(C - EYE_DX, EYE_Y)
        xr, yr = at.place(C + EYE_DX, EYE_Y)
        _stamp(cv, round(xl - 5), round(y) - 2, lens)
        _stamp(cv, round(xr - 5), round(yr) - 2, lens)
        cv.stroke([(xl, y - 2), (xr, yr - 2)])
        return
    for side in (-1, 1):
        cx, cy = at.place(C + side * EYE_DX, EYE_Y)
        opened = f.open_l if side < 0 else f.open_r
        rx = 2.0 + 1.6 * f.eye_size
        full = 2.2 + 2.4 * f.eye_size
        ry = full * opened
        if style == "squeeze" and opened >= 0.3:
            art = SQUEEZE[int(f.eye_size >= 0.5)]
            _stamp(cv, round(cx - art.shape[1] / 2 + 0.5), round(cy) - 2, art, flip=side > 0)
            continue
        if ry < 0.9 or (style in EYE_ART and opened < 0.35):
            _shut(cv, f, cx, cy, max(rx, 2.6), at.slope)
            continue
        if style in EYE_ART:
            art = EYE_ART[style][int(f.eye_size >= 0.5)]
            h, w = art.shape
            _stamp(cv, round(cx - w / 2 + 0.5), round(cy - h / 2 + 0.5), art, flip=side > 0)
            continue
        if style == "dot":
            r = 0.8 + 0.8 * f.eye_size
            m = cv.ellipse_mask(
                cx + f.gaze_x * 1.8, cy + f.gaze_y * 1.4, r, r * (0.6 + 0.6 * opened)
            )
            cv.fill(m)
            continue
        paper = style in ("outlined", "ring", "lashes") and ry >= (
            2.6 if style == "outlined" else 1.8
        )
        ex = cx if paper else cx + f.gaze_x * 1.2
        ey = cy if paper else cy + f.gaze_y * 0.8
        u = (cv._xs - ex) / rx
        inner = np.clip(u * -side, -1, 1)
        top = ey - ry + f.lid_top * 1.3 * ry + f.lid_tilt * 0.9 * ry * inner
        low = ey + ry - f.lid_bottom * ry * (0.3 + 0.9 * (1 - np.clip(u, -1, 1) ** 2))
        m = (u**2 + ((cv._ys - ey) / ry) ** 2 <= 1.0) & (cv._ys >= top) & (cv._ys <= low)
        if not m.any():
            cv.stroke([(cx - rx, cy), (cx + rx, cy)])
            continue
        if style == "lashes" and opened >= 0.4:
            for k, (dx, dy) in enumerate(((0.75, 1.0), (1.35, 0.55))):
                x0, y0 = cx + side * dx * rx, cy - dy * ry
                cv.stroke([(x0, y0), (x0 + side * (1 + k), y0 - 2 + k)])
        if not paper:
            cv.fill(m)
            if style == "shiny" and ry >= 1.6:
                hx, hy = round(ex - rx * 0.3 - 0.01), round(ey - ry * 0.4)
                cv.set(hx, hy, 0)
                if f.eye_size >= 0.5:
                    cv.set(hx + 1, hy, 0)
                    cv.set(hx, hy + 1, 0)
            continue
        _solid(cv, m, False)
        if style == "ring":
            continue
        pr = 0.7 + 1.3 * f.pupil
        pup = cv.ellipse_mask(
            cx + f.gaze_x * (rx - pr) * 0.9, cy + f.gaze_y * (ry - pr) * 0.8, pr, pr * 1.1
        )
        if not (pup & m).any():
            pup = cv.ellipse_mask(cx, cy, 0.8, 0.8)
        cv.fill(pup & m)


def _brows(cv: Canvas, f, at) -> None:
    if f.brow_style == "none":
        return
    full = 2.2 + 2.4 * f.eye_size
    half = (3.0 + 0.6 * f.eye_size) * (0.6 if f.brow_style == "short" else 1.0)
    for side in (-1, 1):
        cx, ey = at.place(C + side * EYE_DX, EYE_Y)
        raise_, tilt = (f.raise_l, f.tilt_l) if side < 0 else (f.raise_r, f.tilt_r)
        base = ey - full - 2.6 - 2.2 * raise_
        pts = []
        for t in np.linspace(-1, 1, 17):
            dx = -side * t * half
            y = base + tilt * 1.6 * t - f.brow_curve * 1.2 * (1 - t * t) + dx * at.slope
            pts.append((cx + dx, y))
        cv.stroke(pts, thick=1 if f.brow_style == "thin" else 2)


def _mouth(cv: Canvas, f, at) -> None:
    style = f.mouth_style
    cx, cy = at.place(C, MOUTH_Y)
    cx += round(f.slide * 3)
    hw = (2.2 + 5.0 * f.width) * (0.75 + 0.25 * at.sx if at.sx < 1 else 1)
    slope = at.slope * 0.8
    ts = np.linspace(-1, 1, 33)

    def centre(t):
        return cy + f.curve * 2.6 * ((1 - t * t) - 0.5) - f.skew * 1.6 * t + t * hw * slope

    if style == "wave":
        amp, w = 0.8 + 1.2 * f.open, max(hw, 4)
        cv.stroke([(cx + t * w, centre(t) + amp * math.sin(t * math.pi * 2)) for t in ts])
        return
    if style == "zigzag":
        w = max(hw, 4)
        amp = 1.0 + 1.0 * f.open
        pts = [(cx - w + 2 * w * i / 6, centre(-1 + i / 3) + amp * (-1) ** i) for i in range(7)]
        cv.stroke(pts)
        return
    if style == "cat":
        w = max(3.0, hw * 0.75)
        for s in (-1, 1):
            cv.stroke([(cx + s * w * (0.5 - 0.5 * t), centre(0) + 1.6 * (1 - t * t)) for t in ts])
        if f.open >= 0.3:
            m = cv.ellipse_mask(cx, cy + 2.5 + f.open, 1.6, 1 + 1.8 * f.open) & (cv._ys >= cy + 1)
            _solid(cv, m, False)
        return
    if style == "kiss":
        _stamp(cv, round(cx - 1.5), round(cy) - 2, _art("##\n  #\n##\n  #\n##"))
        return
    if style == "moustache":
        m = np.zeros_like(cv.px, bool)
        for s in (-1, 1):
            m |= cv.ellipse_mask(cx + s * 3.2, cy - 2.6, 3.4 + f.width, 1.6)
            m |= cv.ellipse_mask(cx + s * (6 + f.width), cy - 3.6, 1.4, 1.2)
        cv.fill(m)
        cv.stroke([(cx + t * max(hw * 0.6, 2), centre(t * 0.6) + 1.6) for t in ts])
        return
    if style == "grid":
        w, h = max(hw, 4.0), 1.6 + 2.0 * f.open
        m = (np.abs(cv._xs - cx) <= w) & (np.abs(cv._ys - cy) <= h)
        m &= ~((np.abs(cv._xs - cx) > w - 1) & (np.abs(cv._ys - cy) > h - 1))
        _solid(cv, m, False)
        lines = (np.round(cv._xs - cx + 0.5) % 3 == 0) | (np.abs(cv._ys - cy) < 0.5)
        cv.fill(m & lines)
        return
    if style in ("line", "bold", "lick") and f.open < 0.2:
        pts = [(cx + t * hw, centre(t)) for t in ts]
        cv.stroke(pts, thick=2 if style == "bold" else 1)
        if style == "lick":
            x = round(cx + f.skew * hw * 0.4)
            y = round(centre(0.0)) + 1
            _stamp(cv, x - 2, y, _art("#.#.#\n#.#.#\n#...#\n ###"))
        return
    if f.open < 0.2:  # fangs, teeth and tongue all need somewhere to be; shut, they are a line
        cv.stroke([(cx + t * hw, centre(t)) for t in ts])
        if style == "fangs":
            for s in (-1, 1):
                x, y = round(cx + s * hw * 0.55), round(centre(s * 0.55))
                cv.set(x, y + 1)
                cv.set(x, y + 2)
        return

    hw *= 1 - 0.35 * f.open * (1 - f.width)
    depth = 1.5 + 6.0 * f.open
    t = np.clip((cv._xs - cx) / hw, -1, 1)
    bulge = np.clip(1 - t * t, 0, 1) ** 0.7
    up, lo = centre(t) - depth * 0.3 * bulge, centre(t) + depth * 0.7 * bulge
    m = (np.abs((cv._xs - cx) / hw) <= 1.0) & (cv._ys >= up - 0.5) & (cv._ys <= lo + 0.5)
    cv.fill(m)
    edge = _boundary(m)
    if style in ("teeth", "moustache"):
        cv.fill(m & ~edge & (cv._ys <= up + 1.6), 0)
    elif style in ("tongue", "lick"):
        bottom = float(centre(0.0) + depth * 0.7)
        cv.fill(cv.ellipse_mask(cx + f.skew, bottom - 1.0, max(hw * 0.45, 1.4), 1.6) & m & ~edge, 0)
    elif style == "fangs":
        for s in (-1, 1):
            tooth = (np.abs(cv._xs - (cx + s * hw * 0.5)) <= 0.8) & (cv._ys <= up + 2.6)
            cv.fill(m & ~edge & tooth, 0)


def _glasses(cv: Canvas, f, at) -> None:
    if f.glasses == "none":
        return
    ends = []
    for side in (-1, 1):
        cx, cy = at.place(C + side * EYE_DX, EYE_Y)
        dx, dy = np.abs(cv._xs - cx), np.abs(cv._ys - cy)
        if f.glasses == "square":
            m = (dx <= 4.6) & (dy <= 4.2)
        else:
            m = cv.ellipse_mask(cx, cy, 4.9, 4.9)
        rim = _boundary(m)
        if f.glasses == "half":
            rim &= cv._ys >= cy
        cv.fill(rim)
        ends.append((cx, cy))
    (xl, yl), (xr, yr) = ends
    if xr - xl > 10:
        cv.stroke([(xl + 5, yl), (xr - 5, yr)])
    cv.stroke([(xl - 5, yl), (max(xl - 8, at.cx - at.rx + 1), yl - 1)])
    cv.stroke([(xr + 5, yr), (min(xr + 8, at.cx + at.rx - 1), yr - 1)])


def _hat(cv: Canvas, f, at, head: np.ndarray) -> None:
    kind = f.hat
    if kind == "none":
        return
    xs, ys = cv._xs, cv._ys
    cx, top, rx = at.cx, at.cy - at.ry, at.rx
    size, side = f.wear_size, f.wear_side
    sgn = 1 if side >= 0 else -1
    u = (xs - cx) / rx
    deep = top + 2.5 + 4.0 * size  # where hair or a brim ends on the forehead
    if kind == "fringe":
        cv.fill(head & (ys < deep + 4.5 * np.abs(u - side * 0.6) - 0.5))
    elif kind == "bangs":
        cv.fill(head & (ys < deep + 1.0 + 1.2 * np.abs((xs + 100) % 4 - 2) + 2 * u * side))
    elif kind == "bob":
        locks = head & (np.abs(u) > 0.80) & (ys < at.cy + (size - 0.3) * at.ry)
        cv.fill(head & (ys < deep + 3.0 * u * u) | locks)
    elif kind == "curls":
        r = 2.0 + 1.2 * size
        for a in np.linspace(-1.15, 1.15, 7):
            x, y = cx + math.sin(a) * (rx - 1), at.cy - math.cos(a) * (at.ry - 1.5)
            _solid(cv, cv.ellipse_mask(x, max(y, r - 0.5), r, r), False)
    elif kind == "spikes":
        saw = np.abs((xs - cx + side * 2 + 100) % 5 - 2.5) / 2.5
        band = (np.abs(u) < 0.8) & (ys < top + 3.5 + 4 * u * u)
        cv.fill(band & (ys > top + 4 * u * u - (2 + 4 * size) * saw))
    elif kind == "tuft":
        for k in (-1, 0, 1):
            reach = 3 + 3 * size
            pts = [(cx + side * 3 + k * reach * t, top + 1 + reach * (t * t) - (3 * size + 1) * t)
                   for t in np.linspace(0, 1, 9)]  # fmt: skip
            cv.stroke(pts)
    elif kind in ("cap", "beanie"):
        brim = max(deep, 5.0)
        crown = (
            ((xs - cx) / (rx * 0.92)) ** 2 + ((ys - brim) / (brim - max(top - 2, 0) + 0.5)) ** 2
            <= 1
        ) & (ys <= brim)
        _solid(cv, crown, kind == "cap")
        if kind == "cap":
            peak = (
                (ys > brim - 0.5)
                & (ys <= brim + 1.5)
                & ((xs - cx) * sgn > -2)
                & ((xs - cx) * sgn < rx)
            )
            cv.fill(peak)
        else:
            band = (np.abs(xs - cx) <= rx * 0.92) & (ys > brim - 2.5) & (ys <= brim + 0.5)
            _solid(cv, band, False)
            cv.fill(band & ((xs + 100) % 2 == 0))
            _solid(cv, cv.ellipse_mask(cx, max(top - 2, 1.5), 2.2, 2.0), True)
    elif kind == "tophat":
        brim = max(deep, 6.0)
        tall = max(brim - 7 - 3 * size, 0)
        box = (np.abs(xs - cx - side * 2) <= rx * 0.55) & (ys >= tall) & (ys <= brim)
        cv.fill(box)
        cv.fill(box & (ys > brim - 2.5) & (ys <= brim - 1.0) & ~_boundary(box), 0)
        cv.fill((np.abs(xs - cx - side * 2) <= rx * 0.85) & (np.abs(ys - brim) <= 0.6))
    elif kind == "cone":
        brim = max(deep, 7.0)
        tip = max(brim - 9 - 4 * size, 0)
        h = brim - tip
        m = (
            (np.abs(xs - cx - side * 3 * (brim - ys) / h) <= 0.6 + 5.5 * (ys - tip) / h)
            & (ys >= tip)
            & (ys <= brim)
        )
        _solid(cv, m, False)
        cv.fill(m & ((xs + 2 * ys) % 5 < 1.2))
    elif kind == "crown":
        brim = max(deep, 6.5)
        w = 5.5 + 2 * size
        saw = np.abs((xs - cx + w) % w - w / 2) / (w / 2)
        m = (np.abs(xs - cx - side * 2) <= w) & (ys <= brim) & (ys >= brim - 2 - 4 * saw)
        _solid(cv, m, False)
        cv.fill(m & (np.abs(ys - brim + 1.5) < 0.5) & ((xs + 100) % 3 == 0))
    elif kind == "bow":
        x, y = cx + sgn * rx * 0.5, max(top + 2.5, 3.0)
        r = 3.0 + 1.5 * size
        m = (np.abs(xs - x) <= r) & (np.abs(ys - y) <= 0.8 + np.abs(xs - x) * 0.7)
        _solid(cv, m, False)
        cv.fill((np.abs(xs - x) <= 0.9) & (np.abs(ys - y) <= 1.0))
    elif kind in ("catears", "horns"):
        h = 5.0 + 3.0 * size
        for s in (-1, 1):
            x0 = cx + s * rx * (0.62 if kind == "catears" else 0.5)
            base = at.cy - at.ry * 0.62
            tip = max(base - h, 0)
            k = np.clip((ys - tip) / max(base - tip, 1), 0, 1)
            lean = s * (1 - k) * (2.0 if kind == "catears" else 3.0 * (1 - k))
            half = (4.2 if kind == "catears" else 2.4) * k + 0.4
            m = (np.abs(xs - x0 - lean) <= half) & (ys >= tip) & (ys <= base)
            _solid(cv, m, kind == "horns")
    elif kind == "antenna":
        y = max(top - 1 - 3 * size, 2.0)
        x = cx + 3 * side
        cv.stroke([(x, y), (cx, max(top, y + 3))])
        _solid(cv, cv.ellipse_mask(x, y, 2.2, 2.2), size >= 0.5)
    elif kind == "halo":
        y = max(top - 1.5 - 1.5 * size, 2.5)
        m = cv.ellipse_mask(cx + side * 2, y, 7.5, 2.4)
        _solid(cv, m, False)
    elif kind == "headphones":
        for d in (0.0, 1.0):
            pts = [
                (cx + (rx - d) * math.sin(a), at.cy - (at.ry - d) * math.cos(a))
                for a in np.linspace(-1.5, 1.5, 60)
            ]
            cv.stroke(pts)
        for s in (-1, 1):
            m = cv.ellipse_mask(cx + s * (rx - 0.8), at.cy + 0.5, 2.4 + size, 4.0 + size)
            _solid(cv, m, True)


def _extras(cv: Canvas, f, at) -> None:
    lx, ey = at.place(C - EYE_DX, EYE_Y)
    qx, ry = at.place(C + EYE_DX, EYE_Y)
    if f.tears >= 0.5:
        length = 2 + round(3 * (f.tears - 0.5) * 2)
        for side, cx, cy in ((-1, lx, ey), (1, qx, ry)):
            x, y0 = round(cx + side * 1.5), round(cy + 3)
            for dy in range(length):
                cv.set(x, y0 + dy)
            cv.set(x - 1, y0 + length)
            cv.set(x + 1, y0 + length)
            cv.set(x, y0 + length + 1)
    if f.sweat >= 0.5:
        x, y = at.place(24, 6)
        _stamp(cv, round(x) - 1, round(y), _art(" #\n #\n# #\n# #\n #"))
    if f.blush >= 0.5:
        for side, cx, cy in ((-1, lx, ey), (1, qx, ry)):
            bx, by = round(cx + side), round(cy + 5)
            for k in (-2, 0, 2):
                cv.set(bx + k, by)
                cv.set(bx + k + 1, by - 1)
    left = f.side == "left"
    bob = round(f.float * 3)
    if f.symbol in SYMBOL_ART:
        art = SYMBOL_ART[f.symbol]
        x, y = (0 if left else SIZE - art.shape[1]), bob
        _clear_behind(cv, x, y, art, False)
        _stamp(cv, x, y, art)
    elif f.symbol in HAND_ART:
        art = HAND_ART[f.symbol]
        h, w = art.shape
        if f.symbol == "chin_hand":
            x, y = (5 if left else SIZE - w - 5), SIZE - h + bob // 2
        else:
            x, y = (0 if left else SIZE - w), SIZE - h - bob
        _clear_behind(cv, x, y, art, not left)
        _stamp(cv, x, y, art, flip=not left)


def snap(knobs: np.ndarray) -> np.ndarray:
    """Knobs at the nearest step they are drawn at."""
    share = (np.clip(knobs, LOW, HIGH) - LOW) / (HIGH - LOW)
    return LOW + np.floor(share * (STEPS - 1) + 0.5) / (STEPS - 1) * (HIGH - LOW)


def render(face: Face) -> np.ndarray:
    """Face -> (32, 32) uint8 array of 0/1, row 0 at the top."""
    f = SimpleNamespace(
        **dict(zip(KNOB_NAMES, snap(face.knobs).tolist())),
        **{n: OPTIONS[n][int(i)] for n, i in zip(CHOICE_NAMES, face.choices)},
    )
    cv = Canvas(SIZE)
    at = _layout(f)
    head = _head(cv, f, at)
    # Tears, sweat and blush sit on the face, so whatever is worn goes on after the hair.
    _hat(cv, f, at, head)
    _nose(cv, f, at)
    _eyes(cv, f, at)
    _brows(cv, f, at)
    _glasses(cv, f, at)
    _mouth(cv, f, at)
    _extras(cv, f, at)
    return cv.px
