"""
A face as a handful of knobs, and the one function that draws it.

Every expression in the vocabulary is a point in this parameter space. The
knobs are chosen to be the things a person reads on a face -- how open the eyes
are, which way the brows slope, how the mouth curves -- rather than anything
about pixels, so that blending two points gives a face in between rather than
two faces overlaid.

The style is in the space of 32 x 32 Macintosh icons -- a one-pixel head
outline, solid or outlined eyes, a few strong strokes -- without reproducing any
particular icon. Nothing here is traced from an existing face.

Ranges: knobs ending in a sign-carrying quantity (tilt, curve, gaze, skew,
raise) run -1..1; the rest run 0..1. Out-of-range values are clipped when
drawn, so jittered samples never crash the renderer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from bitmap_face.face32 import SIZE
from bitmap_face.face32.canvas import Canvas

C = (SIZE - 1) / 2  # 15.5, the canvas centre
EYE_DX = 6.0
EYE_Y = 14.0
MOUTH_Y = 23.0
HEAD_R = 15.2


@dataclass(frozen=True)
class FaceParams:
    # eyes ------------------------------------------------------------------
    eye_open_l: float = 0.7  # 0 shut .. 1 wide
    eye_open_r: float = 0.7
    eye_size: float = 0.3  # overall eye scale
    eye_style: float = 0.0  # < .5 solid, >= .5 outlined with a pupil
    pupil: float = 0.5  # pupil size, outlined eyes only
    gaze_x: float = 0.0  # -1 left .. 1 right (viewer's left/right)
    gaze_y: float = 0.0  # -1 up .. 1 down
    closed_curve: float = 0.0  # shut eyes: 1 = arch (^), -1 = sag (u)
    lid_top: float = 0.0  # upper lid lowered
    lid_tilt: float = 0.0  # 1 = inner corners pressed down (anger), -1 = outer (sadness)
    lid_bottom: float = 0.0  # lower lid raised, the cheek-push of a real smile
    # brows -----------------------------------------------------------------
    brow_raise_l: float = 0.0
    brow_raise_r: float = 0.0
    brow_tilt: float = 0.0  # 1 = inner ends down (anger), -1 = inner ends up (worry)
    brow_curve: float = 0.2  # arch
    brow_weight: float = 0.0  # >= .5 draws a two-pixel brow
    # mouth -----------------------------------------------------------------
    mouth_curve: float = 0.0  # -1 frown .. 1 smile
    mouth_open: float = 0.0
    mouth_width: float = 0.5
    mouth_skew: float = 0.0  # one corner up: -1 left, 1 right
    mouth_weight: float = 0.0  # >= .5 draws a two-pixel closed mouth
    teeth: float = 0.0  # >= .5 shows a row of teeth in an open mouth
    tongue: float = 0.0  # >= .5 shows a tongue in an open mouth
    # extras ----------------------------------------------------------------
    tears: float = 0.0
    sweat: float = 0.0
    blush: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, f.name) for f in fields(self)], dtype=np.float32)

    @classmethod
    def from_vector(cls, v) -> FaceParams:
        return cls(**{f.name: float(x) for f, x in zip(fields(cls), v)})

    def lerp(self, other: FaceParams, t: float) -> FaceParams:
        a, b = self.vector(), other.vector()
        return FaceParams.from_vector(a + (b - a) * t)

    def with_(self, **kw: float) -> FaceParams:
        return replace(self, **kw)

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


NAMES: tuple[str, ...] = tuple(f.name for f in fields(FaceParams))
SIGNED = {
    "gaze_x",
    "gaze_y",
    "closed_curve",
    "lid_tilt",
    "brow_raise_l",
    "brow_raise_r",
    "brow_tilt",
    "brow_curve",
    "mouth_curve",
    "mouth_skew",
}


def clip(p: FaceParams) -> FaceParams:
    return FaceParams(
        **{n: float(np.clip(getattr(p, n), -1.0 if n in SIGNED else 0.0, 1.0)) for n in NAMES}
    )


# -- drawing ----------------------------------------------------------------


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of a region that touch the outside: an outline one pixel thick."""
    pad = np.pad(mask, 1)
    interior = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return mask & ~interior


def _eye(cv: Canvas, p: FaceParams, side: int) -> None:
    """side = -1 for the viewer's left eye, +1 for the right. Inner corners face the middle."""
    cx = C + side * EYE_DX
    opened = p.eye_open_l if side < 0 else p.eye_open_r
    rx = 2.0 + 1.6 * p.eye_size
    ry_full = 2.2 + 2.4 * p.eye_size
    ry = ry_full * opened
    outlined = p.eye_style >= 0.5 and ry >= 2.6

    if ry < 0.9:
        # Shut: a single arc. Arched (^) reads as a smile, sagging (u) as sleep or pain.
        pts = []
        for i in range(25):
            t = -1 + 2 * i / 24
            pts.append((cx + t * rx, EYE_Y + 0.6 - p.closed_curve * 1.8 * (1 - t * t)))
        cv.stroke(pts)
        return

    # Solid eyes have no pupil, so the whole eye shifts to show where it looks --
    # the same trick a 16 x 10 face uses for a sideways glance.
    ex = cx if outlined else cx + p.gaze_x * 1.2
    ey = EYE_Y if outlined else EYE_Y + p.gaze_y * 0.8

    def region(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        inside = ((x - ex) / rx) ** 2 + ((y - ey) / ry) ** 2 <= 1.0
        # Signed distance toward the nose, -1 at the outer corner, 1 at the inner.
        inner = np.clip((x - ex) / rx * -side, -1, 1)
        top = ey - ry + p.lid_top * 1.3 * ry + p.lid_tilt * 0.9 * ry * inner
        u = np.clip((x - ex) / rx, -1, 1)
        bottom = ey + ry - p.lid_bottom * ry * (0.3 + 0.9 * (1 - u * u))
        return inside & (y >= top) & (y <= bottom)

    m = cv.mask(region)
    if not m.any():
        cv.stroke([(cx - rx, EYE_Y), (cx + rx, EYE_Y)])
        return
    if not outlined:
        cv.fill(m)
        return
    cv.fill(_boundary(m))
    pr = 0.7 + 1.3 * p.pupil
    px = cx + p.gaze_x * (rx - pr) * 0.9
    py = EYE_Y + p.gaze_y * (ry - pr) * 0.8
    pupil = cv.ellipse_mask(px, py, pr, pr * 1.1) & m
    if not pupil.any():  # never leave an outlined eye blind
        pupil = cv.ellipse_mask(cx, EYE_Y, 0.8, 0.8) & m
    cv.fill(pupil)


def _brow(cv: Canvas, p: FaceParams, side: int) -> None:
    cx = C + side * EYE_DX
    raise_ = p.brow_raise_l if side < 0 else p.brow_raise_r
    ry_full = 2.2 + 2.4 * p.eye_size
    base = EYE_Y - ry_full - 2.6 - 2.2 * raise_
    half = 3.0 + 0.6 * p.eye_size
    pts = []
    for i in range(17):
        t = -1 + 2 * i / 16  # -1 outer .. 1 inner, mirrored per side
        x = cx - side * t * half
        y = base + p.brow_tilt * 1.6 * t - p.brow_curve * 1.2 * (1 - t * t)
        pts.append((x, y))
    cv.stroke(pts, thick=2 if p.brow_weight >= 0.5 else 1)


def _mouth(cv: Canvas, p: FaceParams) -> None:
    cy = MOUTH_Y
    hw = 2.2 + 5.0 * p.mouth_width
    # Round mouths (an O of surprise) get narrower as they open.
    hw *= 1 - 0.35 * p.mouth_open * (1 - p.mouth_width)
    cx = C

    def centre(t):
        return cy + p.mouth_curve * 2.6 * ((1 - t * t) - 0.5) - p.mouth_skew * 1.6 * t

    if p.mouth_open < 0.15:
        pts = [(cx + t * hw, centre(t)) for t in np.linspace(-1, 1, 33)]
        cv.stroke(pts, thick=2 if p.mouth_weight >= 0.5 else 1)
        return

    depth = 1.5 + 6.0 * p.mouth_open

    def bounds(t):
        bulge = np.clip(1 - t * t, 0, 1) ** 0.7
        return centre(t) - depth * 0.3 * bulge, centre(t) + depth * 0.7 * bulge

    def region(x, y):
        t = (x - cx) / hw
        up, lo = bounds(np.clip(t, -1, 1))
        return (np.abs(t) <= 1.0) & (y >= up - 0.5) & (y <= lo + 0.5)

    m = cv.mask(region)
    cv.fill(m)
    edge = _boundary(m)
    if p.teeth >= 0.5:
        # A pale band under the upper lip, keeping the outline.
        t = (cv._xs - cx) / hw
        up, _ = bounds(np.clip(t, -1, 1))
        band = m & ~edge & (cv._ys <= up + 1.6)
        cv.fill(band, 0)
    if p.tongue >= 0.5:
        _, lo = bounds(0.0)
        tongue = cv.ellipse_mask(cx + p.mouth_skew, lo - 1.0, max(hw * 0.45, 1.4), 1.6) & m & ~edge
        cv.fill(tongue, 0)


def _extras(cv: Canvas, p: FaceParams) -> None:
    if p.tears >= 0.5:
        length = 2 + round(3 * (p.tears - 0.5) * 2)
        for side in (-1, 1):
            x = round(C + side * (EYE_DX + 1.5))
            y0 = round(EYE_Y + 3)
            for dy in range(length):
                cv.set(x, y0 + dy)
            cv.set(x - 1, y0 + length)
            cv.set(x + 1, y0 + length)
            cv.set(x, y0 + length + 1)
    if p.sweat >= 0.5:
        # A drop at the temple: a point on top, a rounded belly below.
        x, y = 24, 6
        cv.set(x, y)
        cv.set(x, y + 1)
        for dx in (-1, 1):
            cv.set(x + dx, y + 2)
            cv.set(x + dx, y + 3)
        cv.set(x, y + 4)
    if p.blush >= 0.5:
        for side in (-1, 1):
            bx = round(C + side * (EYE_DX + 1.0))
            for k in (-2, 0, 2):
                cv.set(bx + k, 19)
                cv.set(bx + k + 1, 18)


def head(cv: Canvas) -> None:
    # The outline of a filled disc rather than a traced circle: tracing a circle
    # this small snaps to an octagon, while a disc's edge keeps its roundness.
    cv.fill(_boundary(cv.ellipse_mask(C, C, HEAD_R, HEAD_R)))


def render(p: FaceParams) -> np.ndarray:
    """FaceParams -> (32, 32) uint8 array of 0/1, row 0 at the top."""
    p = clip(p)
    cv = Canvas(SIZE)
    head(cv)
    for side in (-1, 1):
        _eye(cv, p, side)
        _brow(cv, p, side)
    _mouth(cv, p)
    _extras(cv, p)
    return cv.px


def bits(p: FaceParams) -> list[list[int]]:
    """The same face in the list-of-rows form the rest of the package uses."""
    return render(p).tolist()


# A neutral face, kept here so emotions.py and the tests agree on what "nothing" looks like.
NEUTRAL = FaceParams()
