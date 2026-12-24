"""Things worn over the eyes, the nose or the lower face.

Glasses of every sort, goggles, masks, patches and noses. Where a drawing hides
the eyes it puts its own behind the lens (`peep`), driven by the same knobs, so
the face can still blink and look about.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.drawn.kit import Pen, prop
from bitmap_face.face32.canvas import trace

EYES = ("eyes", "glasses")


# -- shared ------------------------------------------------------------------------


def eyes(f):
    """(side, x, y, how open) for the picture's left and right eye."""
    return [(s, *f.at(15.5 + 5 * s, 13), f.open_l if s < 0 else f.open_r) for s in (-1, 1)]


def lens_r(f, want: int) -> int:
    """A lens radius that fits between this head's eyes."""
    (_, xl, _, _), (_, xr, _, _) = eyes(f)
    return int(max(3, min(want, (xr - xl + 1) // 2)))


def region(draw) -> np.ndarray:
    """The pixels a few pen strokes would ink, as a mask."""
    p = Pen(32)
    draw(p)
    return p.px.astype(bool)


def grow(mask: np.ndarray) -> np.ndarray:
    """A mask one pixel bigger all round."""
    p = np.pad(mask, 1)
    return p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def poly_mask(points) -> np.ndarray:
    return region(lambda p: p.poly(points, fill=1, edge=1))


def band(f, out: float, up: float, down: float, dy: float = 0.0):
    """A strip across both eyes that follows the head's tilt, as four corners."""
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    yl, yr = yl + dy, yr + dy
    return [(xl - out, yl - up), (xr + out, yr - up), (xr + out, yr + down), (xl - out, yl + down)]


def peep(cv, f, x, y, opened, size: float = 1.5, ink: int = 1) -> None:
    """A small eye of our own: a pupil that looks about, a dash when shut."""
    if opened < 0.25:
        cv.line([(x - size - 0.5, y), (x + size + 0.5, y)], ink=ink)
        return
    px, py = x + round(f.gaze_x * size), y + round(f.gaze_y * size * 0.7)
    cv.px[cv.ellipse_mask(px, py, size, size * min(1.0, 0.45 + opened))] = ink


def arms(cv, f, reach: float, lift: int = 1, thick: int = 1) -> None:
    """Temples or straps: from the outside of each lens to the side of the head."""
    for s, x, y, _ in eyes(f):
        edge = f.cx + s * (f.rx - 1)
        if s * (edge - (x + s * reach)) > 0:
            cv.line([(x + s * reach, y), (edge, y - lift)], thick=thick)


def bridge(cv, f, reach: float, dy: int = 0) -> None:
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    if xr - reach > xl + reach:
        cv.line([(xl + reach, yl + dy), (xr - reach, yr + dy)])


def dotted(cv, points, ink: int = 1) -> None:
    for i, (x, y) in enumerate(trace(points)):
        if i % 2 == 0:
            cv.set(x, y, ink)


def on_head(cv, f, points, ink: int = 1) -> None:
    """A line that stops at the edge of the head."""
    on_mask(cv, f.head, points, ink)


def on_mask(cv, mask, points, ink: int = 1) -> None:
    p = Pen(32)
    p.line(points)
    cv.px[p.px.astype(bool) & mask] = ink


def curve(a, c, b, n: int = 12):
    """Points along a bend from a to b, pulled towards c."""
    ts = [i / n for i in range(n + 1)]
    return [
        ((1 - t) ** 2 * a[0] + 2 * t * (1 - t) * c[0] + t * t * b[0],
         (1 - t) ** 2 * a[1] + 2 * t * (1 - t) * c[1] + t * t * b[1])
        for t in ts
    ]  # fmt: skip


# -- glasses -----------------------------------------------------------------------


@prop("monocle_on_chain", replaces=("glasses",))
def _monocle(cv, f, r):
    s = r.side()
    _, x, y, _ = eyes(f)[(s + 1) // 2]
    rad = r.pick("rad", (4, 5, 5)) if f.sx > 0.85 else 4
    cv.oval(x, y, rad, rad, fill=None)
    if r.chance("thick", 0.4):
        cv.oval(x, y, rad + 1, rad + 1, fill=None)
    cv.line([(x - rad + 2, y - rad + 3), (x - rad + 3, y - rad + 2)])  # a glint on the glass
    start = (x + s * rad, y + 2)
    end = (f.cx + s * f.rx * 0.8, f.cy + f.ry * r.real("drop", 0.55, 0.85))
    sag = (start[0] + s * 2 + r.wave(1.5), end[1] + 3)
    chain = curve(start, sag, end)
    if r.chance("ribbon", 0.35):
        cv.line(chain)
    else:
        dotted(cv, chain)
    cv.disc(end[0], end[1], 1.2)


def _teardrop(x, y, s, k):
    shape = [(-4, -3), (4, -3), (5, -1), (4, 3), (1, 5), (-2, 4), (-4, 1)]
    return [(x + s * k * u, y + k * v) for u, v in shape]


@prop("aviator_glasses", replaces=EYES)
def _aviators(cv, f, r):
    kind = r.pick("kind", ("clear", "tint", "dark", "dark"))
    k = lens_r(f, 5) / 5
    for s, x, y, opened in eyes(f):
        m = poly_mask(_teardrop(x, y + 1, s, k))
        if kind == "dark":
            cv.px[m] = 1
            cv.line([(x - 3 * k, y), (x - 1 * k, y - 2)], ink=0)
            peep(cv, f, x + 1, y + 2, opened, 1.2, ink=0)
            continue
        cv.shape(m)
        if kind == "tint":
            cv.shade(m & (cv._ys < y - 0.5), 0.5)
            cv.shape(m, fill=None)
        peep(cv, f, x, y + 1, opened, 1.6)
    bridge(cv, f, 4 * k, -2)
    bridge(cv, f, 4 * k, 0)
    arms(cv, f, 4 * k, lift=2)


@prop("cat_eye_frames", replaces=("glasses", "brows"))
def _cat_eye(cv, f, r):
    rad = lens_r(f, 5)
    wing = r.whole("wing", 2, 3)
    heavy = r.chance("heavy", 0.6)
    for s, x, y, _ in eyes(f):
        ry = rad - 1
        m = cv.ellipse_mask(x, y, rad, ry)
        m |= poly_mask([(x, y - ry), (x + s * (rad + wing), y - ry - 2), (x + s * rad, y + 1)])
        cv.shape(m, fill=None)
        if heavy:
            cv.px[m & ~cv.ellipse_mask(x, y + 1, rad, ry)] = 1
        if r.chance("gem", 0.5):
            cv.set(x + s * (rad + wing - 2), y - ry - 1, 0)
    bridge(cv, f, rad - 1, -1)
    if r.chance("cord", 0.3):
        for s, x, y, _ in eyes(f):
            dotted(cv, curve((x + s * rad, y), (x + s * (rad + 3), y + 8), (f.cx + s * 4, 31)))
    else:
        arms(cv, f, rad)


@prop("reading_glasses_low", replaces=("glasses", "nose"))
def _reading(cv, f, r):
    kind = r.pick("kind", ("half", "half", "round", "slim"))
    drop = r.whole("drop", 4, 6)
    w = max(3, lens_r(f, 4) - (kind == "round"))
    ends = []
    for s, x, y, _ in eyes(f):
        x, y = x - s, y + drop
        if kind == "half":
            m = cv.ellipse_mask(x, y - 1, w, 4) & (cv._ys >= y - 1)
        elif kind == "round":
            m = cv.ellipse_mask(x, y, w, w)
        else:
            m = (np.abs(cv._xs - x) <= w) & (np.abs(cv._ys - y) <= 1.6)
        cv.shape(m)
        cv.set(x - 1, y + 1, 1)  # a fleck of light on the glass
        ends.append((s, x + s * w, y - (kind != "round")))
    (_, xl, yl), (_, xr, yr) = ends
    cv.arc((xl + xr) / 2, (yl + yr) / 2, 1.5, 1.5, 180, 360)
    for s, x, y in ends:
        cv.line([(x, y), (f.cx + s * (f.rx - 1), y - 3)])
        if r.chance("cord", 0.4):
            end = (f.cx + s * (f.rx - 1), y - 3)
            dotted(cv, curve(end, (end[0] + s, 30), (f.cx + s * 3, 31)))


@prop("glasses_on_forehead", replaces=("glasses", "hat"))
def _on_forehead(cv, f, r):
    dark = r.chance("dark", 0.45)
    square = r.chance("square", 0.4)
    rad = lens_r(f, 4)
    up = r.real("up", 8.0, 9.5)
    for s, x, y, _ in eyes(f):
        y = y - round(up * f.sy)
        if square:
            m = (np.abs(cv._xs - x) <= rad) & (np.abs(cv._ys - y) <= 2)
        else:
            m = cv.ellipse_mask(x, y, rad, 2.4)
        cv.px[grow(m)] = 0
        cv.shape(m, fill=1 if dark else 0)
        cv.line([(x - 2, y), (x - 1, y - 1)], ink=0 if dark else 1)
        cv.line([(x + s * rad, y), (f.cx + s * (f.rx - 1), y + 4)])
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    off = round(up * f.sy)
    if xr - xl > 2 * rad:
        cv.line([(xl + rad, yl - off), (xr - rad, yr - off)])


@prop("taped_broken_glasses", replaces=("glasses",))
def _taped(cv, f, r):
    square = r.chance("square", 0.6)
    rad = lens_r(f, 5)
    sag = r.side("sag")
    for s, x, y, _ in eyes(f):
        y += 1 if s == sag else 0
        if square:
            m = (np.abs(cv._xs - x) <= rad - 0.5) & (np.abs(cv._ys - y) <= 4)
        else:
            m = cv.ellipse_mask(x, y, rad, rad)
        cv.shape(m, fill=None)
        if s == r.side("crack"):
            cx, cy = x + s * (rad - 1), y - 3
            cv.line([(cx, cy), (cx - s * 2, cy + 1), (cx - s, cy + 3), (cx - s * 3, cy + 4)])
    arms(cv, f, rad)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) // 2, (yl + yr) // 2
    tape = ".###.\n#.#.#\n##.##\n#.#.#\n.###." if r.chance("lump") else "####\n#.##\n##.#\n####"
    cv.art(mx + 0.5, my, tape, anchor="centre", clear=1)


@prop("cardboard_3d_glasses", replaces=EYES)
def _three_d(cv, f, r):
    rad = lens_r(f, 4)
    dark_side = r.side("dark")
    frame = poly_mask(band(f, rad + 2, 4, 4))
    cv.shape(frame)
    if r.chance("heavy", 0.3):
        cv.px[frame] = 1
    for s, x, y, opened in eyes(f):
        m = (np.abs(cv._xs - x) <= rad - 0.5) & (np.abs(cv._ys - y) <= 2.5)
        if s == dark_side:
            cv.px[m] = 1
            peep(cv, f, x, y, opened, 1.2, ink=0)
        else:
            cv.shape(m)
            cv.shade(m & ~cv.ellipse_mask(x, y, 2.4, 2.4), 0.25)
            cv.shape(m, fill=None)
            peep(cv, f, x, y, opened, 1.2)
    arms(cv, f, rad + 2, lift=0)


# -- goggles -----------------------------------------------------------------------


@prop("swim_goggles", replaces=(*EYES, "brows", "hat"))
def _swim(cv, f, r):
    rad = lens_r(f, 4)
    dark = r.chance("dark", 0.4)
    if r.chance("cap", 0.6):
        top = f.cy - f.ry
        cap = f.head & (cv._ys < top + 5 * f.sy + 1)
        cv.shade(cap, r.pick("cap tone", (0.25, 0.5)))
        cv.shape(cap, fill=None)
    arms(cv, f, rad, lift=1)
    arms(cv, f, rad, lift=-1)
    for s, x, y, opened in eyes(f):
        cup = cv.ellipse_mask(x, y, rad, 3.6)
        cv.px[cup] = 1
        inner = cv.ellipse_mask(x, y, rad - 1.2, 2.4)
        if not dark:
            cv.px[inner] = 0
        else:
            cv.set(x - 1, y - 1, 0)
        peep(cv, f, x, y + (1 if dark else 0), opened, 1.0, ink=0 if dark else 1)
    bridge(cv, f, rad - 1)


@prop("ski_goggles", replaces=(*EYES, "brows"))
def _ski(cv, f, r):
    kind = r.pick("kind", ("clear", "dark", "dark", "tone"))
    rad = lens_r(f, 5)
    outer = poly_mask(band(f, rad + 1, 5, 4))
    for s, x, y, _ in eyes(f):  # the strap, striped
        edge = f.cx + s * (f.rx - 1)
        strap = poly_mask([(x, y - 2), (edge, y - 3), (edge, y + 1), (x, y + 2)]) & f.head
        cv.shape(strap)
        cv.px[strap & (cv._xs.astype(int) % 2 == 0)] = 1
    cv.px[outer] = 1
    inner = poly_mask(band(f, rad - 1, 3, 2))
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) / 2, (yl + yr) / 2
    inner &= ~poly_mask([(mx - 2, my + 3), (mx, my), (mx + 2, my + 3)])  # room for the nose
    if kind == "dark":
        cv.line([(xl - rad + 2, yl), (xl - rad + 5, yl - 3)], ink=0)
        cv.line([(xl - rad + 4, yl + 1), (xl - rad + 8, yl - 3)], ink=0)
    else:
        cv.px[inner] = 0
        if kind == "tone":
            cv.shade(inner & (cv._ys < my - 1), 0.5)
    for s, x, y, opened in eyes(f):
        peep(cv, f, x, y if kind != "dark" else y + 1, opened, 1.4, ink=kind != "dark")


@prop("vr_headset", replaces=(*EYES, "brows"))
def _vr(cv, f, r):
    rad = lens_r(f, 5)
    up, down = r.whole("up", 4, 5), r.whole("down", 3, 5)
    out = rad + r.whole("out", 0, 2)
    box = poly_mask(band(f, out, up, down))
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    if r.chance("top strap", 0.6):
        on_head(cv, f, [((xl + xr) / 2, (yl + yr) / 2), (f.cx, f.cy - f.ry)])
    arms(cv, f, rad, lift=0, thick=r.pick("strap", (1, 2, 2)))
    cv.px[box] = 1
    if r.chance("round", 0.5):  # soft corners
        for x, y in band(f, out, up, down):
            cv.box(x - 1, y - 1, x + 1, y + 1, fill=0, edge=0)
        cv.px[box & ~f.head] = 0
    face = r.pick("face", ("eyes", "eyes", "bars", "visor"))
    if face == "visor":
        cv.shade(poly_mask(band(f, rad - 1, up - 2, down - 2)), 0.5)
    for s, x, y, opened in eyes(f):
        if face == "bars":
            h = round(2 * opened)
            cv.box(x - 1 + round(f.gaze_x), y - h, x + 1 + round(f.gaze_x), y + h, fill=0, edge=0)
        elif face == "eyes":
            peep(cv, f, x, y, opened, 1.5, ink=0)
    if r.beat < 0.5:  # a light that blinks
        cv.set(xr + rad - 1, yr - up + 1, 0)


@prop("snorkel_and_mask", replaces=(*EYES, "brows", "nose"), wants={"head_w": (0.0, 0.6)})
def _snorkel(cv, f, r):
    s = r.side()
    rad = lens_r(f, 5)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) / 2, (yl + yr) / 2
    arms(cv, f, rad, lift=0, thick=2)
    mask = poly_mask(band(f, rad, 4, 3)) | cv.ellipse_mask(mx, my + 4, 2.5, 3)
    cv.px[mask] = 1
    glass = poly_mask(band(f, rad - 2, 2, 1)) | cv.ellipse_mask(mx, my + 3, 1, 2)
    if r.chance("split", 0.5):
        glass &= np.abs(cv._xs - mx) > 0.6
    cv.px[glass] = 0
    for _, x, y, opened in eyes(f):
        peep(cv, f, x, y, opened, 1.3)
    # the tube: from the corner of the mouth, round the cheek and up past the head
    mouth = f.at(15.5 + 4 * s, 23)
    tx = min(30, max(1, f.cx + s * (f.rx + 2)))
    top = max(2, f.cy - f.ry - r.whole("tall", 0, 3))
    tube = [mouth, (tx - s * 2, mouth[1] + 2), (tx, mouth[1] - 1), (tx, top)]
    cv.line(tube, ink=0, thick=3)
    cv.line(tube, thick=2)
    cv.box(mouth[0] - 1, mouth[1] - 1, mouth[0] + 1, mouth[1] + 1, fill=1)
    for i in range(2):  # bubbles
        t = (r.beat + i / 2) % 1
        by = top - 2 - round(t * 6)
        if by > 0:
            cv.oval(tx + s * (i * 2 - 1) + 1, by, 1 + i * 0.5, 1 + i * 0.5)


# -- lenses with something in them -------------------------------------------------

SCENES = {
    "sun": " .. \n....\n    \n.....",
    "window": ".. .\n.. .\n    \n.. .",
    "hills": "  .  \n ... \n.....",
    "cloud": " ..  \n.....\n     \n   ..",
    "glint": "  .\n .  \n.  .\n  . ",
}


@prop("mirrored_lenses", replaces=EYES)
def _mirrored(cv, f, r):
    rad = lens_r(f, 5)
    square = r.chance("square", 0.4)
    scene = SCENES[r.pick("scene", sorted(SCENES))]
    for s, x, y, _ in eyes(f):
        if square:
            m = (np.abs(cv._xs - x) <= rad - 0.5) & (np.abs(cv._ys - y - 0.5) <= 4)
            m &= ~((np.abs(cv._xs - x) > rad - 1.5) & (cv._ys > y + 3.5))
        else:
            m = cv.ellipse_mask(x, y + 0.5, rad - 0.3, rad - 0.3)
        cv.px[m] = 1
        if rad >= 4:
            pic = Pen(32)
            pic.px[:] = 1
            pic.art(x - round(f.gaze_x), y + 1 - round(f.gaze_y), scene, anchor="centre")
            cv.px[m & (pic.px == 0)] = 0
        else:
            cv.line([(x - 1, y), (x, y - 1)], ink=0)
    bridge(cv, f, rad - 1, -2)
    arms(cv, f, rad - 1, lift=2)


@prop("steamed_up_glasses", replaces=EYES, wants={"head_h": (0.0, 0.6), "at_y": (0.3, 1.0)})
def _steamed(cv, f, r):
    rad = lens_r(f, 5)
    tone = r.pick("tone", (0.25, 0.5))
    wiped = r.pick("wiped", (-1, 1, 0, 2))  # which lens has been rubbed clear: one, both, none
    for s, x, y, opened in eyes(f):
        m = cv.ellipse_mask(x, y, rad - 0.3, rad - 0.3)
        cv.shape(m)
        cv.shade(m, tone)
        if wiped in (s, 0):
            cv.px[m & cv.ellipse_mask(x, y, rad - 2.2, rad - 2.2)] = 0
            peep(cv, f, x, y, opened, 1.3)
        cv.shape(m, fill=None)
    bridge(cv, f, rad - 1)
    arms(cv, f, rad - 1)
    top = f.cy - f.ry
    for i in range(r.whole("wisps", 1, 3)):  # steam, rising
        x = f.cx + (i - 1) * 6 + r.whole(f"wisp {i}", -1, 1)
        y = top - 1 - round(((r.beat + i / 3) % 1) * 3)
        cv.line([(x, y), (x + 1, y - 1), (x, y - 2), (x + 1, y - 3)])


@prop("bottle_bottom_glasses", replaces=EYES)
def _bottle(cv, f, r):
    rad = lens_r(f, 5)
    rings = r.whole("rings", 1, 2)
    heavy = r.chance("heavy", 0.5)
    for s, x, y, opened in eyes(f):
        cv.oval(x, y, rad, rad)
        if heavy:
            cv.oval(x, y, rad - 1, rad - 1)
        for k in range(rings):
            q = rad - 2 - k - heavy
            if q >= 2:
                cv.arc(x, y, q, q, 200 + 180 * k, 330 + 180 * k)
        peep(cv, f, x, y, opened, 0.8 if opened < 0.9 else 1.2)
    bridge(cv, f, rad - 1, -1)
    arms(cv, f, rad)


def _big_eye(cv, f, x, y, opened, w):
    """An eye made huge by a lens: lids, iris and a spark."""
    h = (w - 1) * opened
    if h < 1:
        cv.arc(x, y, w, 1.5, 0, 180)
        return
    cv.oval(x, y, w, h)
    px, py = x + round(f.gaze_x * 1.5), y + round(f.gaze_y * 0.6)
    cv.px[cv.ellipse_mask(px, py, 1.8, 1.8) & cv.ellipse_mask(x, y, w, h)] = 1
    cv.set(px - 1, py - 1, 0)


@prop("magnifying_glass_eye", replaces=("glasses",), wants={"head_w": (0.3, 1.0)})
def _magnifier(cv, f, r):
    s = r.side()
    _, x, y, opened = eyes(f)[(s + 1) // 2]
    rad = r.whole("rad", 6, 7)
    x, y = x + s, y + 1
    hx, hy = x + s * (rad - 1), y + rad - 1
    reach = r.whole("handle", 5, 8)
    cv.line([(hx, hy), (hx + s * reach, hy + reach)], ink=0, thick=3)
    cv.line([(hx, hy), (hx + s * reach, hy + reach)], thick=2)
    cv.disc(x, y, rad + 1.4, ink=0)
    cv.disc(x, y, rad + 0.4)
    cv.disc(x, y, rad - (1.0 if r.chance("thin", 0.5) else 1.6), ink=0)
    _big_eye(cv, f, x, y, opened, rad - 2.5)


@prop("spyglass_to_eye", replaces=("glasses",), wants={"head_w": (0.0, 0.6)})
def _spyglass(cv, f, r):
    s = r.side()
    _, x, y, _ = eyes(f)[(s + 1) // 2]
    n = r.whole("joints", 2, 3)
    reach, drop = r.whole("reach", 10, 13), r.whole("drop", -3, 3)
    drop += round(r.wave(0.6))  # an unsteady hand
    for i in range(n):  # the far, fat joint first; the thin one at the eye last
        t0, t1 = (n - 1 - i) / n, (n - i) / n
        h = n + 0.5 - i
        x0, x1 = x + s * reach * t0, x + s * reach * t1 + s
        y0, y1 = y + drop * t0, y + drop * t1
        tube = poly_mask([(x0, y0 - h), (x1, y1 - h), (x1, y1 + h), (x0, y0 + h)])
        cv.px[grow(tube)] = 0
        cv.shape(tube, fill=1 if i == n - 1 and r.chance("dark", 0.5) else 0)
    ex, ey = x + s * (reach + 1), y + drop
    cv.line([(ex, ey - n - 1), (ex, ey + n + 1)], thick=2)  # the brass rim at the far end
    cv.box(x - s * 2, y - 2, x - s, y + 2, fill=1)  # the eyepiece, hard against the eye


@prop("opera_glasses", replaces=(*EYES, "brows"), wants={"head_w": (0.3, 1.0)})
def _opera(cv, f, r):
    s = r.side()
    rad = lens_r(f, 5)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    hx, hy = (xr if s > 0 else xl) + s * (rad - 1), (yr if s > 0 else yl) + rad - 1
    reach = r.whole("handle", 7, 11)
    lean = r.whole("lean", 1, 3)
    stick = [(hx, hy), (hx + s * lean, hy + reach)]
    cv.line(stick, ink=0, thick=3)
    cv.line(stick, thick=2)
    cv.disc(hx + s * lean, hy + reach, 1.6)
    cv.px[poly_mask(band(f, 0, 2, 1))] = 1  # the bar between the barrels
    for _, x, y, opened in eyes(f):
        cv.disc(x, y, rad + 0.2)
        cv.disc(x, y, rad - (1.8 if r.chance("thin", 0.4) else 2.2), ink=0)
        peep(cv, f, x, y, opened, 1.7 if rad >= 5 else 1.2)
    mx, my = (xl + xr) // 2, (yl + yr) // 2
    if r.chance("wheel", 0.6):
        cv.box(mx, my - 3, mx + 1, my - 1, fill=0)


# -- over the eyes -----------------------------------------------------------------

PATCHES = {
    "shield": ".#######.\n#########\n#########\n#########\n.#######.\n..#####..\n...###...",
    "round": "..#####..\n.#######.\n#########\n#########\n#########\n.#######.\n..#####..",
    "square": "#########\n#########\n#########\n#########\n#########\n.#######.",
}


@prop("eye_patch", replaces=("glasses",))
def _patch(cv, f, r):
    s = r.side()
    _, x, y, _ = eyes(f)[(s + 1) // 2]
    far = (f.cx - s * f.rx, y - 9 * f.sy)
    near = (f.cx + s * f.rx, y - 2)
    on_head(cv, f, [(x - s * 2, y - 2), far])
    on_head(cv, f, [(x + s * 2, y - 2), near])
    kind = r.pick("kind", sorted(PATCHES))
    cv.art(x, y, PATCHES[kind], anchor="centre", clear=1)
    mark = r.pick("mark", ("none", "none", "stitch", "light", "cross"))
    if mark == "stitch":
        dotted(cv, [(x - 3, y - 2), (x + 3, y - 2)], ink=0)
    elif mark == "light":
        cv.line([(x - 2, y - 1), (x - 1, y - 2)], ink=0)
    elif mark == "cross":
        cv.line([(x - 1, y - 2), (x + 1, y)], ink=0)
        cv.line([(x + 1, y - 2), (x - 1, y)], ink=0)


def _printed_eye(cv, x, y, kind, ink):
    """What is sewn on a sleep mask where the eye would be."""
    if kind == "lashes":
        cv.arc(x, y - 1, 2.5, 2, 20, 160, ink=ink)
        for dx in (-2, 0, 2):
            cv.set(x + dx, y + 2, ink)
    elif kind == "star":
        cv.art(x, y, " # \n###\n # ".replace("#", "#" if ink else "."), anchor="centre")
    elif kind == "wide":
        cv.oval(x, y, 2.5, 2, fill=1 - ink, edge=ink)
        cv.set(x, y, ink)


@prop("sleep_mask", replaces=(*EYES, "brows"))
def _sleep_mask(cv, f, r):
    up = r.chance("pushed up", 0.35)
    dark = r.chance("dark", 0.5)
    rad = lens_r(f, 5)
    dy = -round(7 * f.sy) if up else 0
    m = poly_mask(band(f, rad + 1, 3, 3, dy))
    for _, x, y, _ in eyes(f):
        m |= cv.ellipse_mask(x, y + dy + 1, rad, 4)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    on_head(cv, f, [(xl, yl + dy), (f.cx - f.rx, yl + dy - 1)])
    on_head(cv, f, [(xr, yr + dy), (f.cx + f.rx, yr + dy - 1)])
    cv.shape(m, fill=1 if dark else 0)
    if not dark and r.chance("satin", 0.4):
        cv.shade(m, 0.25)
        cv.shape(m, fill=None)
    kind = r.pick("print", ("lashes", "lashes", "star", "wide", "plain"))
    for _, x, y, opened in eyes(f):
        _printed_eye(cv, x, y + dy + 1, kind, 0 if dark else 1)
        if up:
            peep(cv, f, x, y + 1, opened, 1.8)


@prop("domino_mask", replaces=(*EYES, "brows"))
def _domino(cv, f, r):
    rad = lens_r(f, 5)
    kind = r.pick("kind", ("black", "black", "harlequin"))
    flare = r.whole("flare", 0, 2)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) / 2, (yl + yr) / 2
    m = np.zeros((32, 32), bool)
    for s, x, y, _ in eyes(f):
        m |= cv.ellipse_mask(x, y, rad + 1, 4.5)
        tip = (x + s * (rad + 2 + flare), y - 3 - flare)
        m |= poly_mask([(x, y - 4), tip, (x + s * rad, y + 2)])
    m |= poly_mask(band(f, 0, 3, 2))
    m &= ~poly_mask([(mx - 2, my + 5), (mx, my + 1), (mx + 2, my + 5)])
    on_head(cv, f, [(xl, yl), (f.cx - f.rx, yl - 1)])
    on_head(cv, f, [(xr, yr), (f.cx + f.rx, yr - 1)])
    cv.px[m] = 1
    if kind == "harlequin":
        inner = m & ~region(lambda p: p.shape(m, fill=None))
        cv.px[inner & ((cv._xs.astype(int) // 2 + cv._ys.astype(int) // 2) % 2 == 0)] = 0
    for _, x, y, opened in eyes(f):
        hole = cv.ellipse_mask(x, y, min(3, rad - 1.5), max(0.6, 2.4 * opened))
        cv.px[hole] = 0
        if opened >= 0.25:
            peep(cv, f, x, y, opened, 1.1)


@prop("blindfold", replaces=EYES, wants={"head_w": (0.0, 0.7)})
def _blindfold(cv, f, r):
    s = r.side()
    kind = r.pick("kind", ("black", "black", "stripes", "tone", "white"))
    h = r.pick("height", (2.5, 3, 3.5))
    m = poly_mask(band(f, 16, h, h)) & f.head
    cv.shape(m, fill=0 if kind == "white" else 1)
    if kind == "stripes":
        cv.px[m & ((cv._xs.astype(int) + cv._ys.astype(int)) % 4 == 0)] = 0
    elif kind == "tone":
        cv.shade(m, 0.5)
        cv.shape(m, fill=None)
    elif kind == "white":
        for _, x, y, _ in eyes(f):  # creases where the eyes press
            cv.line([(x - 1, y), (x + 1, y)])
    _, x, y, _ = eyes(f)[(s + 1) // 2]
    kx, ky = min(30, max(1, f.cx + s * (f.rx + 1))), y
    for i, length in enumerate((r.whole("tail a", 5, 8), r.whole("tail b", 3, 6))):
        sway = round(r.wave(1.2, i / 4))
        end = (kx + s * (i * 2 - 1) + sway, ky + length)
        cv.line([(kx, ky), ((kx + end[0]) / 2 + s, ky + length / 2), end], thick=2 - i)
    cv.disc(kx, ky, 1.8, ink=0)
    cv.oval(kx, ky, 1.5, 1.5, fill=1)


def _slice(cv, x, y, rad, seeds):
    cv.disc(x, y, rad + 1, ink=0)
    cv.oval(x, y, rad, rad)
    cv.oval(x, y, rad - 0.8, rad - 0.8, fill=None)  # the skin
    n = {"three": 3, "four": 4, "six": 6}[seeds]
    q = 1.5 if n < 6 else rad - 2.6
    for k in range(n):
        a = k * 2 * np.pi / n - np.pi / 2
        cv.set(round(x + q * np.cos(a)), round(y + q * np.sin(a)))


@prop("cucumber_slices", replaces=(*EYES, "brows"))
def _cucumber(cv, f, r):
    rad = max(4, lens_r(f, r.pick("rad", (4, 5))))
    seeds = r.pick("seeds", ("three", "four", "six"))
    for s, x, y, opened in eyes(f):
        if opened > 0.8:  # wide awake: the slice has slipped and the eye peeps over it
            peep(cv, f, x, y - 1, opened, 1.6)
            _slice(cv, x + s * 2, y + 5, rad, seeds)
        else:
            _slice(cv, x, y, rad, seeds)
    if r.chance("towel", 0.5):
        top = f.cy - f.ry
        wrap = f.head & (cv._ys < top + 4 * f.sy + 1)
        cv.shape(wrap)
        cv.px[wrap & (cv._ys.astype(int) % 2 == 0) & ~region(lambda p: p.shape(wrap, None))] = 1


@prop("welding_visor", replaces=(*EYES, "brows", "hat"))
def _welding(cv, f, r):
    down = r.chance("down", 0.5)
    rad = lens_r(f, 5)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) / 2, (yl + yr) / 2
    w = f.rx - 1
    if down:
        low = f.cy + f.ry * 0.75
        left, right = f.cx - w, f.cx + w
        m = poly_mask([(left, my - 7), (right, my - 7), (right, low - 4), (right - 5, low + 2),
                       (left + 5, low + 2), (left, low - 4)])  # fmt: skip
        wy = 0
    else:
        wy = -round(9 * f.sy)
        m = poly_mask([(f.cx - w + 2, my + wy - 5), (f.cx + w - 2, my + wy - 5),
                       (f.cx + w, my + wy + 4), (f.cx - w, my + wy + 4)])  # fmt: skip
    cv.shape(m)
    if r.chance("toned", 0.4):
        cv.shade(m, 0.25)
        cv.shape(m, fill=None)
    glass = poly_mask(band(f, rad - 1, 2, 2, wy)) if down else poly_mask(band(f, rad - 2, 2, 1, wy))
    cv.px[glass] = 1
    for s in (-1, 1):  # the pivots
        cv.disc(f.cx + s * w, my + (0 if down else -3), 1.3)
    if down:
        for _, x, y, opened in eyes(f):
            peep(cv, f, x, y, opened, 1.0, ink=0)
        for k in range(3):  # breathing slots
            cv.line([(mx - 3, my + 8 + 2 * k), (mx + 3, my + 8 + 2 * k)])
        if r.beat < 0.5:  # the arc, caught in the glass
            cv.set(round(mx), round(my) - 1, 0)
    else:
        cv.line([(mx - 2, my + wy), (mx, my + wy - 1)], ink=0)
        for _, x, y, opened in eyes(f):
            peep(cv, f, x, y + 1, opened, 1.8)


# -- over the nose and mouth -------------------------------------------------------


@prop("surgical_mask", replaces=("mouth", "nose"))
def _surgical(cv, f, r):
    kind = r.pick("kind", ("pleats", "pleats", "valve", "dots", "smile"))
    tl, tr = f.at(7.5, 17), f.at(23.5, 17)
    bl, br = f.at(9.5, 27), f.at(21.5, 27)
    drop = round(2 * f.open)
    nose = f.at(15.5, 16)
    for a, b, s in ((tl, bl, -1), (tr, br, 1)):  # loops to the ears
        ear = (f.cx + s * f.rx, a[1] - 2)
        on_head(cv, f, [a, ear])
        on_head(cv, f, [(b[0], b[1] - 2), (ear[0], ear[1] + 3)])
    m = poly_mask([tl, nose, tr, (br[0], br[1] + drop), (bl[0], bl[1] + drop)])
    cv.shape(m)
    mid = f.at(15.5, 22)
    bend = f.curve * 2
    if kind in ("pleats", "valve"):
        for k in (-2, 1 + drop, 4 + drop)[: 3 if kind == "pleats" else 1]:
            y = mid[1] + k
            pleat = curve((tl[0], y - bend), (mid[0], y + bend), (tr[0], y - bend))
            on_mask(cv, m, pleat)
    if kind == "valve":
        s = r.side()
        cv.oval(mid[0] + s * 3, mid[1] + 2, 2.2, 2.2, fill=1)
        cv.set(mid[0] + s * 3, mid[1] + 2, 0)
    elif kind == "dots":
        cv.shade(m, 0.25)
        cv.shape(m, fill=None)
    elif kind == "smile":  # a mouth drawn on the cloth
        w = 4
        cv.line(curve((mid[0] - w, mid[1] + 1 - bend), (mid[0], mid[1] + 1 + 2 * bend + drop),
                      (mid[0] + w, mid[1] + 1 - bend)), thick=2)  # fmt: skip


@prop("bandit_bandana", replaces=("mouth", "nose"), wants={"at_y": (-1.0, 0.2)})
def _bandana(cv, f, r):
    s = r.side()
    kind = r.pick("kind", ("spots", "tone", "black", "stripes"))
    left, right = f.at(1, 19), f.at(30, 19)
    nose = f.at(15.5, 17)
    chin = f.at(15.5, 30)
    tip = (chin[0] + round(r.wave(1)), min(31, chin[1] + r.whole("hang", 1, 3) + round(2 * f.open)))
    cloth = poly_mask([left, nose, right, tip])
    cloth &= f.head | (cv._ys > f.cy + f.ry * 0.6)
    cv.px[grow(cloth) & (cv._ys < f.cy + f.ry * 0.6)] = 0
    cv.shape(cloth, fill=1 if kind == "black" else 0)
    inner = cloth & ~region(lambda p: p.shape(cloth, fill=None))
    xi, yi = cv._xs.astype(int), cv._ys.astype(int)
    if kind == "spots":
        cv.px[inner & (xi % 4 == 1) & (yi % 4 == 1)] = 1
        cv.px[inner & (xi % 4 == 3) & (yi % 4 == 3)] = 1
    elif kind == "tone":
        cv.shade(inner, 0.5)
    elif kind == "stripes":
        cv.px[inner & ((xi + yi) % 4 == 0)] = 1
    else:
        cv.px[inner & (xi % 4 == 1) & (yi % 4 == 1)] = 0
    mid = f.at(15.5, 23)
    fold = curve((mid[0] - 4, mid[1] - f.curve * 2), (mid[0], mid[1] + f.curve * 3),
                 (mid[0] + 4, mid[1] - f.curve * 2))  # fmt: skip
    cv.line(fold, ink=1, thick=2) if kind != "black" else cv.line(fold, ink=0)
    kx, ky = (right if s > 0 else left)
    kx = min(29, max(2, kx))
    cv.art(kx, ky, ".##.\n####\n####\n#..#\n#..#", anchor="centre")


PLASTER = ".#########.\n#..#.#.#..#\n#..##.##..#\n.#########."
PLASTER_SLANT = " ##     \n#..#    \n#..##   \n ##.##  \n  ##.## \n   ##..#\n    #..#\n     ## "


@prop("nose_plaster", replaces=("nose",))
def _plaster(cv, f, r):
    kind = r.pick("kind", ("across", "across", "slant", "cross"))
    x, y = f.at(15.5, 17)
    x += r.whole("off", -1, 1)
    flip = r.chance("flip")
    if kind == "across":
        art = PLASTER if f.sx > 0.85 else "\n".join(row[1:-1] for row in PLASTER.split("\n"))
        cv.art(x, y, art, anchor="centre", clear=1)
    else:
        cv.art(x, y, PLASTER_SLANT, anchor="centre", clear=1, flip=flip)
        if kind == "cross":
            cv.art(x, y, PLASTER_SLANT, anchor="centre", flip=not flip)
    if r.chance("sore", 0.3):  # it still smarts
        cv.line([(x + 6, y - 4), (x + 7, y - 5)])
        cv.line([(x + 7, y - 2), (x + 9, y - 2)])


@prop("clown_nose", replaces=("nose",))
def _clown_nose(cv, f, r):
    kind = r.pick("kind", ("black", "black", "black", "ring", "tone"))
    x, y = f.at(15.5, 17.5)
    rad = r.pick("rad", (3.2, 3.8, 4.4)) * min(1.0, f.sx + 0.1)
    honk = r.chance("honk", 0.35) and r.beat < 0.5
    rx, ry = (rad + 0.6, rad - 0.6) if honk else (rad, rad)
    if r.chance("string", 0.3):
        for s in (-1, 1):
            on_head(cv, f, [(x, y), (f.cx + s * f.rx, y - 3)])
    cv.px[cv.ellipse_mask(x, y, rx + 1.1, ry + 1.1)] = 0
    m = cv.ellipse_mask(x, y, rx, ry)
    cv.shape(m, fill=1 if kind == "black" else 0)
    if kind == "tone":
        cv.shade(m & (cv._xs + cv._ys > x + y), 0.5)
        cv.shape(m, fill=None)
    if kind == "black":
        cv.set(x - 1, y - 1, 0)
        cv.set(x - 1, y - 2, 0) if rad > 3 else None
    elif kind == "ring":
        cv.arc(x, y, rx - 2, ry - 2, 180, 270)
    if honk:
        for s in (-1, 1):
            cv.line([(x + s * (rx + 2), y - 1), (x + s * (rx + 3), y - 2)])
            cv.line([(x + s * (rx + 2), y + 1), (x + s * (rx + 3), y + 2)])


WHISKERS = {
    "brush": ".#######.\n#########\n#########",
    "handlebar": "#..###.###..#\n.###########.\n..####.####..",
    "wide": "..###.###..\n###########\n##.......##",
}


@prop("false_nose_moustache", replaces=("glasses", "nose", "brows"))
def _false_nose(cv, f, r):
    rad = lens_r(f, 5)
    for s, x, y, _ in eyes(f):
        cv.oval(x, y, rad, rad, fill=None)
        lift = round((f.raise_l if s < 0 else f.raise_r) * 1.5)
        top = y - rad - 1 - lift
        cv.line([(x - s * 3, top), (x + s * 3, top - 1)], thick=2)
    arms(cv, f, rad)
    (_, xl, yl, _), (_, xr, yr, _) = eyes(f)
    mx, my = (xl + xr) // 2, (yl + yr) // 2
    long = r.whole("nose", 5, 7)
    wide = r.pick("nose wide", (2, 2.6, 3.2))
    nose = cv.ellipse_mask(mx + 0.5, my + long - wide, wide, wide)
    nose |= poly_mask([(mx - 0.5, my - 2), (mx + 1.5, my - 2), (mx + 0.5 + wide, my + long - wide),
                       (mx + 0.5 - wide, my + long - wide)])  # fmt: skip
    cv.shape(nose)
    cv.px[nose & (cv._ys < my - 1.5)] = 0
    kind = r.pick("whiskers", sorted(WHISKERS))
    cv.art(mx + 0.5, my + long + 1.5, WHISKERS[kind], anchor="centre")
