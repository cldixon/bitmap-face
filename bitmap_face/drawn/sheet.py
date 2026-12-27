"""
Look at a theme, and check that its drawings behave.

    python -m bitmap_face.drawn.sheet hands --out /tmp/hands.png
    python -m bitmap_face.drawn.sheet hands --only wave,point --out /tmp/two.png

One row per drawing: the plain expression, then other people, expressions and
sizes, then four moments of a short clip (after the gap).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from bitmap_face.drawn import kit
from bitmap_face.wide import sample
from bitmap_face.wide.motion import talk
from bitmap_face.wide.space import BASE

STILLS, FRAMES = 9, 4


def host(d: kit.Drawing, rng: np.random.Generator):
    """A face to draw on. Mostly without other props, which would hide the drawing."""
    f = sample.face(rng)
    if rng.random() < 0.8:
        f = f.with_(symbol="none", glasses="none", tears=0.0, sweat=0.0)
    if rng.random() < 0.6:
        f = f.with_(hat="none")
    return f


def row(d: kit.Drawing, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = [kit.render(d, BASE, seed), kit.render(d, BASE.with_(curve=0.8, open=0.5), seed + 1)]
    out += [kit.render(d, host(d, rng), seed + 2 + i) for i in range(STILLS - 2)]
    clip = talk(BASE.with_(curve=0.4))
    out += [
        kit.render(d, clip[len(clip) * i // FRAMES], seed, beat=i / FRAMES) for i in range(FRAMES)
    ]
    return out


def problems(d: kit.Drawing) -> list[str]:
    """What a machine can tell is wrong with a drawing."""
    out, rng = [], np.random.default_rng(7)
    start, seen, same = time.perf_counter(), set(), 0
    for i in range(24):
        f = host(d, rng)
        try:
            a = kit.render(d, f, i, beat=i / 24)
        except Exception as e:  # noqa: BLE001 -- the report is the point
            return [f"fails on some faces: {type(e).__name__}: {e}"]
        if a.shape != (32, 32) or not np.isin(a, (0, 1)).all():
            return ["does not give a 32x32 picture of 0s and 1s"]
        same += np.array_equal(a, kit.render(None, kit.fit(d, f, i)))
        seen.add(kit.render(d, BASE, i).tobytes())
        if not 40 < a.sum() < 850:
            out.append(f"nearly empty or nearly solid ({a.sum()} ink pixels)")
    if same > 2:
        out.append(f"changes nothing on {same} of 24 faces")
    if len(seen) < 3:
        out.append(f"only {len(seen)} different pictures of the plain face in 24 seeds")
    still = kit.render(d, BASE, 1)
    faces = {kit.render(d, BASE.with_(**k), 1).tobytes() for k in (
        {"curve": 0.9, "open": 0.6}, {"curve": -0.9}, {"open_l": 0.0, "open_r": 0.0}, {"at_x": 0.6, "head_w": 0.5},
    )} - {still.tobytes()}  # fmt: skip
    if not faces:
        out.append("ignores the expression and the pose")
    ms = (time.perf_counter() - start) / 72 * 1000
    if ms > 12:
        out.append(f"slow: {ms:.0f} ms a picture")
    return sorted(set(out))


def draw(drawings: list[kit.Drawing], path: str, scale: int = 4, seed: int = 0) -> None:
    pad, left = 3, 34
    cell = 32 + pad
    w = left + cell * (STILLS + FRAMES) + 8
    im = np.full((len(drawings) * cell + pad, w), 150, np.uint8)
    for i, d in enumerate(drawings):
        for j, a in enumerate(row(d, seed)):
            x = left + j * cell + (8 if j >= STILLS else 0)
            im[pad + i * cell :, x:][:32, :32] = 255 * (1 - a)
    big = Image.fromarray(im.repeat(scale, 0).repeat(scale, 1))
    pen = ImageDraw.Draw(big)
    for i, d in enumerate(drawings):
        pen.text((4, (pad + i * cell + 12) * scale), d.name[:22], fill=0)
    big.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("theme")
    ap.add_argument("--only", default="", help="comma-separated names")
    ap.add_argument("--out", default="/tmp/sheet.png")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=int, default=4)
    a = ap.parse_args()
    ds = list(kit.load(a.theme).values())
    if a.only:
        ds = [d for d in ds if d.name in a.only.split(",")]
    bad = {d.name: p for d in ds if (p := problems(d))}
    draw(ds, a.out, a.scale, a.seed)
    print(f"{len(ds)} drawings -> {a.out}")
    for n, p in bad.items():
        print(f"  {n}: {'; '.join(p)}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
