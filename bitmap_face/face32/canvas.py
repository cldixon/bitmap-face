"""
1-bit raster primitives.

Coordinates are pixel indices: pixel (x, y) has its centre at (x, y), so the
middle of a 32-pixel canvas is 15.5. Strokes are traced as polylines and then
cleaned the way pixel artists clean a line by hand -- an L-shaped corner on a
one-pixel curve reads as a bump, so the elbow pixel is dropped. That one rule is
most of the difference between "rasterised" and "drawn".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np

Point = tuple[float, float]


class Canvas:
    def __init__(self, size: int = 32) -> None:
        self.size = size
        self.px = np.zeros((size, size), dtype=np.uint8)
        ys, xs = np.mgrid[0:size, 0:size]
        self._xs = xs.astype(np.float64)
        self._ys = ys.astype(np.float64)

    # -- single pixels -------------------------------------------------------

    def set(self, x: int, y: int, value: int = 1) -> None:
        if 0 <= x < self.size and 0 <= y < self.size:
            self.px[y, x] = value

    # -- regions -------------------------------------------------------------

    def mask(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """Evaluate a predicate at every pixel centre."""
        return fn(self._xs, self._ys).astype(bool)

    def fill(self, mask: np.ndarray, value: int = 1) -> None:
        self.px[mask] = value

    def ellipse_mask(self, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
        rx, ry = max(rx, 1e-3), max(ry, 1e-3)
        return self.mask(lambda x, y: ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0)

    # -- strokes -------------------------------------------------------------

    def stroke(self, points: Iterable[Point], thick: int = 1) -> None:
        for x, y in trace(points):
            self.set(x, y)
            if thick > 1:
                self.set(x, y + 1)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, steps: int = 96) -> None:
        pts = [
            (
                cx + rx * math.cos(2 * math.pi * i / steps),
                cy + ry * math.sin(2 * math.pi * i / steps),
            )
            for i in range(steps + 1)
        ]
        self.stroke(pts)


def _line(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Bresenham, endpoints included."""
    out = []
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    while True:
        out.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return out
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def trace(points: Iterable[Point]) -> list[tuple[int, int]]:
    """A polyline as connected pixels, with duplicate pixels and L-elbows removed."""
    path: list[tuple[int, int]] = []
    prev = None
    for x, y in points:
        p = (round(x), round(y))
        if prev is None:
            path.append(p)
        elif p != prev:
            path.extend(_line(*prev, *p)[1:])
        prev = p
    return pixel_perfect(path)


def pixel_perfect(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Drop the elbow of every L: a pixel whose neighbours in the path touch diagonally."""
    dedup: list[tuple[int, int]] = []
    for p in path:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(dedup):
        if 0 < i < len(dedup) - 1 and out:
            a, c = out[-1], dedup[i + 1]
            if abs(a[0] - c[0]) == 1 and abs(a[1] - c[1]) == 1:
                i += 1
                continue
        out.append(dedup[i])
        i += 1
    return out
