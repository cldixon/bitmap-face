"""
Recorded faces and head turns -> the knobs of `wide.space`, at 15 frames a second.

The recordings (Meta's Seamless Interaction, CC BY-NC 4.0) are not in this
repository and must not be: they are of real people. Each is one `.npz` with
`fau`, `gaze`, `head`, `valid` and `word_time` at 30 frames a second.

The directions are not documented, so they were read off the videos, as the
viewer sees them. `gaze` is (left, up), so both flip. `head` is degrees of (chin
down, turned to the viewer's right, top leaning to the viewer's left).

People differ in how strongly each unit fires, so faces are scaled to the person's
own range: over all their recordings where there are several (`person_range`), since
someone sullen for a whole recording looks ordinary measured against that recording
alone. Head turns are left in degrees, measured from the usual posture in the
recording, because the camera moves between them. Unusable frames are cut, never bridged: a recording becomes one or more
segments, and nothing downstream sees a jump the person did not make.
"""

from __future__ import annotations

import numpy as np

AU = (  # noqa: SIM905
    "InnerBrowRaiser OuterBrowRaiser BrowLowerer UpperLidRaiser CheekRaiser LidTightener "
    "NoseWrinkler UpperLipRaiser LipCornerPuller CheekPuffer Dimpler LipCornerDepressor "
    "LowerLipDepressor ChinRaiser LipPuckerer LipStretcher LipFunneler LipTightener LipPressor "
    "LipsParts JawDrop LipSuck JawSideways EyesClosed"
).split()
#: The knobs that move. The rest belong to the character and hold still.
MOVING = (
    "open_l",
    "open_r",
    "gaze_x",
    "gaze_y",
    "lid_bottom",
    "raise_l",
    "raise_r",
    "tilt_l",
    "tilt_r",
    "curve",
    "open",
    "width",
    "turn_x",
    "turn_y",
    "tilt",
)
#: Degrees of yaw, pitch and roll that push their knob to its end. Well short of what
#: a neck can do: a head this small moves a pixel at a time, and small nods should show.
REACH = (18.0, 14.0, 15.0)
FPS = 15
MIN_SECONDS = 4


def _c01(x):
    return np.clip(x, 0, 1)


def _c11(x):
    return np.clip(x, -1, 1)


def _smooth(x: np.ndarray) -> np.ndarray:
    """Light three-frame smoothing down the first axis, enough to drop tracker noise."""
    p = np.concatenate([x[:1], x, x[-1:]])
    return 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]


def segments(valid: np.ndarray, shortest: int) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.r_[0, valid.astype(np.int8), 0]))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= shortest]


def _lid_base(closed: np.ndarray, window: int = 45) -> np.ndarray:
    """The slow level under the blinks: EyesClosed also rises when someone looks down."""
    p = np.pad(closed, (window // 2, window - 1 - window // 2), mode="edge")
    return np.percentile(np.lib.stride_tricks.sliding_window_view(p, window), 30, axis=1)


PERCENTILES = (20, 10, 50, 98, 99)


def person_range(faus: list[np.ndarray]) -> np.ndarray:
    """(5, 24) percentiles of each unit over a person's usable frames, recordings weighted alike."""
    least = min(map(len, faus))
    some = [f[np.linspace(0, len(f) - 1, min(len(f), max(least, 600))).astype(int)] for f in faus]
    return np.percentile(np.concatenate(some).astype(np.float32), PERCENTILES, axis=0)


def to_knobs(
    fau, gaze, head, valid, word_time, span: np.ndarray | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    One recording -> [(knobs (n, 15), talking (n,) bool)] at 15 fps, a pair per segment.
    `span` is the person's range; without it the recording is its own.
    """
    cuts = segments(valid, MIN_SECONDS * 30)
    if not cuts:
        return []
    fau, gaze, head = (x.astype(np.float32) for x in (fau, gaze, head))
    talking = np.zeros(len(valid), bool)
    for a, b in word_time:  # a gap under 0.3 s between words is still talking
        talking[max(0, int((a - 0.15) * 30)) : max(0, int((b + 0.15) * 30))] = True
    parts = [
        (_smooth(fau[a:b]), _smooth(gaze[a:b]), _smooth(head[a:b]), fau[a:b, 23]) for a, b in cuts
    ]
    every, looks, heads = (np.concatenate([p[i] for p in parts]) for i in range(3))
    if span is None:
        span = np.percentile(every, PERCENTILES, axis=0)
    lo20, lo10, lo50, hi98, hi99 = span
    mid = np.median(looks, axis=0)
    reach = np.maximum(np.percentile(np.abs(looks - mid), 97, axis=0), 1e-3)
    posture = np.median(heads, axis=0)
    out = []
    for (a, b), (f, g, h, closed) in zip(cuts, parts):

        def n(name, lo=lo20, hi=hi99, f=f):
            i = AU.index(name)
            return _c01((f[:, i] - lo[i]) / max(hi[i] - lo[i], 1e-3))

        base = _lid_base(closed)
        # Cubed: a lid halfway down is a squint or a glance at the floor, not a blink.
        blink = _c01((closed - base) / np.maximum(1.8 - base, 0.3))
        opened = _c01(
            0.7 + 0.3 * n("UpperLidRaiser") - 0.15 * n("LidTightener") - 0.18 * _c01(base / 1.5)
        ) * (1 - blink**3)
        inner, outer, low = n("InnerBrowRaiser"), n("OuterBrowRaiser"), n("BrowLowerer")
        brow = _c11(0.5 * inner + 0.5 * outer - 0.6 * low)
        smile = n("LipCornerPuller")
        look = _c11((g - mid) / reach)
        pitch, yaw, roll = (h - posture).T
        frown = _c11(low - 0.8 * inner * (1 - outer))
        k = np.stack(
            [
                opened,
                opened,
                -look[:, 0],
                -look[:, 1],
                0.7 * n("CheekRaiser"),
                brow,
                brow,
                frown,
                frown,
                _c11(smile - 0.8 * n("LipCornerDepressor", lo50)),
                0.8 * n("JawDrop", lo10, hi98),
                _c01(0.5 + 0.3 * smile + 0.2 * n("LipStretcher") - 0.35 * n("LipPuckerer")),
                _c11(yaw / REACH[0]),
                _c11(pitch / REACH[1]),
                _c11(-roll / REACH[2]),
            ],
            axis=1,
        )
        m = (b - a) // 2 * 2
        pairs = k[:m].reshape(-1, 2, k.shape[1])
        half = pairs.mean(1)
        # Averaging would soften a blink of two or three frames and its low point would
        # stretch every blink, so go between them.
        half[:, :2] = (half[:, :2] + pairs[:, :, :2].min(1)) / 2
        out.append((half, talking[a : a + m : 2]))
    return out
