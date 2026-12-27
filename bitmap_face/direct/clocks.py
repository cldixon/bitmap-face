"""
How long ago this word and this turn began, and how soon the next ones do.

Recorded mouths open a moment before a word. Told only which words are near, a face has to
guess when; these four counts, in frames up to `LONGEST`, say it:

    word   since the current word began, whoever is saying it
    next   until the person's own next word
    until  until they start or stop talking
    since  since they started or stopped

All come from the word tracks, and a written reply has them before it is spoken.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.direct.model import LONGEST
from bitmap_face.motion.words import MINE


def _since(event: np.ndarray) -> np.ndarray:
    """Frames since the last True, 0 on it; LONGEST before there has been one."""
    at = np.where(event, np.arange(len(event)), -LONGEST)
    return np.minimum(np.arange(len(event)) - np.maximum.accumulate(at), LONGEST)


def clocks(now: np.ndarray, who: np.ndarray, talk: np.ndarray, start=(0,), length=None):
    """(frames,) tracks of one or more segments -> (frames, 4) uint8. No count crosses a segment."""
    n = len(now)
    length = [n] if length is None else length
    first = np.zeros(n + 1, bool)
    first[np.asarray(start)] = first[np.asarray(start) + np.asarray(length)] = True
    first = first[:n]
    word = np.r_[True, now[1:] != now[:-1]] & (now > 0)
    turn = np.r_[False, talk[1:] != talk[:-1]] & ~first
    inside = _since(first)  # how far back a count may look
    ends = np.r_[first[1:], True]
    left = _since(ends[::-1])[::-1]  # frames to the segment's last
    out = np.empty((n, 4), np.uint8)
    out[:, 0] = np.where(_since(word) <= inside, _since(word), LONGEST)
    out[:, 3] = np.where(_since(turn) <= inside, _since(turn), LONGEST)
    for i, event in ((1, word & (who == MINE)), (2, turn)):
        # The event strictly after this frame: count back from it, then step off the frame itself.
        later = np.r_[_since(event[::-1])[::-1][1:], LONGEST]
        later = np.minimum(later + 1, LONGEST)
        out[:, i] = np.where(later <= left, later, LONGEST)
    return out
