"""
What the mouth does for the sounds of a word, and when.

Recorded jaws and lips follow the sounds inside a word about twice as closely as they follow
where words begin, so `DirectConfig.sounds` lets a face read them. A word is looked up in a
pronouncing dictionary (word -> its pronunciations in ARPAbet, as the package `cmudict` gives
it), or read by its letters, and its sounds share its time, a vowel taking twice a consonant's.
A written reply can be read this way before it is spoken, as recordings are.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

#: Sounds by what the mouth does. The last of the `SOUNDS` columns is being inside a word at all.
KINDS = {
    "wide": "AA AE AH AO AW AY",
    "mid": "EH ER EY OW OY",
    "narrow": "IY IH UH UW",
    "shut": "M B P",
    "lip": "F V",
    "round": "W R SH ZH CH JH",
    "rest": "D DH G HH K L N NG S T TH Y Z",
}
COLUMN = {sound: i for i, some in enumerate(KINDS.values()) for sound in some.split()}
SOUNDS = len(KINDS) + 1  # columns; `model.py` counts on it, and this file does without torch
LETTERS = {
    **dict.fromkeys("a", 0), **dict.fromkeys("eo", 1), **dict.fromkeys("iuy", 2),
    **dict.fromkeys("mbp", 3), **dict.fromkeys("fv", 4), **dict.fromkeys("wr", 5),
}  # fmt: skip
FINE = 4  # parts that a frame is cut into to share it among sounds


def sounds_of(word: str, dictionary: Mapping[str, Sequence[Sequence[str]]]) -> list:
    """(column, length) of each sound."""
    word = re.sub(r"[^a-z']", "", word.lower())
    if dictionary.get(word):
        return [(COLUMN[s.rstrip("012")], 2 if s[-1].isdigit() else 1) for s in dictionary[word][0]]
    parts = re.findall(r"[aeiouy]+|[^aeiouy']", word)
    return [(LETTERS.get(p[0], 6), 2 if p[0] in "aeiouy" else 1) for p in parts] or [(6, 1)]


def sounds(
    words: Sequence[str], times: np.ndarray, frames: int, fps: int, dictionary: Mapping
) -> np.ndarray:
    """(frames, SOUNDS) bytes: how much of each frame goes to each kind, 255 for all of it."""
    out, rate = np.zeros((frames * FINE, SOUNDS), np.float32), fps * FINE
    for word, (a, b) in zip(words, times):
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        b = max(b, a + 0.05)
        said = sounds_of(word, dictionary)
        ends = np.cumsum([0, *(size for _, size in said)])
        edges = np.rint((a + (b - a) * ends / ends[-1]) * rate).astype(int)
        for (column, _), i, j in zip(said, edges[:-1], edges[1:]):
            out[i : max(j, i + 1), column] = 1
        out[int(a * rate) : int(b * rate) + 1, -1] = 1
    return np.rint(out.reshape(frames, FINE, SOUNDS).mean(1) * 255).astype(np.uint8)
