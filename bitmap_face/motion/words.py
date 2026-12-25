"""
Timed transcripts -> what a language model is given to read, and which of its
states each face frame hears.

A recorded conversation is written as a chat seen from one side: the person
whose face is being learned is the assistant, the other person is the user. That
is how the model meets its own replies later. Each word is then one row: the
hidden state of the word's last token, so the row knows the whole word and
everything before it, and nothing after.

Every frame points at rows:

    now   the last word anyone has started saying
    soon  the last word this person will have started LEAD seconds from now
    who   whose word `now` is: 0 nobody's yet, 1 their own, 2 the other person's

Only a person's own words are seen ahead. A reply is written before it is spoken,
so its face can know what is coming; what the other person will say, it cannot.

Row 0 means no word. The transcripts are of real people and stay out of this
repository.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from bitmap_face.motion.knobs import FPS

LEAD = 1.5
PAUSE = 0.8  # seconds of silence that end an utterance
NOBODY, MINE, THEIRS = 0, 1, 2
ROLES = {MINE: "assistant", THEIRS: "user"}


def utterances(words: Sequence[str], times: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges of words said in one go: cut after a sentence or at a pause."""
    out, a = [], 0
    for i in range(1, len(words) + 1):
        if (
            i == len(words)
            or words[i - 1].endswith((".", "?", "!"))
            or times[i, 0] - times[i - 1, 1] > PAUSE
        ):
            out.append((a, i))
            a = i
    return out


def as_chat(
    mine: Sequence[str], mine_at: np.ndarray, theirs: Sequence[str], theirs_at: np.ndarray
) -> tuple[str, np.ndarray]:
    """
    Both sides' words -> a ChatML text, and where each word ends in it
    (their characters' end offsets: all of `mine`, then all of `theirs`).

    Whole utterances are ordered by when they begin, so a "yeah" in the middle of
    a sentence does not split it.
    """
    said = [(mine_at[a, 0], MINE, a, b) for a, b in utterances(mine, mine_at)]
    said += [(theirs_at[a, 0], THEIRS, a, b) for a, b in utterances(theirs, theirs_at)]
    text, last = "", NOBODY
    ends = np.zeros(len(mine) + len(theirs), np.int64)
    for _, who, a, b in sorted(said):
        if who != last:
            text += ("<|im_end|>\n" if last else "") + f"<|im_start|>{ROLES[who]}\n"
            glue = ""
        for i in range(a, b):
            text += glue + str((mine if who == MINE else theirs)[i])
            ends[i if who == MINE else len(mine) + i] = len(text)
            glue = " "
        last = who
    return text, ends


def last_tokens(ends: np.ndarray, offsets: Sequence[tuple[int, int]]) -> np.ndarray:
    """The token holding each word's last character."""
    return np.searchsorted([b for _, b in offsets], ends, side="left")


def heard(
    seconds: np.ndarray, mine_at: np.ndarray, theirs_at: np.ndarray, first_row: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(now, soon, who) for frames at `seconds`; rows run from `first_row`, own words first."""

    def latest(starts, t):
        return np.searchsorted(starts, t, side="right") - 1

    a, b = np.maximum.accumulate(mine_at[:, 0]), np.maximum.accumulate(theirs_at[:, 0])
    i, j = latest(a, seconds), latest(b, seconds)
    ta = np.where(i >= 0, a[i] if len(a) else 0, -np.inf)
    tb = np.where(j >= 0, b[j] if len(b) else 0, -np.inf)
    own = (i >= 0) & (ta >= tb)
    other = (j >= 0) & ~own
    now = np.where(own, first_row + i, np.where(other, first_row + len(a) + j, 0))
    k = latest(a, seconds + LEAD)
    soon = np.where(k >= 0, first_row + k, 0)
    who = np.where(own, MINE, np.where(other, THEIRS, NOBODY))
    return now.astype(np.int32), soon.astype(np.int32), who.astype(np.uint8)


def spoken_at(words: Sequence[str], start: float = 0.0) -> np.ndarray:
    """Plausible (begin, end) seconds for a written reply: by length, pausing at punctuation."""
    t, out = start, []
    for w in words:
        d = 0.12 + 0.045 * len(w)
        out.append((t, t + d))
        t += d + (
            0.55 if w.endswith((".", "?", "!")) else 0.2 if w.endswith((",", ";", ":")) else 0.03
        )
    return np.array(out).reshape(-1, 2)


def talking(seconds: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Whether someone with these word times is speaking, by the rule `knobs.to_knobs` uses."""
    out = np.zeros(len(seconds), bool)
    for a, b in at:
        out |= (seconds >= a - 0.15) & (seconds < b + 0.15)
    return out


def script(
    mine: Sequence[str],
    theirs: Sequence[str],
    tokenize: Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]],
    seconds: float,
    quiet: float = 1.0,
) -> dict:
    """
    A written exchange laid out in time: they speak, a pause of `quiet`, then the reply.
    Rows count from 1. Returns token ids, the token of each row, and per-frame tracks.
    """
    b = spoken_at(theirs, 0.5)
    a = spoken_at(mine, (b[-1, 1] if len(b) else 0.0) + quiet)
    text, ends = as_chat(mine, a, theirs, b)
    ids, offsets = tokenize(text)
    t = np.arange(int(seconds * FPS)) / FPS
    now, soon, who = heard(t, a, b, 1)
    return {
        "ids": np.asarray(ids),
        "tokens": last_tokens(ends, offsets),
        "now": now,
        "soon": soon,
        "who": who,
        "talk": talking(t, a),
        "mine_at": a,
        "theirs_at": b,
    }
