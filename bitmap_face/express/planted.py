"""
A planted signal: texts whose labels a causal head can read off exactly.

Real supervision cannot tell a broken pipeline from a hard problem -- a head
that scores badly on GoEmotions behind a random host might be wired wrong or
might simply have nothing to read. These texts remove the second possibility.
Every span is announced in the token stream by a marker word that names its
label, and closed by an end marker, and both markers sit `lookahead` tokens
*before* the thing they announce:

    token      ... the  zzjoy  of   and  to   in   it   zzend  a    is   on   at  ...
    position   ...  5     6    7    8    9   10   11    12    13   14   15   16
    span                                     [--- joy, tokens 10..15 ---]
    target     ...  n    joy  joy  joy  joy  joy  joy    n     n    n    n    n

With lookahead 4 the target at token t is the state of the text at t + 4
(`labels.token_targets`), so the target turns to joy at token 6 -- exactly
where the marker is -- and back at 12, where the end marker is. A head that
latches the last marker it saw is right at every token; a head that peeks at
the future would not need the markers, and a head that lags cannot be right at
the marker itself. With lookahead 0 the markers sit on the span's first token
and the first token after it.

The marker also fixes the intensity (one value per label), and one span in
four is announced by a `...wink` marker and carries the wink cue, which pulses
for four tokens: the head has to count.
"""

from __future__ import annotations

import numpy as np

from bitmap_face.express.cache import Item
from bitmap_face.express.labels import CUE_BY_NAME, LABELS, NEUTRAL_LABEL, Span

_FILLER = (
    "the of and to in it is was for on with as at by this that from or an be are not have "
    "but had they you which one all were when we there can more if out so up said what its "
    "about than into them only other time new some could these two may first then do any"
)
FILLER: tuple[str, ...] = tuple(_FILLER.split())
END = "zzend"
#: Labels that get planted: everything but neutral, which is what the gaps are.
PLANTED: tuple[str, ...] = tuple(n for n in LABELS if n != NEUTRAL_LABEL)
WINK = "wink"
MIN_SPAN = max(5, (CUE_BY_NAME[WINK].pulse or 0) + 1)


def marker(label: str, wink: bool = False) -> str:
    return f"zz{label}{WINK if wink else ''}"


def intensity_of(label: str) -> float:
    """The intensity a label is always planted at: five levels, 0.3 to 0.9."""
    return round(0.3 + 0.15 * (LABELS.index(label) % 5), 2)


def items(
    n: int,
    *,
    lookahead: int,
    seed: int = 0,
    words: tuple[int, int] = (28, 44),
    span: tuple[int, int] = (MIN_SPAN, 10),
    wink_rate: float = 0.25,
) -> list[Item]:
    """`n` planted texts. Spans are over words, and every word is one TinyHost token."""
    if span[0] < max(MIN_SPAN, lookahead + 1):
        raise ValueError("a span must outlast the look-ahead and the wink pulse")
    rng = np.random.default_rng(seed)
    out: list[Item] = []
    for number in range(n):
        n_words = int(rng.integers(words[0], words[1] + 1))
        text = [FILLER[i] for i in rng.integers(0, len(FILLER), n_words)]
        spans: list[Span] = []
        at = lookahead + int(rng.integers(0, 6))
        while True:
            length = int(rng.integers(span[0], span[1] + 1))
            end = at + length
            if end > n_words - 1:  # the end marker needs a word of its own at lookahead 0
                break
            label = PLANTED[int(rng.integers(0, len(PLANTED)))]
            wink = bool(rng.random() < wink_rate)
            text[at - lookahead] = marker(label, wink)
            text[end - lookahead] = END
            spans.append(Span(at, end, label, intensity_of(label), WINK if wink else None))
            at = end + 1 + int(rng.integers(0, 7))
        out.append(Item(" ".join(text), f"planted-{seed}-{number}", spans=tuple(spans)))
    return out
