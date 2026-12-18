"""
The teaching label set: what a labeller says, and what the face does about it.

`face32.emotions` names 23 expressions. They are a good *drawing* vocabulary and
an awkward *labelling* one, for three reasons:

- several are the same state at two strengths (happy/laughing, sad/crying,
  angry/furious, worried/afraid). A labeller asked to choose between them is
  really being asked for an intensity, so here each pair is one label whose
  intensity walks from the mild face through to the strong one;
- `wink` is a gesture, not a state -- nobody is "winking" for a sentence. It is
  a cue that pulses over a few tokens on top of whatever the state is;
- the states a face beside a chat sits in most are missing: attentive, curious,
  amused, sympathetic. They are defined here as mixtures of existing anchors.

So a teaching label is a path through knob space: a few stops, each a weighted
mixture of face32 expressions, reached at a given intensity. A weight may be
negative -- "the opposite of sleepy" is the only way to say "wide awake" with
the anchors there are. Nothing in `face32/` is edited; this module only reads
it.

The same file holds the two things built on the labels: the GoEmotions mapping
(free, comment-level supervision) and `track`, which turns labelled spans into
the per-token targets a head trains on -- shifted early by `lookahead` tokens so
the face anticipates the text, and slew-limited so it never jumps.

Token indices throughout are half-open: a span covers `start <= t < end`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from bitmap_face.face32.emotions import BY_NAME as FACE_BY_NAME
from bitmap_face.face32.emotions import NAMES as FACE_NAMES
from bitmap_face.face32.parts import NAMES as KNOB_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED, FaceParams

N_KNOBS = len(KNOB_NAMES)

_NEUTRAL = NEUTRAL.vector().astype(np.float64)
_LO = np.array([-1.0 if n in SIGNED else 0.0 for n in KNOB_NAMES])
_HI = np.ones(N_KNOBS)

#: How many tokens early the face starts moving toward a span.
DEFAULT_LOOKAHEAD = 4
#: The largest change in any one knob between consecutive tokens. Knobs span at
#: most 2.0 (signed ones), so the slowest possible transition takes 8 tokens;
#: neutral to any single anchor takes 4, which is the default lookahead.
DEFAULT_MAX_STEP = 0.25
#: Intensity assumed when a labeller gives none.
DEFAULT_INTENSITY = 0.6


# -- the labels ---------------------------------------------------------------

Mixture = Mapping[str, float]


@dataclass(frozen=True)
class TeachingLabel:
    name: str
    family: str
    #: Shown to the teacher model, so it is written for a labeller.
    description: str
    #: (intensity, mixture) in rising order; the last is at 1.0. Intensity 0 is
    #: always the neutral face, and the path is straight between stops.
    stops: tuple[tuple[float, Mixture], ...]
    #: Why the label is what it is, where that is not obvious.
    reason: str = ""

    @property
    def expressions(self) -> tuple[str, ...]:
        """The face32 expressions this label moves toward (positive weight)."""
        return self.expressions_up_to(1.0)

    def expressions_up_to(self, intensity: float) -> tuple[str, ...]:
        """The face32 expressions that contribute anything at or below `intensity`."""
        seen: dict[str, None] = {}
        previous = 0.0
        for at, mix in self.stops:
            if intensity > previous:
                seen.update(dict.fromkeys(n for n, w in mix.items() if w > 0))
            previous = at
        return tuple(seen)


def _one(
    name: str, family: str, description: str, expression: str | None = None, reason: str = ""
) -> TeachingLabel:
    return TeachingLabel(name, family, description, ((1.0, {expression or name: 1.0}),), reason)


TEACHING_LABELS: tuple[TeachingLabel, ...] = (
    TeachingLabel(
        "neutral",
        "rest",
        "nothing in particular; plain exposition",
        (),
        "the resting face, and the answer whenever no other label clearly applies",
    ),
    # -- chat states, missing from face32 and from emotion datasets alike -----
    TeachingLabel(
        "attentive",
        "engagement",
        "listening, taking in what the other person said",
        ((1.0, {"surprised": 0.3, "sleepy": -0.4, "happy": 0.4}),),
        "new: wide-awake eyes and lifted brows -- `surprised` plus the *opposite* of "
        "`sleepy`, which also keeps the mouth shut -- with a trace of `happy` so "
        "listening reads as open rather than startled",
    ),
    TeachingLabel(
        "curious",
        "engagement",
        "interested and wanting to know more; asking a real question",
        ((1.0, {"confused": 0.5, "surprised": 0.2, "sleepy": -0.3, "happy": 0.35}),),
        "new: the one raised brow and sideways look of `confused` without its frown "
        "-- `happy` levels the mouth, `surprised` and anti-`sleepy` open the eyes",
    ),
    _one("thinking", "cognitive", "working something out; searching for the answer"),
    _one("confused", "cognitive", "does not follow; something does not add up"),
    TeachingLabel(
        "amused",
        "play",
        "finds it funny; wry, teasing, or about to make a joke",
        ((1.0, {"smug": 0.6, "happy": 0.55}),),
        "new: a one-sided smile under a lifted brow. `smug` alone reads as contempt, "
        "`laughing` is the joke already told; the smirk is the state before it",
    ),
    # -- joy ------------------------------------------------------------------
    TeachingLabel(
        "joy",
        "joy",
        "pleased, glad, approving; at full strength, laughing",
        ((0.6, {"happy": 1.0}), (1.0, {"laughing": 1.0})),
        "happy and laughing are one state at two strengths: full `happy` by 0.6, then "
        "on to `laughing`",
    ),
    _one("excited", "joy", "eager, thrilled, energised"),
    _one(
        "warm",
        "joy",
        "affection, gratitude, admiration directed at someone",
        "adoring",
        "`adoring` under a name a labeller will reach for when the text says thanks",
    ),
    _one(
        "content",
        "joy",
        "at ease, relieved, satisfied",
        reason="kept apart from joy: the eyes close, which is relief rather than delight",
    ),
    # -- sadness --------------------------------------------------------------
    TeachingLabel(
        "sympathetic",
        "sadness",
        "caring about someone else's trouble; gentle concern, an apology",
        ((1.0, {"sad": 0.5, "worried": 0.25, "happy": 0.4}),),
        "new: the raised inner brows of `sad` and `worried` over a mouth that `happy` "
        "holds level -- concern for someone, not distress of one's own",
    ),
    TeachingLabel(
        "sadness",
        "sadness",
        "disappointed, sorry, sad; at full strength, crying",
        ((0.6, {"sad": 1.0}), (1.0, {"crying": 1.0})),
        "sad and crying are one state at two strengths",
    ),
    _one(
        "pained",
        "sadness",
        "wincing; something hurts or is hard to watch",
        reason="not an intensity of sadness: gritted teeth, no tears",
    ),
    # -- anger ----------------------------------------------------------------
    TeachingLabel(
        "anger",
        "anger",
        "annoyed, irritated, angry; at full strength, furious",
        ((0.6, {"angry": 1.0}), (1.0, {"furious": 1.0})),
        "angry and furious are one state at two strengths",
    ),
    _one("determined", "anger", "resolved, firm, getting on with it"),
    # -- fear, surprise, disgust ----------------------------------------------
    TeachingLabel(
        "fear",
        "fear",
        "uneasy, nervous, worried; at full strength, afraid",
        ((0.5, {"worried": 1.0}), (1.0, {"afraid": 1.0})),
        "worried and afraid are a fourth intensity pair, by the same argument as the "
        "three the review named",
    ),
    _one("surprise", "surprise", "did not expect that; a realisation", "surprised"),
    _one("disgust", "disgust", "revolted, finds it distasteful", "disgusted"),
    # -- contempt -------------------------------------------------------------
    _one("skeptical", "contempt", "doubtful, unconvinced, disapproving"),
    _one("smug", "contempt", "pleased with itself; proud"),
    # -- low energy, self-conscious -------------------------------------------
    _one("bored", "low", "uninterested, going through the motions"),
    _one("sleepy", "low", "tired, winding down"),
    _one("embarrassed", "self-conscious", "sheepish, caught out, awkward"),
)

LABELS: tuple[str, ...] = tuple(t.name for t in TEACHING_LABELS)
BY_NAME: dict[str, TeachingLabel] = {t.name: t for t in TEACHING_LABELS}
LABEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
NEUTRAL_LABEL = "neutral"


# -- cues ---------------------------------------------------------------------


@dataclass(frozen=True)
class Cue:
    name: str
    description: str
    #: Added on top of the span's own face, in knob space.
    mixture: Mixture
    #: If set, the cue lasts only this many tokens from the span's start: a
    #: gesture. If None it holds for the whole span: a colouring.
    pulse: int | None = None


CUES: tuple[Cue, ...] = (
    Cue(
        "about to joke",
        "a joke or tease is coming; the punchline has not landed yet",
        {"smug": 0.4},
    ),
    Cue(
        "uncertain",
        "hedging; not sure this is right",
        {"confused": 0.35},
    ),
    Cue(
        "wink",
        "a wink at the start of the span: a shared joke, not meant literally",
        {"wink": 1.0},
        pulse=4,
    ),
)
CUE_NAMES: tuple[str, ...] = tuple(c.name for c in CUES)
CUE_BY_NAME: dict[str, Cue] = {c.name: c for c in CUES}
#: Index 0 is "no cue", so a cue target is an ordinary class index.
CUE_INDEX: dict[str | None, int] = {None: 0} | {c.name: i + 1 for i, c in enumerate(CUES)}


# -- labels -> knobs ----------------------------------------------------------


def _delta(mix: Mixture) -> np.ndarray:
    """A mixture as an offset from the neutral face."""
    out = np.zeros(N_KNOBS)
    for name, weight in mix.items():
        out += weight * (FACE_BY_NAME[name].anchor.vector().astype(np.float64) - _NEUTRAL)
    return out


_STOPS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    t.name: (
        np.array([0.0] + [at for at, _ in t.stops]),
        np.stack([np.zeros(N_KNOBS)] + [_delta(mix) for _, mix in t.stops]),
    )
    for t in TEACHING_LABELS
}
_CUE_DELTA: dict[str, np.ndarray] = {c.name: _delta(c.mixture) for c in CUES}


def _label_delta(label: str, intensity: float) -> np.ndarray:
    at, deltas = _STOPS[label]
    if len(at) == 1:
        return deltas[0]
    i = float(np.clip(intensity, 0.0, 1.0))
    hi = int(np.clip(np.searchsorted(at, i, side="left"), 1, len(at) - 1))
    lo = hi - 1
    w = (i - at[lo]) / (at[hi] - at[lo])
    return deltas[lo] + (deltas[hi] - deltas[lo]) * w


def knobs(label: str, intensity: float = 1.0, cue: str | None = None) -> np.ndarray:
    """The 26 knob values for a teaching label at an intensity, clipped to knob range."""
    if label not in BY_NAME:
        raise KeyError(f"not a teaching label: {label!r}")
    delta = _label_delta(label, intensity)
    if cue is not None:
        delta = delta + _CUE_DELTA[cue]
    return np.clip(_NEUTRAL + delta, _LO, _HI).astype(np.float32)


def face(label: str, intensity: float = 1.0, cue: str | None = None) -> FaceParams:
    """The same thing as a FaceParams, ready for `face32.parts.render`."""
    return FaceParams.from_vector(knobs(label, intensity, cue))


def knobs_from_mixture(
    weights: Sequence[float], intensity: float, cue_weights: Sequence[float] | None = None
) -> np.ndarray:
    """
    What a classifier head's output means as a face.

    `weights` is a distribution over LABELS (it is normalised here); the face is
    the weighted sum of each label's offset from neutral at `intensity`. Weight
    on `neutral` therefore pulls the face toward rest.

    `cue_weights`, if given, is a distribution over `(None,) + CUE_NAMES` -- a
    cue head's output -- and each cue's offset is added in proportion, as
    `knobs` adds one. A one-hot mixture and a one-hot cue give exactly
    `knobs(label, intensity, cue)`.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(LABELS),):
        raise ValueError(f"expected {len(LABELS)} weights, got shape {w.shape}")
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    w = w / w.sum()
    delta = sum(w[i] * _label_delta(name, intensity) for i, name in enumerate(LABELS))
    if cue_weights is not None:
        c = np.asarray(cue_weights, dtype=np.float64)
        if c.shape != (len(CUES) + 1,):
            raise ValueError(f"expected {len(CUES) + 1} cue weights, got shape {c.shape}")
        if (c < 0).any() or not np.isfinite(c).all() or c.sum() <= 0:
            raise ValueError("cue weights must be finite, non-negative and not all zero")
        c = c / c.sum()
        delta = delta + sum(c[i + 1] * _CUE_DELTA[cue.name] for i, cue in enumerate(CUES))
    return np.clip(_NEUTRAL + delta, _LO, _HI).astype(np.float32)


# -- GoEmotions ---------------------------------------------------------------

#: The 28 GoEmotions labels in the order of the official `emotions.txt`; a
#: label id in the TSVs is an index into this.
GOEMOTIONS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)


@dataclass(frozen=True)
class FaceTarget:
    label: str
    intensity: float


def _t(label: str, intensity: float) -> FaceTarget:
    return FaceTarget(label, intensity)


#: Every GoEmotions label as a teaching label and a prior intensity. GoEmotions
#: has no intensity annotation, but it does have its own intensity pairs
#: (annoyance/anger, nervousness/fear, sadness/grief), and those land on the
#: same teaching label at different strengths.
GOEMOTIONS_TO_FACE: dict[str, FaceTarget] = {
    "admiration": _t("warm", 0.5),
    "amusement": _t("amused", 0.7),
    "anger": _t("anger", 0.8),
    "annoyance": _t("anger", 0.35),
    "approval": _t("joy", 0.3),
    "caring": _t("sympathetic", 0.7),
    "confusion": _t("confused", 0.7),
    "curiosity": _t("curious", 0.7),
    "desire": _t("excited", 0.4),
    "disappointment": _t("sadness", 0.35),
    "disapproval": _t("skeptical", 0.7),
    "disgust": _t("disgust", 0.8),
    "embarrassment": _t("embarrassed", 0.8),
    "excitement": _t("excited", 0.9),
    "fear": _t("fear", 0.9),
    "gratitude": _t("warm", 0.6),
    "grief": _t("sadness", 1.0),
    "joy": _t("joy", 0.6),
    "love": _t("warm", 0.9),
    "nervousness": _t("fear", 0.4),
    "optimism": _t("joy", 0.4),
    "pride": _t("smug", 0.5),
    "realization": _t("surprise", 0.4),
    "relief": _t("content", 0.7),
    "remorse": _t("sadness", 0.5),
    "sadness": _t("sadness", 0.6),
    "surprise": _t("surprise", 0.8),
    "neutral": _t("neutral", 0.0),
}

#: Teaching labels some GoEmotions label maps to, in LABELS order.
REACHABLE_LABELS: tuple[str, ...] = tuple(
    name for name in LABELS if any(t.label == name for t in GOEMOTIONS_TO_FACE.values())
)
#: Teaching labels GoEmotions can never supervise. These need the teacher.
UNREACHABLE_LABELS: tuple[str, ...] = tuple(n for n in LABELS if n not in REACHABLE_LABELS)


def unreachable_expressions(at_mapped_intensity: bool = False) -> tuple[str, ...]:
    """
    face32 expressions that GoEmotions supervision never touches.

    By default an expression counts as reached if a reachable teaching label
    uses it at any intensity. With `at_mapped_intensity` it must contribute at
    the prior intensity GoEmotions actually maps to -- stricter, because the
    strong end of an intensity pair (laughing, say) lies above every prior.
    """
    reached: set[str] = set()
    for target in GOEMOTIONS_TO_FACE.values():
        label = BY_NAME[target.label]
        if at_mapped_intensity:
            reached.update(label.expressions_up_to(target.intensity))
        else:
            reached.update(label.expressions)
    return tuple(n for n in FACE_NAMES if n not in reached)


def comment_target(goemotions_labels: Iterable[str | int]) -> tuple[np.ndarray, float]:
    """
    A GoEmotions annotation as a classifier target: (mixture over LABELS, intensity).

    A comment can carry several labels. Each maps to a teaching label; the
    mixture is uniform over the distinct teaching labels and the intensity is
    the mean prior of the non-neutral ones.
    """
    targets = [
        GOEMOTIONS_TO_FACE[GOEMOTIONS[g] if isinstance(g, (int, np.integer)) else g]
        for g in goemotions_labels
    ]
    if not targets:
        raise ValueError("a comment needs at least one label")
    mixture = np.zeros(len(LABELS), dtype=np.float32)
    for t in targets:
        mixture[LABEL_INDEX[t.label]] = 1.0
    mixture /= mixture.sum()
    felt = [t.intensity for t in targets if t.label != NEUTRAL_LABEL]
    return mixture, float(np.mean(felt)) if felt else 0.0


# -- spans --------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    """One stretch of tokens with one state. `start <= t < end`."""

    start: int
    end: int
    emotion: str
    intensity: float = DEFAULT_INTENSITY
    cue: str | None = None

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "emotion": self.emotion,
            "intensity": self.intensity,
            "cue": self.cue,
        }


def span_problems(spans: Sequence[Span], n_tokens: int) -> list[str]:
    """Everything wrong with a list of spans, in words. Empty means usable."""
    problems: list[str] = []
    usable: list[tuple[int, Span]] = []
    for i, s in enumerate(spans):
        where = f"span {i}"
        ok = True
        for name in ("start", "end"):
            v = getattr(s, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                problems.append(f"{where}: {name} must be an integer, got {v!r}")
                ok = False
        if ok and not 0 <= s.start < s.end <= n_tokens:
            problems.append(
                f"{where}: needs 0 <= start < end <= {n_tokens}, got [{s.start}, {s.end})"
            )
            ok = False
        if s.emotion not in BY_NAME:
            problems.append(f"{where}: unknown emotion {s.emotion!r}")
            ok = False
        i_ok = isinstance(s.intensity, (int, float, np.floating)) and not isinstance(
            s.intensity, bool
        )
        if not i_ok or not math.isfinite(s.intensity) or not 0.0 <= s.intensity <= 1.0:
            problems.append(f"{where}: intensity must be a number in 0..1, got {s.intensity!r}")
            ok = False
        if s.cue is not None and s.cue not in CUE_BY_NAME:
            problems.append(f"{where}: unknown cue {s.cue!r}")
            ok = False
        if ok:
            usable.append((i, s))
    usable.sort(key=lambda pair: (pair[1].start, pair[1].end))
    for (i, a), (j, b) in itertools.pairwise(usable):
        if b.start < a.end:
            problems.append(f"span {i} [{a.start}, {a.end}) overlaps span {j} [{b.start}, {b.end})")
    return problems


def validate_spans(spans: Sequence[Span], n_tokens: int) -> list[Span]:
    """The spans in order, or a ValueError naming every problem."""
    problems = span_problems(spans, n_tokens)
    if problems:
        raise ValueError("; ".join(problems))
    return sorted(spans, key=lambda s: s.start)


# -- spans -> per-token targets -----------------------------------------------


@dataclass(frozen=True)
class TokenTargets:
    """
    What the head is trained to say at each token, already shifted early.

    Row t describes the text at token `t + lookahead`: `label[t]` is the class,
    `intensity[t]` the regression target beside it, `cue[t]` an index into
    `(None,) + CUE_NAMES`. `knobs[t]` is the face those three mean, before any
    smoothing -- it steps where the labels step.
    """

    label: np.ndarray  # (T,) int64, index into LABELS
    intensity: np.ndarray  # (T,) float32
    cue: np.ndarray  # (T,) int64
    knobs: np.ndarray  # (T, 26) float32
    lookahead: int

    @property
    def mixture(self) -> np.ndarray:
        """(T, len(LABELS)) one-hot rows: the label as a distribution."""
        out = np.zeros((len(self.label), len(LABELS)), dtype=np.float32)
        out[np.arange(len(self.label)), self.label] = 1.0
        return out


def _check_lookahead(lookahead: int, n_tokens: int) -> None:
    if isinstance(lookahead, bool) or not isinstance(lookahead, (int, np.integer)) or lookahead < 0:
        raise ValueError(f"lookahead must be a non-negative integer, got {lookahead!r}")
    if isinstance(n_tokens, bool) or not isinstance(n_tokens, (int, np.integer)) or n_tokens < 0:
        raise ValueError(f"n_tokens must be a non-negative integer, got {n_tokens!r}")


def token_targets(
    spans: Sequence[Span], n_tokens: int, lookahead: int = DEFAULT_LOOKAHEAD
) -> TokenTargets:
    """
    Per-token class, intensity and cue targets, leading the text by `lookahead`.

    The state at token u is the span covering u, or neutral in a gap. The
    target at token t is the state at `t + lookahead`, so a span starting at s
    first appears in the targets at exactly `s - lookahead` (or at 0 if it
    starts sooner than that). Spans end early by the same amount. Past the end
    of the text the last token's state is held.
    """
    _check_lookahead(lookahead, n_tokens)
    ordered = validate_spans(spans, n_tokens)

    label = np.full(n_tokens, LABEL_INDEX[NEUTRAL_LABEL], dtype=np.int64)
    # float64 until the knobs are computed: 0.6 as a float32 is a hair over 0.6,
    # which is the wrong side of a stop.
    intensity = np.zeros(n_tokens, dtype=np.float64)
    cue = np.zeros(n_tokens, dtype=np.int64)
    for s in ordered:
        label[s.start : s.end] = LABEL_INDEX[s.emotion]
        # Neutral has no strength: whatever a labeller wrote beside it, the
        # head's intensity target there is 0.
        intensity[s.start : s.end] = 0.0 if s.emotion == NEUTRAL_LABEL else s.intensity
        if s.cue is not None:
            pulse = CUE_BY_NAME[s.cue].pulse
            stop = s.end if pulse is None else min(s.end, s.start + pulse)
            cue[s.start : stop] = CUE_INDEX[s.cue]

    if n_tokens:
        ahead = np.minimum(np.arange(n_tokens) + lookahead, n_tokens - 1)
        label, intensity, cue = label[ahead], intensity[ahead], cue[ahead]

    cue_names = (None,) + CUE_NAMES
    target = np.zeros((n_tokens, N_KNOBS), dtype=np.float32)
    cache: dict[tuple[int, float, int], np.ndarray] = {}
    for t in range(n_tokens):
        key = (int(label[t]), float(intensity[t]), int(cue[t]))
        if key not in cache:
            cache[key] = knobs(LABELS[key[0]], key[1], cue_names[key[2]])
        target[t] = cache[key]
    return TokenTargets(label, intensity.astype(np.float32), cue, target, int(lookahead))


def smooth(targets: np.ndarray, max_step: float = DEFAULT_MAX_STEP) -> np.ndarray:
    """
    Follow `targets` (T, K) without any value moving more than `max_step` a row.

    The follower heads straight for the current target and is slowed, not
    bent: when the distance is too great the whole step is scaled down, so the
    face moves along the line between two expressions -- the blends the
    autoencoder was trained on -- rather than having each knob arrive on its
    own schedule. It is causal: row t depends only on rows <= t, so the same
    filter can run at inference. It starts on the first target.
    """
    if not max_step > 0:
        raise ValueError(f"max_step must be positive, got {max_step!r}")
    x = np.asarray(targets, dtype=np.float64)
    out = np.empty_like(x)
    if len(x) == 0:
        return out.astype(np.float32)
    out[0] = x[0]
    for t in range(1, len(x)):
        d = x[t] - out[t - 1]
        far = float(np.abs(d).max())
        out[t] = x[t] if far <= max_step else out[t - 1] + d * (max_step / far)
    return out.astype(np.float32)


def track(
    spans: Sequence[Span],
    n_tokens: int,
    lookahead: int = DEFAULT_LOOKAHEAD,
    max_step: float = DEFAULT_MAX_STEP,
) -> np.ndarray:
    """
    Spans -> (n_tokens, 26) knob targets, one face per token.

    Two guarantees, both tested:

    - **lead**: the face is unmoved by a span until token `start - lookahead`
      and has begun moving at that token, exactly;
    - **smoothness**: no knob changes by more than `max_step` between
      consecutive tokens.

    With the defaults the face reaches any single anchor from neutral in four
    tokens, so it is fully formed as the span's first token arrives.
    """
    return smooth(token_targets(spans, n_tokens, lookahead).knobs, max_step)
