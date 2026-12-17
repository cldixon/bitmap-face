"""
The label layer is where a mistake becomes training data, so it is pinned the
way the hex conversion is: the mapping is complete, the lead is exact, and the
smoothness bound is a bound.
"""

import itertools

import numpy as np
import pytest

from bitmap_face.express import labels as L
from bitmap_face.express.labels import Span, token_targets, track
from bitmap_face.face32.emotions import BY_NAME as FACE_BY_NAME
from bitmap_face.face32.emotions import NAMES as FACE_NAMES
from bitmap_face.face32.parts import NAMES as KNOB_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED, render

NEUTRAL_KNOBS = NEUTRAL.vector()


# -- the label set ------------------------------------------------------------


def test_label_names_are_unique_and_described() -> None:
    assert len(set(L.LABELS)) == len(L.LABELS)
    assert L.LABELS[0] == "neutral"
    assert all(t.description for t in L.TEACHING_LABELS)


def test_every_mixture_is_built_from_real_expressions_and_ends_at_full_intensity() -> None:
    for t in L.TEACHING_LABELS:
        if t.name == "neutral":
            assert t.stops == ()
            continue
        ats = [at for at, _ in t.stops]
        assert ats == sorted(set(ats)) and ats[0] > 0 and ats[-1] == 1.0, t.name
        for _, mix in t.stops:
            assert mix and set(mix) <= set(FACE_NAMES), t.name


def test_every_face_expression_is_used_and_wink_only_as_a_cue() -> None:
    used = {e for t in L.TEACHING_LABELS for e in t.expressions}
    assert used == set(FACE_NAMES) - {"wink"}
    assert "wink" in L.CUE_BY_NAME["wink"].mixture
    assert "wink" not in L.LABELS


def test_the_intensity_pairs_are_one_label_each() -> None:
    for label, mild, strong in [
        ("joy", "happy", "laughing"),
        ("sadness", "sad", "crying"),
        ("anger", "angry", "furious"),
        ("fear", "worried", "afraid"),
    ]:
        assert mild not in L.LABELS and strong not in L.LABELS
        stops = L.BY_NAME[label].stops
        assert np.allclose(L.knobs(label, stops[0][0]), FACE_BY_NAME[mild].anchor.vector())
        assert np.allclose(L.knobs(label, 1.0), FACE_BY_NAME[strong].anchor.vector())
        # half way to the first stop is the mild face at half strength
        half = FACE_BY_NAME[mild].at(0.5).vector()
        assert np.allclose(L.knobs(label, stops[0][0] / 2), half, atol=1e-6)


def test_the_missing_chat_states_exist() -> None:
    assert {"attentive", "curious", "amused", "sympathetic"} <= set(L.LABELS)


def test_zero_intensity_is_the_neutral_face_and_knobs_stay_in_range() -> None:
    lo = np.array([-1.0 if n in SIGNED else 0.0 for n in KNOB_NAMES])
    for name in L.LABELS:
        assert np.allclose(L.knobs(name, 0.0), NEUTRAL_KNOBS), name
        for i in (0.1, 0.35, 0.6, 0.85, 1.0):
            for cue in (None, *L.CUE_NAMES):
                k = L.knobs(name, i, cue)
                assert k.shape == (26,) and k.dtype == np.float32
                assert (k >= lo).all() and (k <= 1.0).all(), (name, i, cue)


def test_single_expression_labels_are_that_expression() -> None:
    for label, expression in [
        ("thinking", "thinking"),
        ("warm", "adoring"),
        ("surprise", "surprised"),
    ]:
        for i in (0.25, 0.5, 1.0):
            assert np.allclose(
                L.knobs(label, i), FACE_BY_NAME[expression].at(i).vector(), atol=1e-6
            )


def test_every_label_draws_a_face_of_its_own() -> None:
    faces = {name: render(L.face(name, 1.0)) for name in L.LABELS}
    for (a, fa), (b, fb) in itertools.combinations(faces.items(), 2):
        assert (fa != fb).sum() >= 6, f"{a} and {b} are nearly the same face"


def test_the_new_states_keep_their_mouths_shut() -> None:
    """A mixture that opens the mouth past the renderer's threshold reads as a gasp or a grin."""
    for name in ("attentive", "curious", "sympathetic", "amused"):
        assert L.face(name, 1.0).mouth_open < 0.15, name


def test_cues_change_the_face() -> None:
    for cue in L.CUE_NAMES:
        assert not np.allclose(L.knobs("neutral", 0.0, cue), NEUTRAL_KNOBS), cue
    assert L.face("neutral", 0.0, "wink").eye_open_r == 0.0
    assert L.face("neutral", 0.0, "wink").eye_open_l > 0.5


def test_unknown_label_is_an_error() -> None:
    with pytest.raises(KeyError):
        L.knobs("happy")  # a face32 name, not a teaching label


# -- GoEmotions ---------------------------------------------------------------


def test_all_28_goemotions_labels_map_to_a_teaching_label() -> None:
    assert len(L.GOEMOTIONS) == 28 and len(set(L.GOEMOTIONS)) == 28
    assert L.GOEMOTIONS[-1] == "neutral"
    assert set(L.GOEMOTIONS_TO_FACE) == set(L.GOEMOTIONS)
    for g, target in L.GOEMOTIONS_TO_FACE.items():
        assert target.label in L.BY_NAME, g
        assert 0.0 <= target.intensity <= 1.0, g
        assert (target.label == "neutral") == (g == "neutral"), g
        assert (target.intensity == 0.0) == (g == "neutral"), g


def test_goemotions_own_intensity_pairs_share_a_label_in_the_right_order() -> None:
    for mild, strong in [("annoyance", "anger"), ("nervousness", "fear"), ("sadness", "grief")]:
        a, b = L.GOEMOTIONS_TO_FACE[mild], L.GOEMOTIONS_TO_FACE[strong]
        assert a.label == b.label and a.intensity < b.intensity


def test_unreachable_labels_are_exactly_the_documented_ones() -> None:
    """If this changes, the report of what GoEmotions cannot teach has to change with it."""
    assert L.UNREACHABLE_LABELS == (
        "attentive",
        "thinking",
        "pained",
        "determined",
        "bored",
        "sleepy",
    )
    assert set(L.REACHABLE_LABELS) | set(L.UNREACHABLE_LABELS) == set(L.LABELS)
    assert len(L.REACHABLE_LABELS) == 17
    assert set(L.unreachable_expressions()) == {
        "determined", "thinking", "bored", "sleepy", "wink", "pained",
    }  # fmt: skip
    assert set(L.unreachable_expressions(at_mapped_intensity=True)) == {
        "determined", "thinking", "bored", "sleepy", "wink", "pained", "laughing",
    }  # fmt: skip


def test_comment_target_is_a_mixture_and_an_intensity() -> None:
    mix, intensity = L.comment_target(["annoyance", "anger"])
    assert mix[L.LABEL_INDEX["anger"]] == 1.0 and mix.sum() == 1.0
    assert intensity == pytest.approx((0.35 + 0.8) / 2)

    mix, intensity = L.comment_target([L.GOEMOTIONS.index("gratitude"), "neutral"])
    assert mix[L.LABEL_INDEX["warm"]] == 0.5 and mix[L.LABEL_INDEX["neutral"]] == 0.5
    assert intensity == pytest.approx(0.6)

    mix, intensity = L.comment_target(["neutral"])
    assert mix[0] == 1.0 and intensity == 0.0
    with pytest.raises(ValueError):
        L.comment_target([])


def test_a_one_hot_mixture_is_the_label_itself() -> None:
    for name in ("joy", "curious", "neutral"):
        w = np.zeros(len(L.LABELS))
        w[L.LABEL_INDEX[name]] = 3.0  # normalised inside
        assert np.allclose(L.knobs_from_mixture(w, 0.7), L.knobs(name, 0.7), atol=1e-6)
    half = np.zeros(len(L.LABELS))
    half[[L.LABEL_INDEX["neutral"], L.LABEL_INDEX["thinking"]]] = 0.5
    assert np.allclose(L.knobs_from_mixture(half, 1.0), L.knobs("thinking", 0.5), atol=1e-6)
    with pytest.raises(ValueError):
        L.knobs_from_mixture(np.zeros(len(L.LABELS)), 0.5)
    with pytest.raises(ValueError):
        L.knobs_from_mixture([1.0, 0.0], 0.5)


# -- track: the lead ----------------------------------------------------------


def first_moved(tr: np.ndarray, reference: np.ndarray) -> int:
    """The first row where two tracks differ."""
    moved = np.abs(tr - reference).max(axis=1) > 1e-7
    assert moved.any()
    return int(moved.argmax())


@pytest.mark.parametrize("lookahead", [0, 1, 2, 4, 7, 12])
@pytest.mark.parametrize("label", ["joy", "thinking", "sympathetic", "fear"])
def test_track_leads_an_onset_by_exactly_lookahead(lookahead: int, label: str) -> None:
    start, n = 20, 40
    tr = track([Span(start, 30, label, 0.8)], n, lookahead)
    assert tr.shape == (n, 26) and tr.dtype == np.float32
    rest = np.tile(NEUTRAL_KNOBS, (n, 1))
    # untouched up to the token before, moving at the token itself
    assert first_moved(tr, rest) == start - lookahead
    assert np.array_equal(tr[: start - lookahead], rest[: start - lookahead])


@pytest.mark.parametrize("lookahead", [0, 3, 4, 9])
def test_a_second_span_is_led_by_exactly_lookahead_too(lookahead: int) -> None:
    first = Span(10, 25, "joy", 0.6)
    second = Span(25, 40, "sadness", 0.9)  # abutting: no neutral gap to hide in
    alone = track([first], 50, lookahead)
    both = track([first, second], 50, lookahead)
    # the offset of `first` and the onset of `second` are the same token here,
    # so compare against `first` extended to the end instead
    held = track([Span(10, 50, "joy", 0.6)], 50, lookahead)
    assert first_moved(both, held) == 25 - lookahead
    assert np.array_equal(both[:10], alone[:10])


def test_class_targets_step_exactly_lookahead_early() -> None:
    spans = [Span(8, 14, "curious", 0.5), Span(20, 26, "amused", 0.7, "about to joke")]
    for lookahead in (0, 1, 4, 6):
        tt = token_targets(spans, 30, lookahead)
        names = [L.LABELS[i] for i in tt.label]
        expected = ["neutral"] * 30
        for s in spans:
            for t in range(s.start - lookahead, s.end - lookahead):
                expected[t] = s.emotion
        assert names == expected, lookahead
        assert tt.lookahead == lookahead
        # intensity and cue move with the label
        on = tt.label == L.LABEL_INDEX["amused"]
        assert (
            np.allclose(tt.intensity[on], 0.7)
            and (tt.cue[on] == L.CUE_INDEX["about to joke"]).all()
        )
        assert (tt.intensity[tt.label == 0] == 0).all() and (tt.cue[~on] == 0).all()
        assert tt.mixture.shape == (30, len(L.LABELS))
        assert (tt.mixture.sum(1) == 1).all() and (tt.mixture.argmax(1) == tt.label).all()


def test_an_onset_too_close_to_the_start_is_led_as_far_as_there_is_room() -> None:
    tt = token_targets([Span(2, 10, "joy", 0.6)], 12, lookahead=5)
    assert (tt.label[:5] == L.LABEL_INDEX["joy"]).all()  # tokens 0..4 see tokens 5..9
    assert (tt.label[5:] == 0).all()  # token 5 sees token 10: past the span
    # and the face starts on its target rather than snapping to it at token 1
    tr = track([Span(2, 10, "joy", 0.6)], 12, lookahead=5)
    assert np.allclose(tr[0], L.knobs("joy", 0.6))


def test_the_last_state_is_held_past_the_end_of_the_text() -> None:
    tt = token_targets([Span(6, 10, "content", 0.5)], 10, lookahead=4)
    assert (tt.label[2:] == L.LABEL_INDEX["content"]).all()


def test_with_defaults_the_face_has_arrived_when_the_span_starts() -> None:
    """Lookahead 4 x step 0.25 covers neutral -> any label, the furthest being 1.0 away."""
    for name in L.LABELS[1:]:
        for intensity in (0.5, 1.0):
            tr = track([Span(12, 20, name, intensity)], 24)
            assert np.allclose(tr[12], L.knobs(name, intensity), atol=1e-6), name
            assert not np.allclose(tr[12 - L.DEFAULT_LOOKAHEAD - 1], tr[12])


# -- track: the bound ---------------------------------------------------------


def random_spans(rng: np.random.Generator, n: int) -> list[Span]:
    cuts = sorted(rng.choice(np.arange(1, n), size=rng.integers(2, 12), replace=False).tolist())
    spans = []
    for a, b in itertools.pairwise([0, *cuts, n]):
        if rng.random() < 0.25:
            continue  # a gap: neutral
        cue = rng.choice([None, None, *L.CUE_NAMES])
        spans.append(Span(a, b, str(rng.choice(L.LABELS)), float(rng.random()), cue))
    return spans


@pytest.mark.parametrize("max_step", [0.05, 0.1, L.DEFAULT_MAX_STEP, 0.5])
def test_no_knob_moves_more_than_max_step_per_token(max_step: float) -> None:
    rng = np.random.default_rng(7)
    jumped = 0
    for _ in range(200):
        n = int(rng.integers(12, 80))
        spans = random_spans(rng, n)
        lookahead = int(rng.integers(0, 9))
        tr = track(spans, n, lookahead, max_step)
        assert np.abs(np.diff(tr, axis=0)).max(initial=0.0) <= max_step + 1e-6
        raw = token_targets(spans, n, lookahead).knobs
        jumped += np.abs(np.diff(raw, axis=0)).max(initial=0.0) > max_step + 1e-6
    # the bound is doing work: unsmoothed targets break it nearly every time
    assert jumped > 150


def test_the_default_bound_is_the_stated_one() -> None:
    assert L.DEFAULT_MAX_STEP == 0.25
    tr = track([Span(5, 6, "anger", 1.0), Span(6, 7, "joy", 1.0), Span(7, 20, "surprise", 1.0)], 20)
    assert np.abs(np.diff(tr, axis=0)).max() <= 0.25 + 1e-6


def test_smoothing_moves_in_a_straight_line_and_then_rests_on_the_target() -> None:
    a, b = L.knobs("neutral"), L.knobs("sadness", 1.0)
    raw = np.stack([a] * 3 + [b] * 12)
    out = L.smooth(raw, 0.1)
    far = np.abs(b - a).max()
    for t in range(3, 15):
        done = min(1.0, (t - 2) * 0.1 / far)
        assert np.allclose(out[t], a + (b - a) * done, atol=1e-5)
    assert np.array_equal(out[-1], b)


def test_smoothing_is_causal() -> None:
    rng = np.random.default_rng(1)
    raw = rng.random((30, 26)).astype(np.float32)
    assert np.array_equal(L.smooth(raw)[:17], L.smooth(raw[:17]))


def test_a_wink_is_a_pulse_not_a_state() -> None:
    pulse = L.CUE_BY_NAME["wink"].pulse
    tt = token_targets([Span(10, 30, "amused", 0.6, "wink")], 40, lookahead=0)
    assert (tt.cue[10 : 10 + pulse] == L.CUE_INDEX["wink"]).all()
    assert (tt.cue[10 + pulse :] == 0).all() and (tt.cue[:10] == 0).all()
    assert (tt.label[10:30] == L.LABEL_INDEX["amused"]).all()
    # the eye shuts and opens again inside the span
    right_eye = KNOB_NAMES.index("eye_open_r")
    tr = track([Span(10, 30, "amused", 0.6, "wink")], 40, lookahead=0)
    assert tr[10 : 10 + pulse + 1, right_eye].min() < 0.2
    assert tr[29, right_eye] == pytest.approx(L.knobs("amused", 0.6)[right_eye])


# -- validation ---------------------------------------------------------------


def test_empty_inputs() -> None:
    assert track([], 0).shape == (0, 26)
    tr = track([], 9)
    assert np.array_equal(tr, np.tile(NEUTRAL_KNOBS, (9, 1)))


@pytest.mark.parametrize(
    "spans, fragment",
    [
        ([Span(0, 5, "joy"), Span(4, 8, "sadness")], "overlaps"),
        ([Span(5, 5, "joy")], "start < end"),
        ([Span(-1, 3, "joy")], "start < end"),
        ([Span(3, 11, "joy")], "<= 10"),
        ([Span(0, 3, "happy")], "unknown emotion"),
        ([Span(0, 3, "joy", 1.5)], "intensity"),
        ([Span(0, 3, "joy", float("nan"))], "intensity"),
        ([Span(0, 3, "joy", 0.5, "smirk")], "unknown cue"),
        ([Span(0.0, 3, "joy")], "integer"),  # type: ignore[arg-type]
        ([Span(True, 3, "joy")], "integer"),
    ],
)
def test_bad_spans_are_refused_with_a_reason(spans: list[Span], fragment: str) -> None:
    assert any(fragment in p for p in L.span_problems(spans, 10))
    with pytest.raises(ValueError, match=fragment):
        track(spans, 10)


def test_spans_may_arrive_out_of_order_and_every_problem_is_reported() -> None:
    a, b = Span(0, 4, "joy"), Span(6, 9, "fear")
    assert np.array_equal(track([b, a], 12), track([a, b], 12))
    problems = L.span_problems([Span(0, 3, "nope"), Span(2, 99, "joy", 7.0)], 10)
    assert len(problems) == 3


@pytest.mark.parametrize("lookahead", [-1, 1.5, True])
def test_bad_lookahead_is_refused(lookahead) -> None:
    with pytest.raises(ValueError, match="lookahead"):
        track([], 5, lookahead)


def test_bad_max_step_is_refused() -> None:
    with pytest.raises(ValueError, match="max_step"):
        track([], 5, 2, 0.0)
