"""
The 32 x 32 vocabulary is training data, so the renderer gets the same treatment
as the hex conversion: deterministic, checked against the committed file, and
every named expression actually distinct from every other.
"""

import itertools

import numpy as np
import pytest

from bitmap_face.bitmap import bits_from_hex, hex_from_bits
from bitmap_face.face32 import SIZE
from bitmap_face.face32.canvas import pixel_perfect, trace
from bitmap_face.face32.emotions import EMOTIONS, NAMES
from bitmap_face.face32.parts import NEUTRAL, FaceParams, render
from bitmap_face.face32.vocab import VOCAB_PATH, keyframes, read_vocabulary, sample, training_set


def test_render_is_a_binary_32_by_32_bitmap() -> None:
    px = render(NEUTRAL)
    assert px.shape == (SIZE, SIZE)
    assert set(np.unique(px)) <= {0, 1}


def test_render_is_deterministic() -> None:
    for e in EMOTIONS:
        assert np.array_equal(render(e.at(0.7)), render(e.at(0.7)))


def test_zero_intensity_is_neutral() -> None:
    for e in EMOTIONS:
        assert np.array_equal(render(e.at(0.0)), render(NEUTRAL))


def test_every_full_expression_differs_from_every_other() -> None:
    faces = {e.name: render(e.at(1.0)) for e in EMOTIONS}
    for (a, fa), (b, fb) in itertools.combinations(faces.items(), 2):
        assert (fa != fb).sum() >= 6, f"{a} and {b} are nearly the same face"


def test_every_expression_moves_away_from_neutral_as_intensity_rises() -> None:
    n = render(NEUTRAL)
    for e in EMOTIONS:
        assert (render(e.at(1.0)) != n).sum() > (render(e.at(0.25)) != n).sum(), e.name


def test_names_are_unique() -> None:
    assert len(set(NAMES)) == len(NAMES)


def test_out_of_range_knobs_are_clipped_not_fatal() -> None:
    wild = FaceParams.from_vector(np.full(len(NEUTRAL.vector()), 5.0))
    assert render(wild).shape == (SIZE, SIZE)
    wild = FaceParams.from_vector(np.full(len(NEUTRAL.vector()), -5.0))
    assert render(wild).shape == (SIZE, SIZE)


def test_hex_form_is_eight_digits_a_row_and_round_trips() -> None:
    for f in keyframes():
        rows = hex_from_bits(f.bits.tolist())
        assert len(rows) == SIZE and all(len(r) == 8 for r in rows)
        assert np.array_equal(np.array(bits_from_hex(rows, SIZE)), f.bits)


def test_committed_vocabulary_matches_the_generator() -> None:
    """If this fails, the renderer changed: rerun `python -m bitmap_face.face32.vocab`."""
    committed = read_vocabulary(VOCAB_PATH)
    fresh = [f.record() for f in keyframes()]
    assert [r["label"] for r in committed] == [r["label"] for r in fresh]
    assert [r["hex"] for r in committed] == [r["hex"] for r in fresh]


def test_training_set_is_seeded() -> None:
    a, b = training_set(50, seed=3), training_set(50, seed=3)
    assert np.array_equal(a["bits"], b["bits"])
    assert a["params"].min() >= 0 and a["params"].max() <= 1


def test_sampler_produces_blinks_and_glances() -> None:
    rng = np.random.default_rng(0)
    faces = [sample(rng) for _ in range(400)]
    assert any(max(f.params.eye_open_l, f.params.eye_open_r) < 0.2 for f in faces)
    assert len({round(f.params.gaze_x, 1) for f in faces}) > 10


def test_pixel_perfect_drops_l_elbows() -> None:
    assert pixel_perfect([(0, 0), (1, 0), (1, 1)]) == [(0, 0), (1, 1)]
    assert pixel_perfect([(0, 0), (1, 0), (2, 0)]) == [(0, 0), (1, 0), (2, 0)]


def test_trace_is_connected() -> None:
    path = trace([(0, 0), (10, 3), (12, 9)])
    for (x0, y0), (x1, y1) in itertools.pairwise(path):
        assert max(abs(x1 - x0), abs(y1 - y0)) == 1


def test_autoencoder_shapes() -> None:
    torch = pytest.importorskip("torch")
    from bitmap_face.face32.autoencoder import Config, FaceVAE

    model = FaceVAE(Config(n_params=len(NEUTRAL.vector())))
    x = torch.from_numpy(np.stack([f.bits for f in keyframes()[:4]]))
    out = model(x)
    assert out["mu"].shape == (4, 16)
    assert out["logits"].shape == (4, SIZE, SIZE)
    assert model.decode(out["mu"]).dtype == torch.uint8
