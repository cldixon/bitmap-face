import itertools

import numpy as np

from bitmap_face.direct.redraw import BAR, mouth, place, spoken, steadied, steady
from bitmap_face.motion.knobs import MOVING


def test_steady_is_the_cheapest_track():
    rng = np.random.default_rng(0)
    for price in (0.5, 1.4, 3.0):
        track = rng.integers(0, 3, 7).astype(np.uint8)
        every = np.array([*itertools.product(range(3), repeat=7), steady(track, price)], int)
        cost = np.abs(every - track).sum(1) + price * (np.diff(every) != 0).sum(1)
        assert np.isclose(cost[-1], cost[:-1].min())


def test_only_smiles_brows_and_heads_are_steadied():
    steps = np.zeros((60, len(MOVING)), np.uint8)
    steps[30] = 1  # a move undone at once
    steps[45:] = 3  # one that stays
    out = steadied(steps)
    for i, name in enumerate(MOVING):
        calm = name in (
            "curve",
            "raise_l",
            "raise_r",
            "tilt_l",
            "tilt_r",
            "turn_x",
            "turn_y",
            "tilt",
        )
        assert out[30, i] == (0 if calm else 1)
        assert (out[45:, i] == 3).all()


def test_a_mouth_opens_with_jaw_and_lips_and_shuts_between():
    t = np.arange(400)
    moves = np.stack([0.5 + 0.5 * (t % 8 < 4), 2 + (t % 8 < 4)], 1).astype(np.float32)
    got = mouth(moves, np.ones(400, bool), t > 100)
    assert ((got[10:-10] > 0) == (t[10:-10] % 8 < 4)).all()
    assert set(np.unique(got)) <= {0, 2, 3, 4, 5, 6}
    still = mouth(np.ones((400, 2), np.float32), np.ones(400, bool), t > 100)
    assert not still.any() and BAR > 0


def test_a_segment_finds_its_place():
    starts = np.array([1.0, 1.5, 4.02, 7.7, 9.0])
    when = np.arange(200) / 15
    row = np.searchsorted(starts, when, "right") - 1
    now, who = np.where(row >= 0, 70 + row, 0), (row >= 0).astype(np.uint8)
    assert place(now[33:150], who[33:150], 70, starts) == 33
    assert place(now[33:150], who[33:150], 300, starts) is None


def test_words_come_in_the_order_of_their_rows():
    line = b'{"words": [{"word": "b", "start": 2, "end": 3}, {"word": "a", "start": 1, "end": 2}]}'
    words, at = spoken(line + b'\n\n{"words": [{"word": "x"}]}')
    assert words == ["a", "b"] and at.tolist() == [[1, 2], [2, 3]]
