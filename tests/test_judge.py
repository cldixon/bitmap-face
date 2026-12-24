import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from bitmap_face.judge import REPLIES
from bitmap_face.judge.enter import save
from bitmap_face.judge.score import GROUPS, agreement, spread, votes


def test_replies_are_whole():
    kinds = set().union(*GROUPS.values())
    assert len({r["id"] for r in REPLIES}) == len(REPLIES) == 48
    for r in REPLIES:
        assert r["reads"] and set(r["reads"]) <= kinds
        assert r["say"][-1] in ".!?"


def test_a_win_counts_the_same_from_either_side():
    key = {
        "pairs0a/01": {"reply": "joy1", "shown": ["new", "old"]},
        "pairs0b/01": {"reply": "joy1", "shown": ["old", "new"]},
        "pairs0b/02": {"reply": "sad1", "shown": ["old", "new"]},
        "alone0a/01": {"reply": "joy1", "shown": ["new"]},
    }
    answers = {
        "pairs0a": {"01": {"fit": "A"}},
        "pairs0b": {"01": {"fit": "B"}, "02": {"fit": "same"}},
    }
    rows = votes(key, answers, "fit")
    assert [r["score"] for r in rows] == [1.0, 1.0, 0.5]
    assert agreement(rows) == (1.0, 1)
    assert spread(rows, lambda r: r["score"])[0] == pytest.approx(2.5 / 3)


def test_an_entry_must_cover_every_reply(tmp_path):
    with pytest.raises(ValueError):
        save(tmp_path, "short", np.zeros((3, 4, 32, 32), bool), "")
    pictures = np.zeros((48, 4, 32, 32), bool)
    pictures[5, 2, 7, 9] = True
    with np.load(save(tmp_path, "ok", pictures, "")) as z:
        back = np.unpackbits(z["bits"], axis=-1).reshape(pictures.shape)
    assert (back == pictures).all()
