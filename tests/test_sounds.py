from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_direct import SECOND, recordings

from bitmap_face.direct.model import SOUNDS, DirectFace
from bitmap_face.direct.quick import QuickConfig, quicken
from bitmap_face.direct.sounds import COLUMN, sounds, sounds_of
from bitmap_face.direct.train import TrainConfig, Windows, train

BOOK = {"mama": [["M", "AA1", "M", "AH0"]]}
READER = replace(SECOND, sounds=3)


def spoken(data: dict) -> dict:
    n = len(data["now"])
    return data | {"sounds": np.random.default_rng(1).integers(0, 256, (n, SOUNDS), np.uint8)}


def test_a_word_is_shared_among_its_sounds():
    assert sounds_of("Mama,", BOOK) == [(3, 1), (0, 2), (3, 1), (0, 2)]
    assert sounds_of("bof", BOOK) == [(3, 1), (1, 2), (4, 1)]  # by its letters
    assert sounds_of("...", BOOK) == [(6, 1)]
    assert set(COLUMN.values()) == set(range(SOUNDS - 1))
    got = sounds(["mama", "mama"], np.array([[1.0, 1.6], [np.nan, 2.0]]), 30, 10, BOOK) / 255
    assert got[:10].sum() == 0 and got[17:].sum() == 0
    assert got[10, 3] == 1 and got[11, 0] == got[12, 0] == 1 and got[13, 3] == 1
    assert (got[10:16, -1] == 1).all()


def test_a_window_reads_the_sounds_of_its_own_frames():
    data, states = recordings()
    data = spoken(data) | {"later": recordings()[0]["soon"]}
    data["bits"][:, 0] = np.arange(len(data["bits"]))  # which frame a face is
    s = Windows(data, states, False, READER).draw(5, np.random.default_rng(0))
    first = np.packbits((s.faces[:, 0, 0, :8] > 0).numpy(), axis=-1)[:, 0].astype(int)
    for i, a in enumerate(first):
        for t in (0, READER.context - 1):
            want = data["sounds"][a + 1 + t : a + 1 + t + READER.sounds] / 255
            assert np.allclose(s.sounds[i, t].numpy(), want)


def test_a_trained_face_can_be_given_sounds(tmp_path):
    torch.manual_seed(0)
    data, states = recordings()
    data = spoken(data)
    before = DirectFace(SECOND).eval()
    for p in before.parameters():  # as if trained: a new painter's ink is all zeros
        torch.nn.init.normal_(p, std=0.05)
    after = DirectFace(READER).eval()
    assert after.load_state_dict(before.state_dict(), strict=False).missing_keys == ["say.weight"]
    past, one = torch.ones(2, 12, 32, 32), torch.ones(2, 12, dtype=torch.long)
    words, mouth = torch.randn(2, 12, 3, 8), torch.rand(2, 12, READER.sounds, SOUNDS)
    told = (past, words, one, one, None, None)
    assert torch.equal(after.read(*told, mouth), before.read(*told))  # nothing changes at first
    cfg = TrainConfig(minutes=0.03, batch=2, faces=2, warmup=1, every=10**9)
    train(data, states, READER, cfg, tmp_path / "a", after=before)
    face, _ = DirectFace.load(tmp_path / "a" / "direct.pt")
    assert face.say.weight.abs().sum() > 0
    assert not torch.equal(face.read(*told, mouth), face.read(*told))
    quick = QuickConfig(minutes=0.02, batch=2, passes=2, strides=1, every=10**9)
    quicken(face, data, states, quick, tmp_path / "b")
    hasty, _ = DirectFace.load(tmp_path / "b" / "direct.pt")
    assert torch.equal(hasty.say.weight, face.say.weight)


def test_acting_hears_the_sounds_of_each_frame():
    torch.manual_seed(0)
    face = DirectFace(READER).eval()
    for p in face.parameters():
        torch.nn.init.normal_(p, std=0.1)
    torch.nn.init.normal_(face.say.weight, std=20.0)  # loud enough to reach the ink
    start, one = torch.ones(1, 6, 32, 32), torch.ones(1, 16, dtype=torch.long)
    words, mouth = torch.randn(1, 16, 3, 8), torch.rand(1, 16, READER.sounds, SOUNDS)

    def act(m, **more):
        g = torch.Generator().manual_seed(0)
        return face.roll(start, words, one, one, passes=2, generator=g, sounds=m, **more)

    other = mouth.clone()
    other[:, 11:] = 0
    for more in ({}, {"guide": 2.0}):
        a, b = act(mouth, **more), act(other, **more)
        assert torch.equal(a[:, :5], b[:, :5]) and not torch.equal(a[:, 5:], b[:, 5:])
