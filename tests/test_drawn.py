"""The drawn face space: every recipe behaves, the split holds, the tokenizer is consistent."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.drawn import kit, learn, mixture, net, sheet  # noqa: E402
from bitmap_face.wide.space import BASE  # noqa: E402

DRAWINGS = kit.load()


@pytest.mark.parametrize("theme", sorted({d.theme for d in DRAWINGS.values()}))
def test_every_drawing_behaves(theme):
    # `problems` also times each drawing, which says nothing on a busy machine.
    bad = {
        d.name: [p for p in sheet.problems(d) if not p.startswith("slow")]
        for d in DRAWINGS.values()
        if d.theme == theme
    }
    assert not {n: p for n, p in bad.items() if p}


def test_same_dice_same_picture():
    d = DRAWINGS["chef_hat"]
    assert np.array_equal(kit.render(d, BASE, 5, 0.3), kit.render(d, BASE, 5, 0.3))
    assert kit.render(d, BASE, 5).shape == (32, 32)


def test_held_out_drawings_are_never_studied():
    study = {d.name for d in mixture.study()}
    held = {d.name for v in mixture.test().values() for d in v}
    assert not study & held
    assert study | held == set(DRAWINGS)
    assert not any(DRAWINGS[n].theme == kit.HELD_OUT_THEME for n in study)
    assert 60 < len(held) < 100


def test_pairs_are_packed_neighbours():
    p = mixture.pairs(12, 3)
    assert p.shape == (12, 2, 128)
    x = learn.unpack(torch.from_numpy(p)).numpy()
    assert np.array_equal(np.packbits(x[4, 1]), p[4, 1])
    # neighbours in time look alike; strangers do not
    near = (x[:, 0] != x[:, 1]).sum((1, 2)).mean()
    far = (x[:-1, 0] != x[1:, 0]).sum((1, 2)).mean()
    assert near < far / 2


def test_varying_treats_both_frames_alike():
    x = torch.randint(0, 2, (8, 1, 32, 32), dtype=torch.uint8).expand(8, 2, 32, 32)
    y = learn.vary(x, slide=1, mirror=1, cut=1)
    assert y.shape == x.shape and torch.equal(y[:, 0], y[:, 1]) and not torch.equal(x, y)


@pytest.mark.parametrize("grid", [False, True])
def test_codes_round_trip(grid):
    torch.manual_seed(0)
    m = net.PictureTokenizer(net.Config(width=64, heads=4, depth=1, grid=grid)).eval()
    x = torch.randint(0, 2, (5, 32, 32), dtype=torch.uint8)
    ids = m.tokenize(x)
    assert ids.shape == (5, 32) and 0 <= ids.min() and ids.max() < 256
    assert torch.equal(m.ids(m.values(ids)), ids)
    assert torch.equal(m.detokenize(ids), m.rebuild(x))


def test_steady_codes_ignore_small_wobble():
    m = net.PictureTokenizer(net.Config(width=64, heads=4, depth=1)).eval()
    z = torch.full((6, 32, 4), 0.34)  # just past the edge between two levels
    z[1::2] = -0.01
    assert len(torch.unique(m.ids(z), dim=0)) == 2
    assert len(torch.unique(net.steady_ids(m, z, 0.2), dim=0)) == 1


def test_save_and_load(tmp_path):
    m = net.PictureTokenizer(net.Config(width=64, heads=4, depth=1)).eval()
    net.save(m, tmp_path / "t.pt")
    x = torch.randint(0, 2, (3, 32, 32), dtype=torch.uint8)
    assert (net.load(tmp_path / "t.pt").rebuild(x) != m.rebuild(x)).float().mean() < 0.02
