import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.direct.model import DirectConfig, DirectFace, cut, join
from bitmap_face.direct.quick import QuickConfig, journey, quicken
from bitmap_face.direct.train import TrainConfig, Windows, smudged, train, unpack

SMALL = DirectConfig(
    context=12, states=8, width=32, layers=1, heads=2, paint_width=32, paint_layers=1,
    paint_heads=2, ahead=6,
)  # fmt: skip


def recordings(n=4, long=60):
    rng = np.random.default_rng(0)
    total = n * long
    now = np.repeat(np.arange(1, total // 10 + 1), 10).astype(np.int32)
    data = {
        "bits": rng.integers(0, 256, (total, 128)).astype(np.uint8),
        "now": now, "soon": now.copy(), "who": np.ones(total, np.uint8),
        "talk": np.ones(total, bool),
        "start": np.arange(n) * long, "length": np.full(n, long),
        "held": np.arange(n) == n - 1,
    }  # fmt: skip
    states = torch.randn(total // 10 + 1, 8)
    states[0] = 0
    return data, states


def test_patches_and_bits_come_back():
    bits = np.random.default_rng(0).integers(0, 256, (3, 128)).astype(np.uint8)
    faces = unpack(torch.as_tensor(bits))
    assert torch.equal(join(cut(faces)), faces)
    assert (np.packbits((faces > 0).flatten(1).numpy(), axis=1) == bits).all()


def test_the_trunk_does_not_see_ahead():
    model = DirectFace(SMALL).eval()
    past, words = torch.randn(1, 12, 32, 32), torch.randn(1, 12, 3, 8)
    who = talk = torch.ones(1, 12, dtype=torch.long)
    before = model.read(past, words, who, talk)[:, :6]
    past[:, 6:], words[:, 6:] = 0, 1
    assert torch.allclose(before, model.read(past, words, who, talk)[:, :6], atol=1e-5)


def test_windows_line_up_and_borrowed_words_differ():
    data, states = recordings()
    data["later"] = data["soon"]
    a = Windows(data, states, False, SMALL).draw(5, np.random.default_rng(3))
    data["start"], data["length"] = data["start"], data["length"]
    b = Windows(data, states, False, SMALL, "other").draw(5, np.random.default_rng(3))
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    # The faces are consecutive frames, and the words belong to the frame after each.
    row = next(
        i for i in range(180) if (unpack(torch.as_tensor(data["bits"][i])) == a[0][0, 0]).all()
    )
    assert torch.equal(a[1][0, 0, 0], states[data["now"][row + 1]])


def test_training_runs_and_a_saved_face_acts(tmp_path):
    data, states = recordings()
    log = train(
        data, states, SMALL, TrainConfig(minutes=0.03, batch=4, faces=2, every=10**9), tmp_path
    )
    assert np.isfinite(log[-1]["told_1"])
    model, _ = DirectFace.load(tmp_path / "direct.pt")
    b, s, n = 2, 12, 3
    words = torch.randn(b, s + n, 3, 8)
    who = talk = torch.ones(b, s + n, dtype=torch.long)
    out = model.roll(torch.ones(b, s, 32, 32), words, who, talk, guide=2.0, passes=2)
    assert out.shape == (b, n, 32, 32) and set(out.unique().tolist()) <= {-1.0, 1.0}


def test_smudges_leave_most_of_a_past_alone():
    torch.manual_seed(0)
    past = torch.where(torch.rand(40, 12, 32, 32) < 0.5, 1.0, -1.0)
    out = smudged(past, 0.5)
    assert set(out.unique().tolist()) == {-1.0, 1.0}
    clean = (out == past).all(dim=(1, 2, 3)).float().mean()
    assert 0.3 < clean < 0.9 and (out != past).float().mean() < 0.05
    assert torch.equal(smudged(past, 0.0), past)


def test_a_quick_painter_learns_the_same_journey(tmp_path):
    data, states = recordings()
    teacher = DirectFace(SMALL).eval()
    cfg = QuickConfig(minutes=0.03, batch=4, strides=2, passes=8, every=10**9)
    log = quicken(teacher, data, states, cfg, tmp_path)
    assert np.isfinite(log[-1]["wrong_1"])
    model, _ = DirectFace.load(tmp_path / "direct.pt")
    assert model.cfg.strides == 2
    for name, x in teacher.trunk.state_dict().items():  # only the painter is taught
        assert torch.equal(x, model.trunk.state_dict()[name])
    b, s, n = 2, 12, 3
    words = torch.randn(b, s + n, 3, 8)
    who = talk = torch.ones(b, s + n, dtype=torch.long)
    out = model.roll(torch.ones(b, s, 32, 32), words, who, talk, guide=2.0)
    assert out.shape == (b, n, 32, 32) and set(out.unique().tolist()) <= {-1.0, 1.0}


def test_the_journey_ends_where_drawing_does():
    torch.manual_seed(0)
    model = DirectFace(SMALL).eval()
    torch.nn.init.normal_(model.ink.weight, std=0.1)
    last = torch.where(torch.rand(3, 32, 32) < 0.5, 1.0, -1.0)
    told, untold = torch.randn(3, 32), torch.randn(3, 32)
    noise = SMALL.noise * torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(5))
    stops = journey(model.paint, noise, last, told, untold, torch.full((3,), 2.0), 8, 2)
    face = model.draw(last, told, untold, 2.0, 8, generator=torch.Generator().manual_seed(5))
    assert stops.shape == (3, 3, 32, 32) and torch.equal(stops[0], noise)
    assert torch.equal(torch.where(stops[-1] > 0, 1.0, -1.0), face)


def test_a_run_cut_off_carries_on(tmp_path):
    data, states = recordings()
    teacher = DirectFace(SMALL).eval()
    cfg = QuickConfig(minutes=0.02, batch=4, strides=2, passes=4, every=10**9)
    first = quicken(teacher, data, states, cfg, tmp_path)
    again = quicken(teacher, data, states, cfg, tmp_path)
    assert again[: len(first)] == first and again[-1]["step"] == first[-1]["step"]


def test_a_face_for_whole_states_is_the_same_face():
    model = DirectFace(SMALL).eval()
    model.loud.fill_(1.7)
    rng = np.random.default_rng(0)
    basis = {
        "center": rng.normal(size=20), "scale": rng.uniform(0.5, 2, 20),
        "turn": rng.normal(size=(20, 8)),
    }  # fmt: skip
    whole = torch.randn(1, 12, 3, 20)
    whole[:, :4, 1] = 0  # no word
    short = ((whole.numpy() - basis["center"]) / basis["scale"]) @ basis["turn"]
    short = torch.as_tensor(short).float() * (whole != 0).any(-1, keepdim=True)
    past, one = torch.randn(1, 12, 32, 32), torch.ones(1, 12, dtype=torch.long)
    assert torch.allclose(
        model.read(past, short, one, one), model.whole(basis).read(past, whole, one, one), atol=1e-4
    )
