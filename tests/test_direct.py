from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.direct.clocks import clocks
from bitmap_face.direct.model import LONGEST, DirectConfig, DirectFace, cut, join
from bitmap_face.direct.quick import QuickConfig, journey, quicken
from bitmap_face.direct.train import TrainConfig, Windows, redrawn, smudged, train, unpack

SMALL = DirectConfig(
    context=12, states=8, width=32, layers=1, heads=2, paint_width=32, paint_layers=1,
    paint_heads=2, ahead=6,
)  # fmt: skip

SECOND = replace(SMALL, portrait=True, clocks=True, turning=True)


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
    assert torch.equal(a.faces, b.faces) and not torch.equal(a.words, b.words)
    # The faces are consecutive frames, and the words belong to the frame after each.
    row = next(
        i for i in range(180) if (unpack(torch.as_tensor(data["bits"][i])) == a.faces[0, 0]).all()
    )
    assert torch.equal(a.words[0, 0, 0], states[data["now"][row + 1]])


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


def test_the_journey_keeps_to_the_portrait_as_drawing_does():
    torch.manual_seed(0)
    model = DirectFace(SECOND).eval()
    for p in model.parameters():  # as built, a painter hears nothing it is told
        torch.nn.init.normal_(p, std=0.1)
    last, shown = torch.where(torch.rand(2, 3, 32, 32) < 0.5, 1.0, -1.0)
    told, untold, stranger = torch.randn(3, 3, 32)
    noise = SECOND.noise * torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(5))
    faces = []
    for hold in (1.0, 2.5):
        guide = torch.full((3,), 2.0)
        stops = journey(model.paint, noise, last, told, untold, guide, 8, 2, shown, stranger, hold)
        seed = torch.Generator().manual_seed(5)
        face = model.draw(last, told, untold, 2.0, 8, 1.0, seed, shown, stranger, hold)
        assert torch.equal(torch.where(stops[-1] > 0, 1.0, -1.0), face)
        faces.append(face)
    assert not torch.equal(*faces)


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


def test_clocks_count_to_the_nearest_event_inside_the_segment():
    rng = np.random.default_rng(1)
    start, length = np.array([0, 70, 110]), np.array([70, 40, 90])
    now = np.repeat(np.arange(100), rng.integers(1, 9, 100))[:200]
    who, talk = (now % 3).astype(np.uint8), np.repeat(rng.random(20) < 0.5, 10)
    got = clocks(now, who, talk, start, length)
    for a, n in zip(start, length):
        for t in range(n):
            g = a + t
            began = [k for k in range(a, g + 1) if now[k] and (k == 0 or now[k] != now[k - 1])]
            comes = [k for k in range(g + 1, a + n) if now[k] != now[k - 1] and who[k] == 1]
            flips = [k for k in range(a + 1, a + n) if talk[k] != talk[k - 1]]
            want = [
                g - began[-1] if began else LONGEST,
                comes[0] - g if comes else LONGEST,
                min([k - g for k in flips if k > g], default=LONGEST),
                min([g - k for k in flips if k <= g], default=LONGEST),
            ]
            assert got[g].tolist() == [min(x, LONGEST) for x in want], (g, got[g], want)


def test_a_face_can_start_from_one_picture_as_from_a_long_past():
    model = DirectFace(SECOND).eval()
    past, words = torch.randn(1, 12, 32, 32), torch.randn(1, 12, 3, 8)
    one, ticks = torch.ones(1, 12, dtype=torch.long), torch.randint(0, LONGEST, (1, 12, 4))
    shown = torch.randn(1, 32, 32)
    whole = model.read(past, words, one, one, ticks, shown)
    first = model.read(past[:, :1], words[:, :1], one[:, :1], one[:, :1], ticks[:, :1], shown)
    assert torch.allclose(whole[:, :1], first, atol=1e-5)
    assert not torch.allclose(whole, model.read(past, words, one, one, ticks), atol=1e-3)


def test_each_character_comes_with_its_own_portrait():
    data, states = recordings()
    data["later"], long = data["soon"], len(data["now"])
    rng = np.random.default_rng(5)
    data["bits"] = np.concatenate([data["bits"], rng.integers(0, 256, (long, 128), np.uint8)])
    data["portraits"] = rng.integers(0, 256, (2, 4, 128)).astype(np.uint8)
    scene = Windows(data, states, False, SECOND, take=1).draw(8, rng)
    pictures = unpack(torch.as_tensor(data["bits"][long:]))
    for face, shown in zip(scene.faces, scene.portrait):
        at = int((pictures == face[0]).all((1, 2)).nonzero()[0, 0])
        assert torch.equal(shown, unpack(torch.as_tensor(data["portraits"][1, at // 60])))


def test_the_second_dot_trains_quickens_and_acts(tmp_path):
    data, states = recordings()
    data["bits"] = np.concatenate([data["bits"], 255 - data["bits"]])
    data["portraits"] = np.stack([data["bits"][data["start"]], data["bits"][240 + data["start"]]])
    data["share"], data["weight"] = [0.4, 0.6], np.array([1.0, 0.5, 1.0, 1.0])
    cfg = TrainConfig(minutes=0.03, batch=4, faces=2, every=10**9, muon=1e-3)
    log = train(data, states, SECOND, cfg, tmp_path)
    assert np.isfinite([log[-1]["told_1"], log[-1]["take1_told_1"]]).all()
    slow, _ = DirectFace.load(tmp_path / "direct.pt")
    more = replace(cfg, chains=1, links=2, minutes=0.02)
    log = train(data, states, SECOND, more, tmp_path / "more", after=slow)
    assert np.isfinite(log[-1]["told_1"])
    quicken(
        slow, data, states, QuickConfig(minutes=0.03, batch=4, strides=2, passes=4, every=10**9, links=2, hold=1.5),
        tmp_path / "quick",
    )  # fmt: skip
    b, n = 2, 4
    words, one = torch.randn(b, 1 + n, 3, 8), torch.ones(b, 1 + n, dtype=torch.long)
    ticks, shown = torch.zeros(b, 1 + n, 4, dtype=torch.long), torch.ones(b, 32, 32)
    for model in (slow, DirectFace.load(tmp_path / "quick" / "direct.pt")[0]):
        out = model.roll(
            shown[:, None], words, one, one, guide=2.0, passes=2, clocks=ticks, portrait=shown
        )
        assert out.shape == (b, n, 32, 32) and set(out.unique().tolist()) <= {-1.0, 1.0}


def test_only_the_chosen_frames_are_drawn_again():
    torch.manual_seed(0)
    model = DirectFace(SECOND).eval()
    torch.nn.init.normal_(model.ink.weight, std=0.1)
    past = torch.where(torch.rand(3, 12, 32, 32) < 0.5, 1.0, -1.0)
    ends = torch.tensor([[4], [7], [11]])
    out = redrawn(model.paint, past, torch.randn(3, 12, 32), past[:, 0], ends, 2)
    changed = (out != past).any(-1).any(-1).nonzero().tolist()
    assert changed == [[0, 3], [0, 4], [1, 6], [1, 7], [2, 10], [2, 11]]
