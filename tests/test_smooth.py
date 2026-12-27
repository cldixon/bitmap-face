from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_direct import SECOND

from bitmap_face.direct.model import DirectFace
from bitmap_face.direct.smooth import Scenes, SmoothConfig, bent, nearest, noises, smooth, strides
from bitmap_face.direct.train import unpack

QUICK = replace(SECOND, strides=2)
LONG, FIRST, CLIPS = 40, 12, 3


def acting() -> tuple[DirectFace, dict, np.ndarray, torch.Tensor, torch.Tensor]:
    """A model, scenes, and its own takes of the first of them."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = DirectFace(QUICK).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    states = torch.randn(9, 8)
    states[0] = 0
    scenes = {
        "faces": rng.integers(0, 256, (5, LONG, 128)).astype(np.uint8),
        "portrait": rng.integers(0, 256, (5, 128)).astype(np.uint8),
        "rows": rng.integers(0, 9, (5, LONG, 3)),
        "who": rng.integers(0, 3, (5, LONG)).astype(np.uint8),
        "talk": rng.integers(0, 2, (5, LONG)).astype(np.uint8),
        "clocks": rng.integers(0, 24, (5, LONG, 4)).astype(np.uint8),
    }
    takes = []
    for a in (0, 2):  # two at a time
        s = {k: torch.as_tensor(v[a : min(a + 2, CLIPS)]) for k, v in scenes.items()}
        rows, who, talk, ticks = (s[k].long() for k in ("rows", "who", "talk", "clocks"))
        roll = model.roll(
            unpack(s["faces"][:, :FIRST]), states[rows], who, talk, clocks=ticks,
            portrait=unpack(s["portrait"]), generator=torch.Generator().manual_seed(7 + a),
        )  # fmt: skip
        takes.append(np.packbits((roll > 0).flatten(2).numpy(), axis=-1))
    noise = noises(QUICK, 7, CLIPS, 2, LONG - FIRST, "cpu")
    return model, scenes, np.concatenate(takes), noise, states


def test_a_take_is_drawn_again_from_its_own_past_and_noise():
    model, scenes, takes, noise, states = acting()
    s = Scenes(scenes, takes, takes, noise, states, QUICK.context)
    past, told, at, face, noise = s.draw(6, 5, True, 0.5)
    row = torch.arange(6)[:, None]
    with torch.no_grad():
        moment = model.read(past, *told)[row, at].flatten(0, 1)
    last, shown = past[row, at].flatten(0, 1), told[-1].repeat_interleave(5, 0)
    end = strides(model, model.paint, noise.flatten(0, 1), last, moment, shown)[-1]
    # Early in a take the window reaches further back than `roll` looked, so not every pixel.
    assert ((end > 0) == (face.flatten(0, 1) > 0)).float().mean() > 0.99


def test_a_recorded_face_is_the_one_after_its_past():
    _, scenes, takes, noise, states = acting()
    scenes["faces"][:] = np.arange(LONG)[None, :, None]
    s = Scenes(scenes, takes, takes, noise, states, QUICK.context)
    past, _, at, face, _ = s.draw(6, 5, False, 0.0)
    number = lambda x: np.packbits((x > 0).flatten(-2).numpy(), axis=-1)[..., 0].astype(int)
    assert (number(face) == number(past)[np.arange(6)[:, None], at] + 1).all()


def test_the_nearest_noise_is_chosen_and_its_journey_bent():
    face = torch.where(torch.rand(4, 32, 32) < 0.5, 1.0, -1.0)
    stops = torch.randn(3, 8, 32, 32)
    stops[-1, 4:6], stops[-1, 2:4] = 0.5 * face[:2], 0.5 * face[2:]  # try 1, then try 0
    stops[-1, 4, 0, 0] *= -1
    best, miss = nearest(stops, face, 2)
    assert miss.tolist() == [1, 0, 0, 0]
    assert torch.equal(best, stops[:, [4, 5, 2, 3]])
    led = bent(best, face)
    assert torch.equal(led[0], best[0]) and torch.allclose(led[-1], face)


def test_it_learns_and_saves(tmp_path):
    model, scenes, takes, noise, states = acting()
    s = Scenes(scenes, takes, takes[:, ::-1].copy(), noise, states, QUICK.context)
    cfg = SmoothConfig(minutes=0.05, windows=2, faces=2, tries=2, every=10**9)
    log = smooth(model, s, cfg, tmp_path)
    assert np.isfinite(log[-1]["takes"]) and log[-1]["people_px"] > 0
    new, _ = DirectFace.load(tmp_path / "direct.pt")
    assert new.cfg == QUICK
    for part in ("trunk", "painter"):
        a, b = (getattr(m, part).state_dict() for m in (model, new))
        assert any(not torch.equal(a[k], b[k]) for k in a)
