"""
The runtime path -- mixture -> knobs -> latent -> bits -- and the files the
browser reads. The committed checkpoints are pinned here by what they draw, so
a retrain that makes the face worse fails a test instead of shipping.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.bitmap import bits_from_hex
from bitmap_face.face32 import LATENT, SIZE, targets
from bitmap_face.face32 import export_web as web
from bitmap_face.face32.autoencoder import Config, FaceVAE
from bitmap_face.face32.emotions import BY_NAME, EMOTIONS
from bitmap_face.face32.parts import NAMES as PARAM_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED, render
from bitmap_face.face32.vocab import keyframes

# What the committed checkpoints were measured at is in data/face32/metrics.json
# and mapper_metrics.json. These are the lines they must stay under.
AUTOENCODER_KEYFRAME_PIXELS = 0.5
MAPPER_HELD_OUT_PIXELS = 3.0
DECODER_BIN_BYTES = 1_500_000


# -- knobs_for -----------------------------------------------------------------


def test_one_expression_is_the_emotions_own_intensity_line() -> None:
    for e in EMOTIONS:
        for k in (0.25, 0.6, 1.0):
            got = targets.knobs_for({e.name: 1.0}, k).vector()
            assert np.allclose(got, e.at(k).vector(), atol=1e-6), (e.name, k)


def test_only_the_proportions_of_a_mixture_matter() -> None:
    a = targets.knobs_for({"happy": 2.0, "sad": 1.0}, 0.8).vector()
    b = targets.knobs_for({"happy": 0.5, "sad": 0.25}, 0.8).vector()
    assert np.allclose(a, b, atol=1e-6)


def test_a_mixture_is_the_weighted_mean_of_the_anchors() -> None:
    got = targets.knobs_for({"thinking": 3.0, "worried": 1.0}, 1.0).vector()
    want = 0.75 * BY_NAME["thinking"].anchor.vector() + 0.25 * BY_NAME["worried"].anchor.vector()
    assert np.allclose(got, want, atol=1e-6)


def test_nothing_and_zero_intensity_are_both_neutral() -> None:
    assert targets.knobs_for({}, 1.0) == NEUTRAL
    assert targets.knobs_for({"angry": 0.0}, 1.0) == NEUTRAL
    assert targets.knobs_for({"angry": 1.0}, 0.0) == NEUTRAL
    assert targets.knobs_for({"neutral": 1.0}, 1.0) == NEUTRAL


def test_neutral_in_a_mixture_dilutes_it() -> None:
    half = targets.knobs_for({"neutral": 1.0, "furious": 1.0}, 1.0).vector()
    assert np.allclose(half, BY_NAME["furious"].at(0.5).vector(), atol=1e-6)


def test_gaze_overrides_where_the_expression_was_looking() -> None:
    p = targets.knobs_for({"thinking": 1.0}, 1.0, gaze=(-0.5, 0.25))
    assert (p.gaze_x, p.gaze_y) == (-0.5, 0.25)
    rest = [n for n in PARAM_NAMES if not n.startswith("gaze")]
    anchor = BY_NAME["thinking"].anchor
    assert all(getattr(p, n) == pytest.approx(getattr(anchor, n)) for n in rest)


def test_knobs_stay_in_range_past_full_intensity() -> None:
    v = targets.knobs_for({"surprised": 1.0}, 1.25, gaze=(3.0, -3.0)).vector()
    lo = np.array([-1.0 if n in SIGNED else 0.0 for n in PARAM_NAMES])
    assert (v >= lo).all() and (v <= 1.0).all()


def test_bad_mixtures_are_refused() -> None:
    with pytest.raises(KeyError, match="unknown expression"):
        targets.knobs_for({"hapy": 1.0}, 1.0)
    with pytest.raises(ValueError):
        targets.knobs_for({"happy": -1.0}, 1.0)
    with pytest.raises(ValueError):
        targets.knobs_for({"happy": float("nan")}, 1.0)


# -- latent_for and the autoencoder checkpoint -----------------------------------


def test_latent_for_is_render_then_encode() -> None:
    p = BY_NAME["smug"].at(0.75)
    z = targets.latent_for(p)
    assert z.shape == (LATENT,) and z.dtype == np.float32
    assert np.array_equal(z, targets.encode_bits(render(p)[None])[0])


def test_autoencoder_checkpoint_redraws_the_keyframes() -> None:
    """The pin on autoencoder.pt: mean wrong pixels per keyframe, through encode and decode."""
    vae = targets.autoencoder()
    x = torch.from_numpy(np.stack([f.bits for f in keyframes()]))
    with torch.no_grad():
        errs = (vae.decode(vae.encode(x)[0]) != x).sum((1, 2)).float()
    assert len(x) == 93
    assert errs.mean().item() <= AUTOENCODER_KEYFRAME_PIXELS, errs.mean().item()


# -- the mapper --------------------------------------------------------------------


def test_sampler_is_seeded_and_held_out_faces_are_not_training_faces() -> None:
    a, b = targets.knob_set(40, seed=3), targets.knob_set(40, seed=3)
    assert np.array_equal(a["knobs"], b["knobs"]) and np.array_equal(a["bits"], b["bits"])
    assert a["knobs"].min() >= 0 and a["knobs"].max() <= 1
    train = {k.tobytes() for k in targets.knob_set(300, seed=0)["knobs"]}
    held = targets.held_out(seed=0, n=300)["knobs"]
    assert not any(k.tobytes() in train for k in held)


def test_mapper_checkpoint_draws_held_out_faces() -> None:
    """
    The pin on mapper.pt: knobs -> mapper -> decoder against the true render, on
    2,000 sampled faces and mixtures the mapper never trained on.
    """
    held = targets.held_out(seed=0)
    assert len(held["bits"]) == 2000
    got = targets.evaluate(targets.load_mapper(), held)
    assert got["pixel_errors"] <= MAPPER_HELD_OUT_PIXELS, got


def test_mapper_latent_matches_the_batched_forward() -> None:
    mapper = targets.load_mapper()
    p = targets.knobs_for({"happy": 1.0, "surprised": 1.0}, 0.9)
    z = mapper.latent(p)
    assert z.shape == (LATENT,)
    with torch.no_grad():
        batch = mapper(torch.from_numpy(targets.normalise(p.vector()))[None])[0].numpy()
    assert np.allclose(z, batch, atol=1e-6)


def test_mapper_beats_mixing_in_the_latent() -> None:
    """Why the mapper exists: half intensity through knobs, against the latent midpoint."""
    vae, mapper = targets.autoencoder(), targets.load_mapper()
    z0 = targets.latent_for(NEUTRAL)
    via_knobs, via_latent = [], []
    with torch.no_grad():
        for e in EMOTIONS:
            truth = render(e.at(0.5))
            mid = (z0 + targets.latent_for(e.anchor)) / 2
            for z, out in ((mapper.latent(e.at(0.5)), via_knobs), (mid, via_latent)):
                out.append(int((vae.decode(torch.from_numpy(z)[None])[0].numpy() != truth).sum()))
    assert np.mean(via_knobs) < np.mean(via_latent) / 4, (np.mean(via_knobs), np.mean(via_latent))


# -- the exported files ---------------------------------------------------------------


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads(web.JSON_PATH.read_text())


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(web.FIXTURE_PATH.read_text())


def _from_bin(meta: dict) -> FaceVAE:
    """Undo the export's re-layout: decoder.bin -> a model whose decoder is the float16 weights."""
    raw = np.frombuffer(web.BIN_PATH.read_bytes(), dtype="<f2").astype(np.float32)
    t = {
        x["name"]: raw[x["offset"] : x["offset"] + x["length"]].reshape(x["shape"])
        for x in meta["decoder"]["tensors"]
    }
    w = meta["decoder"]["width"]
    vae = FaceVAE(Config(width=w, hidden=meta["decoder"]["hidden"], n_params=len(PARAM_NAMES)))
    c = 4 * w
    sd = {
        "dec_fc.0.weight": t["fc1.w"].T,
        "dec_fc.0.bias": t["fc1.b"],
        "dec_fc.2.weight": t["fc2.w"]
        .T.reshape(4, 4, c, -1)
        .transpose(2, 0, 1, 3)
        .reshape(16 * c, -1),
        "dec_fc.2.bias": t["fc2.b"].reshape(4, 4, c).transpose(2, 0, 1).reshape(-1),
        "dec.0.weight": t["up1.w"].transpose(2, 3, 0, 1),
        "dec.0.bias": t["up1.b"],
        "dec.2.weight": t["up2.w"].transpose(2, 3, 0, 1),
        "dec.2.bias": t["up2.b"],
        "dec.4.weight": t["up3.w"].transpose(2, 3, 0, 1),
        "dec.4.bias": t["up3.b"],
        "dec.6.weight": t["out.w"].transpose(2, 0, 1)[None],
        "dec.6.bias": t["out.b"],
    }
    vae.load_state_dict(
        {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}, strict=False
    )
    return vae.eval()


def _bits(hex_rows: list[list[str]]) -> np.ndarray:
    return np.array([bits_from_hex(h, SIZE) for h in hex_rows], dtype=np.uint8)


def test_decoder_bin_is_small_and_is_what_the_checkpoint_exports(meta: dict) -> None:
    blob = web.BIN_PATH.read_bytes()
    assert len(blob) <= DECODER_BIN_BYTES, len(blob)
    fresh = b"".join(
        np.ascontiguousarray(a, dtype="<f2").tobytes()
        for _, _, a in web.decoder_tensors(targets.autoencoder())
    )
    assert blob == fresh, "decoder.bin is stale: rerun python -m bitmap_face.face32.export_web"
    tensors = meta["decoder"]["tensors"]
    assert sum(t["length"] for t in tensors) * 2 == len(blob)
    assert all(int(np.prod(t["shape"])) == t["length"] for t in tensors)
    offsets = [t["offset"] for t in tensors]
    assert offsets == [sum(t["length"] for t in tensors[:i]) for i in range(len(tensors))]


def test_decoder_json_names_every_expression_with_knobs_and_a_latent(meta: dict) -> None:
    assert meta["knobs"]["names"] == list(PARAM_NAMES)
    assert meta["knobs"]["signed"] == [n in SIGNED for n in PARAM_NAMES]
    assert list(meta["expressions"]) == list(targets.EXPRESSIONS)
    for name, e in meta["expressions"].items():
        assert np.allclose(e["knobs"], targets.anchor(name).vector(), atol=1e-4), name
        assert np.allclose(e["latent"], targets.latent_for(targets.anchor(name)), atol=1e-4), name


def test_exported_mapper_is_the_checkpoint_at_half_precision(meta: dict) -> None:
    import base64

    linears = [m for m in targets.load_mapper().net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == len(meta["mapper"]["layers"])
    for m, layer in zip(linears, meta["mapper"]["layers"]):
        w = np.frombuffer(base64.b64decode(layer["w"]), dtype="<f2").reshape(
            layer["in"], layer["out"]
        )
        assert np.array_equal(w, m.weight.detach().numpy().T.astype("<f2"))


def test_float16_decoder_draws_the_keyframes_bit_for_bit(meta: dict, fixture: dict) -> None:
    """What the browser is asked to match, checked once without a browser."""
    half, full = _from_bin(meta), targets.autoencoder()
    keys = fixture["keyframes"]
    assert len(keys) == 93
    z = torch.tensor([k["z"] for k in keys], dtype=torch.float32)
    want = _bits([k["hex"] for k in keys])
    with torch.no_grad():
        assert np.array_equal(full.decode(z).numpy(), want), "fixture is stale: rerun export_web"
        assert np.array_equal(half.decode(z).numpy(), want)


def test_float16_decoder_agrees_on_random_latents(meta: dict, fixture: dict) -> None:
    half = _from_bin(meta)
    rand = fixture["random"]
    assert len(rand) == 200
    z = torch.tensor([r["z"] for r in rand], dtype=torch.float32)
    with torch.no_grad():
        same = (half.decode(z).numpy() == _bits([r["hex"] for r in rand])).mean()
    assert same >= 0.999, same


def test_fixture_mixtures_are_what_knobs_for_gives(fixture: dict) -> None:
    for m in fixture["mixtures"]:
        gaze = tuple(m["gaze"]) if m["gaze"] else None
        got = targets.knobs_for(m["weights"], m["intensity"], gaze).vector()
        assert np.allclose(got, m["knobs"], atol=1e-6)
