"""The face head: causal, streamable, within budget, and its outputs are faces."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.express import labels
from bitmap_face.express.head import (
    MAX_PARAMS,
    N_CUES,
    N_LABELS,
    FaceHead,
    FaceStream,
    HeadConfig,
    HeadOutput,
    load_head,
    save_head,
    to_face,
)
from bitmap_face.express.host import TinyHost
from bitmap_face.face32 import LATENT
from bitmap_face.face32.parts import NAMES as KNOB_NAMES
from bitmap_face.face32.parts import SIGNED


def _head(hidden: int = 32, layers: int = 3, **kw) -> FaceHead:
    torch.manual_seed(0)
    return FaceHead(HeadConfig(hidden_size=hidden, n_layers_in=layers, **kw)).eval()


def _states(b: int = 2, t: int = 12, layers: int = 3, hidden: int = 32, seed: int = 1):
    return torch.randn(b, t, layers, hidden, generator=torch.Generator().manual_seed(seed))


def _flat(out: HeadOutput) -> torch.Tensor:
    return torch.cat([out.label_logits, out.intensity[..., None], out.cue_logits], dim=-1).detach()


# -- shapes and budget ------------------------------------------------------------


def test_output_shapes_and_ranges() -> None:
    out, state = _head()(_states())
    assert out.label_logits.shape == (2, 12, N_LABELS)
    assert out.intensity.shape == (2, 12)
    assert out.cue_logits.shape == (2, 12, N_CUES)
    assert (out.intensity >= 0).all() and (out.intensity <= 1).all()
    assert torch.allclose(out.mixture.sum(-1), torch.ones(2, 12), atol=1e-5)
    assert state.shape == (2, 2, 256)


def test_the_head_refuses_states_of_the_wrong_shape() -> None:
    with pytest.raises(ValueError, match="expected"):
        _head()(_states(hidden=16))


@pytest.mark.parametrize("hidden, layers", [(128, 3), (2048, 3), (2560, 4), (4096, 2)])
def test_default_head_is_within_the_parameter_budget(hidden: int, layers: int) -> None:
    head = FaceHead(HeadConfig(hidden_size=hidden, n_layers_in=layers))
    counted = sum(p.numel() for p in head.parameters())
    assert head.n_params == counted <= MAX_PARAMS == 2_000_000
    print(f"\n  head on {layers} layers of width {hidden}: {counted:,} parameters")


def test_the_target_host_shape_costs_what_the_docstring_says() -> None:
    assert FaceHead(HeadConfig(hidden_size=2048, n_layers_in=3)).n_params == 1_321_247


def test_a_head_over_budget_is_refused() -> None:
    with pytest.raises(ValueError, match="budget"):
        FaceHead(HeadConfig(hidden_size=2048, n_layers_in=3, proj=None))
    with pytest.raises(ValueError, match="budget"):
        FaceHead(HeadConfig(hidden_size=128, n_layers_in=3, width=512, depth=3))


def test_layer_weights_are_a_distribution_and_start_uniform() -> None:
    w = _head(layers=4).layer_weights
    assert torch.allclose(w, torch.full((4,), 0.25))


def test_layers_are_rescaled_so_a_loud_layer_does_not_win_the_mix() -> None:
    head = _head()
    states = _states()
    loud = states.clone()
    loud[:, :, 2] *= 50.0
    assert torch.allclose(_flat(head(states)[0]), _flat(head(loud)[0]), atol=1e-4)


# -- causality ----------------------------------------------------------------------


def test_changing_future_states_never_changes_earlier_outputs() -> None:
    head = _head()
    states = _states(t=20)
    base = _flat(head(states)[0])
    for cut in (1, 7, 19):
        changed = states.clone()
        changed[:, cut:] = torch.randn_like(changed[:, cut:]) * 3
        out = _flat(head(changed)[0])
        assert torch.equal(out[:, :cut], base[:, :cut])
        assert not torch.allclose(out[:, cut:], base[:, cut:], atol=1e-4)


def test_changing_future_tokens_never_changes_earlier_outputs_through_a_host() -> None:
    """The whole path: token ids -> TinyHost -> head. A future token cannot leak back."""
    host = TinyHost(hidden_size=32, n_layers=3, n_heads=2)
    head = _head()
    ids = list(host.tokenize("well that is honestly the best news i have had all week !").ids)
    base = _flat(head(host.forward([ids], [0, 2, 3])[0])[0])
    for cut in range(1, len(ids)):
        changed = ids[:cut] + [(i * 31 + 7) % host.vocab_size for i in ids[cut:]]
        out = _flat(head(host.forward([changed], [0, 2, 3])[0])[0])
        assert torch.allclose(out[0, :cut], base[0, :cut], atol=1e-5), cut
        assert not torch.allclose(out[0, cut], base[0, cut], atol=1e-5), cut


def test_right_padding_does_not_change_real_rows() -> None:
    head = _head()
    states = _states(b=1, t=9)
    padded = torch.cat([states, torch.zeros(1, 6, 3, 32)], dim=1)
    assert torch.allclose(_flat(head(padded)[0])[:, :9], _flat(head(states)[0]), atol=1e-6)


# -- streaming ----------------------------------------------------------------------


def test_streaming_equals_batch() -> None:
    head = _head()
    states = _states(b=3, t=40)
    batch, final = head(states)
    state = None
    worst = 0.0
    for t in range(states.shape[1]):
        out, state = head.step(states[:, t], state)
        assert out.label_logits.shape == (3, N_LABELS) and out.intensity.shape == (3,)
        worst = max(worst, float((_flat(out) - _flat(batch)[:, t]).abs().max()))
    assert worst < 1e-5, worst
    assert torch.allclose(state, final, atol=1e-5)
    print(f"\n  streaming vs batch, 40 tokens: largest difference {worst:.2e}")


def test_streaming_one_text_without_a_batch_dimension() -> None:
    head = _head()
    states = _states(b=1, t=15)
    batch = _flat(head(states)[0])[0]
    state = None
    for t in range(15):
        out, state = head.step(states[0, t], state)
        assert out.label_logits.shape == (N_LABELS,) and out.intensity.shape == ()
        assert torch.allclose(_flat(out), batch[t], atol=1e-5)


def test_streaming_in_chunks_equals_batch() -> None:
    head = _head()
    states = _states(t=30)
    batch = _flat(head(states)[0])
    first, state = head(states[:, :11])
    second, _ = head(states[:, 11:], state)
    assert torch.allclose(torch.cat([_flat(first), _flat(second)], 1), batch, atol=1e-5)


def test_half_precision_states_are_read_as_floats() -> None:
    head = _head()
    states = _states()
    assert torch.allclose(_flat(head(states.half())[0]), _flat(head(states)[0]), atol=2e-2)


# -- outputs -> knobs and latents ---------------------------------------------------

_LO = np.array([-1.0 if n in SIGNED else 0.0 for n in KNOB_NAMES])


def _one_hot_output(rows: list[tuple[str, float, str | None]]) -> HeadOutput:
    logits = torch.full((len(rows), N_LABELS), -30.0)
    cues = torch.full((len(rows), N_CUES), -30.0)
    for t, (label, _, cue) in enumerate(rows):
        logits[t, labels.LABEL_INDEX[label]] = 30.0
        cues[t, labels.CUE_INDEX[cue]] = 30.0
    return HeadOutput(logits, torch.tensor([i for _, i, _ in rows]), cues)


def test_to_face_shapes_and_ranges() -> None:
    out, _ = _head()(_states(b=1, t=25))
    one = HeadOutput(out.label_logits[0], out.intensity[0], out.cue_logits[0])
    track = to_face(one)
    assert track.mixture.shape == (25, N_LABELS) and track.intensity.shape == (25,)
    assert track.cue.shape == (25,) and track.cue.min() >= 0 and track.cue.max() < N_CUES
    assert track.knobs.shape == (25, len(KNOB_NAMES)) == (25, 26)
    assert track.latent.shape == (25, LATENT) == (25, 16)
    assert (track.knobs >= _LO - 1e-6).all() and (track.knobs <= 1 + 1e-6).all()
    assert np.isfinite(track.latent).all() and np.abs(track.latent).max() < 20
    assert np.allclose(track.mixture.sum(-1), 1, atol=1e-5)


def test_a_confident_head_draws_exactly_the_labelled_face() -> None:
    rows = [("joy", 0.8, None), ("sadness", 0.5, "uncertain"), ("neutral", 0.0, None)]
    rows += [("amused", 0.7, "wink"), ("fear", 1.0, None)]
    track = to_face(_one_hot_output(rows), max_step=None)
    for t, (label, intensity, cue) in enumerate(rows):
        assert np.allclose(track.knobs[t], labels.knobs(label, intensity, cue), atol=1e-5)
        assert track.cue[t] == labels.CUE_INDEX[cue]


def test_to_face_applies_the_slew_limit_of_the_training_tracks() -> None:
    rows = [("neutral", 0.0, None)] * 3 + [("anger", 1.0, None)] * 8
    jumpy = to_face(_one_hot_output(rows), max_step=None).knobs
    eased = to_face(_one_hot_output(rows)).knobs
    assert np.abs(np.diff(jumpy, axis=0)).max() > labels.DEFAULT_MAX_STEP
    assert np.abs(np.diff(eased, axis=0)).max() <= labels.DEFAULT_MAX_STEP + 1e-6
    assert np.allclose(eased[-1], jumpy[-1], atol=1e-5)
    spans = [labels.Span(3, 11, "anger", 1.0)]
    assert np.allclose(eased, labels.track(spans, 11, lookahead=0), atol=1e-5)


def test_latents_decode_to_the_face_the_knobs_describe() -> None:
    """Head output -> knobs -> mapper -> decoder lands near the true render."""
    from bitmap_face.face32 import targets
    from bitmap_face.face32.parts import FaceParams, render

    rows = [("joy", 0.6, None), ("sadness", 0.6, None), ("surprise", 1.0, None)]
    track = to_face(_one_hot_output(rows), max_step=None)
    with torch.no_grad():
        drawn = targets.autoencoder().decode(torch.from_numpy(track.latent)).numpy()
    wrong = [
        int((drawn[t] != render(FaceParams.from_vector(track.knobs[t]))).sum()) for t in range(3)
    ]
    assert max(wrong) <= 12, wrong


def test_face_stream_equals_to_face() -> None:
    head = _head()
    states = _states(b=1, t=30, seed=5)[0]
    out, _ = head(states[None])
    track = to_face(HeadOutput(out.label_logits[0], out.intensity[0], out.cue_logits[0]))
    stream = FaceStream(head)
    for t in range(30):
        knobs, latent = stream.push(states[t])
        assert knobs.shape == (26,) and latent.shape == (16,)
        assert np.allclose(knobs, track.knobs[t], atol=1e-4), t
        assert np.allclose(latent, track.latent[t], atol=1e-3), t
    stream.reset()
    knobs, _ = stream.push(states[0])
    assert np.allclose(knobs, track.knobs[0], atol=1e-4)


def test_knobs_from_mixture_with_cue_weights() -> None:
    w = np.zeros(N_LABELS)
    w[labels.LABEL_INDEX["joy"]] = 1.0
    none = np.eye(N_CUES)[0]
    assert np.array_equal(
        labels.knobs_from_mixture(w, 0.5, none), labels.knobs_from_mixture(w, 0.5)
    )
    for name in labels.CUE_NAMES:
        c = np.eye(N_CUES)[labels.CUE_INDEX[name]]
        assert np.allclose(labels.knobs_from_mixture(w, 0.5, c), labels.knobs("joy", 0.5, name))
    with pytest.raises(ValueError):
        labels.knobs_from_mixture(w, 0.5, [1.0, 0.0])
    with pytest.raises(ValueError):
        labels.knobs_from_mixture(w, 0.5, np.zeros(N_CUES))


def test_checkpoint_round_trip(tmp_path) -> None:
    head = _head()
    path = tmp_path / "nested" / "head.pt"
    save_head(head, path, {"host": "tinyhost", "layers": [0, 2, 3], "lookahead": 4})
    again, meta = load_head(path)
    assert meta == {"host": "tinyhost", "layers": [0, 2, 3], "lookahead": 4}
    assert again.cfg == head.cfg and not again.training
    states = _states()
    assert torch.equal(_flat(again(states)[0]), _flat(head(states)[0]))
