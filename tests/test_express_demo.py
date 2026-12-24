"""The exported track: what web/face32/track.html is handed."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.express import demo, labels
from bitmap_face.express.head import (
    FaceHead,
    HeadConfig,
    HeadOutput,
    latents,
    save_head,
    to_face,
)
from bitmap_face.express.host import TinyHost
from bitmap_face.face32.parts import NAMES as KNOB_NAMES
from bitmap_face.face32.parts import SIGNED

TEXT = "Oh no, I'm so sorry -- that sounds awful."
_LO = np.array([-1.0 if n in SIGNED else 0.0 for n in KNOB_NAMES])


def _setup():
    host = TinyHost(hidden_size=32, n_layers=2, n_heads=2)
    torch.manual_seed(0)
    head = FaceHead(HeadConfig(hidden_size=32, n_layers_in=2, width=64, proj=32)).eval()
    return host, head


def test_a_track_has_one_frame_per_token_and_faces_in_range() -> None:
    host, head = _setup()
    result = demo.head_track(head, host, TEXT, layers=[1, 2], lookahead=4)
    tokens = host.tokenize(TEXT)
    assert result["kind"] == "face32-track" and result["host"] == host.name
    assert len(result["frames"]) == len(result["tokens"]) == len(tokens)
    assert [(t["start"], t["end"]) for t in result["tokens"]] == list(tokens.offsets)
    knobs = np.array([f["knobs"] for f in result["frames"]])
    latent = np.array([f["latent"] for f in result["frames"]])
    assert knobs.shape == (len(tokens), 26) and latent.shape == (len(tokens), 16)
    assert (knobs >= _LO - 1e-4).all() and (knobs <= 1 + 1e-4).all()
    assert np.abs(np.diff(knobs, axis=0)).max() <= labels.DEFAULT_MAX_STEP + 1e-3
    for f in result["frames"]:
        assert f["label"] in labels.LABELS and 0 <= f["p"] <= 1 and 0 <= f["intensity"] <= 1
        assert f["cue"] is None or f["cue"] in labels.CUE_NAMES
    json.dumps(result)  # plain JSON all the way down


def test_the_streamed_track_equals_the_batch_one() -> None:
    host, head = _setup()
    result = demo.head_track(head, host, TEXT, layers=[1, 2])
    states, _ = host.forward([host.tokenize(TEXT).ids], [1, 2])
    with torch.no_grad():
        out, _ = head(states)
    batch = to_face(HeadOutput(out.label_logits[0], out.intensity[0], out.cue_logits[0]))
    assert np.allclose([f["knobs"] for f in result["frames"]], batch.knobs, atol=2e-4)
    # Latents are the mapper's for the knobs as rounded into the JSON (see demo._frame),
    # so they are compared through the same rounding.
    written = np.array([f["knobs"] for f in result["frames"]], dtype=np.float32)
    assert np.allclose([f["latent"] for f in result["frames"]], latents(written), atol=1e-4)


def test_a_track_from_a_checkpoint_rebuilds_the_host_by_name(tmp_path) -> None:
    host, head = _setup()
    save_head(head, tmp_path / "h.pt", {"host": host.name, "layers": [1, 2], "lookahead": 4})
    again = demo.from_checkpoint(tmp_path / "h.pt", TEXT)
    direct = demo.head_track(head, host, TEXT, layers=[1, 2], lookahead=4)
    assert again["frames"] == direct["frames"] and again["lookahead"] == 4


def test_write_keeps_an_index_of_tracks(tmp_path) -> None:
    host, head = _setup()
    result = demo.head_track(head, host, TEXT, layers=[1, 2])
    demo.write(result, tmp_path / "b.json")
    demo.write(result, tmp_path / "a.json")
    assert json.loads((tmp_path / "index.json").read_text()) == ["a", "b"]
    assert json.loads((tmp_path / "a.json").read_text())["text"] == TEXT


def test_committed_tracks_are_well_formed() -> None:
    names = json.loads((demo.TRACKS / "index.json").read_text())
    assert names, "no tracks committed"
    for name in names:
        t = json.loads((demo.TRACKS / f"{name}.json").read_text())
        assert t["kind"] == "face32-track" and len(t["frames"]) == len(t["tokens"]) > 0
        knobs = np.array([f["knobs"] for f in t["frames"]])
        assert knobs.shape[1] == 26 and (knobs >= _LO - 1e-4).all() and (knobs <= 1 + 1e-4).all()
        assert all(len(f["latent"]) == 16 for f in t["frames"])
        assert t["tokens"][-1]["end"] <= len(t["text"].encode("utf-16-le")) // 2
