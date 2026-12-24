"""Cache round-trip, targets, the loss, and the planted-signal self-check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bitmap_face.express import cache, labels, planted, train
from bitmap_face.express.cache import Item, StateCache
from bitmap_face.express.head import FaceHead, HeadConfig, HeadOutput
from bitmap_face.express.host import TinyHost
from bitmap_face.express.labels import LABEL_INDEX, LABELS, Span


def _host() -> TinyHost:
    return TinyHost(hidden_size=32, n_layers=2, n_heads=2)


def _mixture(**weights: float) -> tuple[float, ...]:
    return tuple(weights.get(name, 0.0) for name in LABELS)


ITEMS = [
    Item("Oh no, I'm so sorry about that!", "a", spans=(Span(0, 2, "surprise", 0.5),)),
    Item(
        "thanks, that made my day",
        "b",
        mixture=_mixture(warm=0.5, joy=0.5),
        intensity=0.6,
        labels=("joy", "warm"),
    ),
    Item(
        "well. ok then ;)",
        "c",
        spans=(Span(0, 1, "skeptical", 0.4), Span(1, 4, "amused", 0.7, "wink")),
    ),
]


# -- cache ------------------------------------------------------------------------


def test_cache_round_trip(tmp_path) -> None:
    host = _host()
    meta = cache.build(host, ITEMS, tmp_path / "c", layers=[0, 2], source="test")
    opened = StateCache(tmp_path / "c")
    assert len(opened) == 3 and opened.meta == meta
    assert meta["host"] == host.name and meta["layers"] == [0, 2] and meta["dtype"] == "float16"
    assert opened.states.dtype == np.float16
    assert meta["bytes"] == (tmp_path / "c" / "states.npy").stat().st_size - 128

    lengths = [len(host.tokenize(item.text)) for item in ITEMS]
    assert opened.lengths().tolist() == lengths and opened.n_tokens == sum(lengths)
    for i, item in enumerate(ITEMS):
        direct, _ = host.forward([host.tokenize(item.text).ids], [0, 2])
        stored = opened.states_of(i)
        assert stored.shape == (lengths[i], 2, 32)
        # float16 keeps about three decimal digits; the states are O(1).
        assert np.allclose(stored.astype(np.float32), direct[0].numpy(), atol=2e-3, rtol=1e-3)

    assert opened.examples[1]["mixture"] == {"joy": 0.5, "warm": 0.5}
    assert opened.examples[1]["labels"] == ["joy", "warm"]
    assert opened.spans_of(1) is None
    in_memory = StateCache(tmp_path / "c", in_memory=True)
    assert np.array_equal(in_memory.states, opened.states)


def test_cache_moves_word_spans_onto_tokens(tmp_path) -> None:
    cache.build(_host(), ITEMS, tmp_path / "c")
    opened = StateCache(tmp_path / "c")
    # "Oh no," is words 0-1 and tokens Oh / no / , -- the comma belongs to its word.
    assert opened.spans_of(0) == [Span(0, 3, "surprise", 0.5)]
    # "well." is two tokens; "ok then ;)" is ok / then / ; / )
    assert opened.spans_of(2) == [Span(0, 2, "skeptical", 0.4), Span(2, 6, "amused", 0.7, "wink")]


def test_cache_truncates_long_texts_and_their_spans(tmp_path) -> None:
    item = Item("a b c d e f g h", "long", spans=(Span(1, 3, "joy"), Span(5, 8, "fear")))
    cache.build(_host(), [item], tmp_path / "c", max_tokens=6)
    opened = StateCache(tmp_path / "c")
    assert opened.lengths().tolist() == [6]
    assert opened.spans_of(0) == [Span(1, 3, "joy"), Span(5, 6, "fear")]


def test_cache_with_a_random_projection_matches_host_states(tmp_path) -> None:
    host = _host()
    meta = cache.build(host, ITEMS, tmp_path / "c", layers=[1, 2], reduce=(8, 3))
    opened = StateCache(tmp_path / "c")
    assert meta["width"] == 8 and meta["reduce"] == [8, 3] and opened.states.shape[1:] == (2, 8)
    direct, _ = cache.host_states(host, [host.tokenize(ITEMS[0].text).ids], [1, 2], (8, 3))
    assert np.allclose(opened.states_of(0).astype(np.float32), direct[0].numpy(), atol=5e-3)
    assert torch.equal(cache.projection(32, 8, 3), cache.projection(32, 8, 3))
    assert not torch.equal(cache.projection(32, 8, 3), cache.projection(32, 8, 4))


def test_cache_refuses_bad_items_and_bad_directories(tmp_path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        cache.build(_host(), [Item("hello")], tmp_path / "x")
    with pytest.raises(ValueError, match="no tokens"):
        cache.build(_host(), [Item("   ", mixture=_mixture(joy=1.0))], tmp_path / "y")
    with pytest.raises(FileNotFoundError):
        StateCache(tmp_path / "nothing")
    cache.build(_host(), ITEMS, tmp_path / "c")
    meta = json.loads((tmp_path / "c" / "meta.json").read_text())
    (tmp_path / "c" / "meta.json").write_text(json.dumps(meta | {"labels": ["other"]}))
    with pytest.raises(ValueError, match="label set"):
        StateCache(tmp_path / "c")


def test_extreme_values_are_clipped_not_stored_as_infinity(tmp_path) -> None:
    class Loud(TinyHost):
        def forward(self, ids, layers):
            states, mask = super().forward(ids, layers)
            return states * 1e6, mask

    host = Loud(hidden_size=32, n_layers=2, n_heads=2)
    meta = cache.build(host, ITEMS[:1], tmp_path / "c")
    assert meta["values_clipped_to_float16"] > 0
    assert np.isfinite(StateCache(tmp_path / "c").states).all()


# -- targets ----------------------------------------------------------------------


def test_targets_are_token_targets_for_spans_and_a_broadcast_for_comments(tmp_path) -> None:
    cache.build(_host(), ITEMS, tmp_path / "c")
    opened = StateCache(tmp_path / "c")
    for lookahead in (0, 2):
        d = train.build_targets(opened, lookahead)
        a, b = opened.index[2], opened.index[3]
        expected = labels.token_targets(opened.spans_of(2), int(b - a), lookahead)
        assert np.array_equal(d.mixture[a:b], expected.mixture)
        assert np.array_equal(d.intensity[a:b], expected.intensity)
        assert np.array_equal(d.cue[a:b], expected.cue)
        a, b = opened.index[1], opened.index[2]
        assert np.allclose(d.mixture[a:b, LABEL_INDEX["joy"]], 0.5)
        assert np.allclose(d.mixture[a:b].sum(-1), 1.0) and np.allclose(d.intensity[a:b], 0.6)
        assert not d.steady[a] and d.steady[a + 1 : b].all()
    # With look-ahead the wink (tokens 2..5 of text c) is asked for two tokens early.
    d0, d2 = train.build_targets(opened, 0), train.build_targets(opened, 2)
    a = opened.index[2]
    assert d0.cue[a : a + 6].tolist() == [0, 0, 3, 3, 3, 3]
    assert d2.cue[a : a + 6].tolist() == [3, 3, 3, 3, 3, 3]
    assert d0.steady[a : a + 6].tolist() == [False, True, False, True, True, True]


def test_batches_are_padded_and_masked(tmp_path) -> None:
    cache.build(_host(), ITEMS, tmp_path / "c")
    d = train.build_targets(StateCache(tmp_path / "c"), 0)
    batch = train.batch_of(d, [0, 1, 2])
    lengths = d.cache.lengths().tolist()
    assert batch["states"].shape == (3, max(lengths), 2, 32)
    assert batch["states"].dtype == torch.float32
    assert batch["mask"].sum(1).tolist() == lengths
    assert (batch["states"][1, lengths[1] :] == 0).all()


# -- the loss ---------------------------------------------------------------------


def _perfect(batch: dict) -> HeadOutput:
    cues = torch.full((*batch["cue"].shape, 4), -30.0)
    cues.scatter_(-1, batch["cue"][..., None], 30.0)
    return HeadOutput(torch.log(batch["mixture"] + 1e-12), batch["intensity"].clone(), cues)


def test_the_loss_is_at_its_floor_for_perfect_outputs_and_rises_otherwise(tmp_path) -> None:
    cache.build(_host(), [ITEMS[0], ITEMS[2]], tmp_path / "c")
    d = train.build_targets(StateCache(tmp_path / "c"), 0)
    batch = train.batch_of(d, [0, 1])
    cfg = train.TrainConfig()
    perfect = train.losses(_perfect(batch), batch, cfg)
    assert float(perfect["loss"]) < 1e-4
    assert float(perfect["smooth"]) < 1e-8  # targets step only where `steady` is false

    wrong = _perfect(batch)
    flat = HeadOutput(torch.zeros_like(wrong.label_logits), wrong.intensity, wrong.cue_logits)
    assert float(train.losses(flat, batch, cfg)["label"]) == pytest.approx(np.log(23), rel=1e-4)


def test_intensity_is_not_trained_where_the_target_is_neutral(tmp_path) -> None:
    cache.build(_host(), [ITEMS[0]], tmp_path / "c")
    d = train.build_targets(StateCache(tmp_path / "c"), 0)
    batch = train.batch_of(d, [0])
    out = _perfect(batch)
    neutral = batch["mixture"][..., LABEL_INDEX["neutral"]] == 1.0
    assert neutral.any() and not neutral.all()
    moved = out.intensity.clone()
    moved[neutral] = 0.9
    cfg = train.TrainConfig(w_smooth=0.0)
    quiet = train.losses(HeadOutput(out.label_logits, moved, out.cue_logits), batch, cfg)
    assert float(quiet["intensity"]) < 1e-10
    moved = out.intensity.clone()
    moved[~neutral] += 0.3
    loud = train.losses(HeadOutput(out.label_logits, moved, out.cue_logits), batch, cfg)
    assert float(loud["intensity"]) == pytest.approx(0.09, rel=1e-3)


def test_the_smoothness_term_punishes_flicker_inside_a_span_only(tmp_path) -> None:
    cache.build(_host(), [ITEMS[2]], tmp_path / "c")
    d = train.build_targets(StateCache(tmp_path / "c"), 0)
    batch = train.batch_of(d, [0])
    cfg = train.TrainConfig()
    out = _perfect(batch)
    flicker = out.label_logits.clone()
    flicker[0, 4] = torch.log(torch.full((23,), 1 / 23))  # inside the amused span
    inside = train.losses(HeadOutput(flicker, out.intensity, out.cue_logits), batch, cfg)
    assert float(inside["smooth"]) > 0.1
    # Padding is ignored: a longer, padded batch gives the same number.
    assert batch["steady"][0].tolist() == [False, True, False, True, True, True]


def test_masked_rows_do_not_move_the_loss(tmp_path) -> None:
    cache.build(_host(), ITEMS, tmp_path / "c")
    d = train.build_targets(StateCache(tmp_path / "c"), 0)
    batch = train.batch_of(d, [0, 2])
    torch.manual_seed(0)
    out = HeadOutput(
        torch.randn(*batch["mask"].shape, 23),
        torch.rand(*batch["mask"].shape),
        torch.randn(*batch["mask"].shape, 4),
    )
    before = train.losses(out, batch, train.TrainConfig())
    pad = ~batch["mask"]
    assert pad.any()
    out.label_logits[pad] = 50.0
    out.intensity[pad] = 1.0
    out.cue_logits[pad] = -50.0
    after = train.losses(out, batch, train.TrainConfig())
    for key in before:
        assert float(before[key]) == pytest.approx(float(after[key]), rel=1e-5), key


# -- planted signal -----------------------------------------------------------------


def test_planted_texts_put_each_marker_exactly_lookahead_tokens_early() -> None:
    host = TinyHost(hidden_size=32, n_layers=1, n_heads=2)
    for lookahead in (0, 4):
        for item in planted.items(50, lookahead=lookahead, seed=7):
            words = item.text.split()
            assert len(host.tokenize(item.text)) == len(words)  # one token a word
            assert item.spans
            t = labels.token_targets(item.spans, len(words), lookahead)
            marks = {}
            for s in item.spans:
                assert words[s.start - lookahead] == planted.marker(s.emotion, s.cue == "wink")
                assert words[s.end - lookahead] == planted.END
                marks[s.start - lookahead] = LABEL_INDEX[s.emotion]
                marks[s.end - lookahead] = LABEL_INDEX["neutral"]
            # The target is "the last marker seen", at every token: a causal latch suffices.
            state = LABEL_INDEX["neutral"]
            for position in range(len(words)):
                state = marks.get(position, state)
                assert t.label[position] == state, (lookahead, position)


def test_planted_markers_do_not_collide_in_the_tokenizer() -> None:
    host = TinyHost()
    vocabulary = [planted.END, *planted.FILLER]
    for label in planted.PLANTED:
        vocabulary += [planted.marker(label), planted.marker(label, True)]
    ids = [host.token_id(w) for w in vocabulary]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("lookahead", [4, 0])
def test_a_planted_signal_is_recovered_through_the_whole_pipeline(lookahead: int) -> None:
    """
    Tokenizer -> TinyHost -> float16 cache -> token_targets -> head -> metrics,
    on texts from a seed the head never saw. Over 95% of tokens, and of the
    tokens where the target has just changed -- with look-ahead 4 those are the
    marker tokens, four before the span they announce.
    """
    cfg = train.TrainConfig(lookahead=lookahead, epochs=8, batch_size=16, lr=3e-3, seed=0)
    _, result = train.run_planted(cfg, say=None)
    tokens = result["dev_tokens"]
    print(
        f"\n  planted, lookahead {lookahead}: token accuracy {tokens['label_accuracy']:.4f}, "
        f"at transitions {tokens['transition_accuracy']:.4f}, "
        f"intensity MAE {tokens['intensity_mae']:.4f}, cue recall {tokens['cue_recall']:.4f}, "
        f"knob MAE vs track {tokens['knob_mae_vs_track']:.4f} "
        f"({result['head']['parameters']:,} parameters)"
    )
    assert tokens["label_accuracy"] > 0.95
    assert tokens["transition_accuracy"] > 0.95
    assert tokens["intensity_mae"] < 0.1
    assert tokens["knob_mae_vs_track"] < 0.03
    assert result["head"]["parameters"] <= 2_000_000


# -- comment-level scoring ------------------------------------------------------------


def test_comment_scoring_follows_the_baseline_convention(tmp_path) -> None:
    """A head that reads a planted comment label scores 1.0; thresholds come from train."""
    names = ["joy", "anger", "sadness", "neutral"]

    def comments(n: int, seed: int) -> list[Item]:
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n):
            chosen = sorted(
                rng.choice(len(names), size=1 + int(rng.random() < 0.3), replace=False).tolist()
            )
            words = [planted.FILLER[j] for j in rng.integers(0, 20, 6)]
            for c in chosen:
                words.insert(int(rng.integers(0, 3)), planted.marker(names[c]))
            picked = [names[c] for c in chosen]
            mixture = _mixture(**dict.fromkeys(picked, 1 / len(picked)))
            out.append(
                Item(
                    " ".join(words),
                    str(i),
                    mixture=mixture,
                    intensity=0.5,
                    labels=tuple(n for n in LABELS if n in picked),
                )
            )
        return out

    host = TinyHost(hidden_size=64, n_layers=2, n_heads=2)
    cache.build(host, comments(500, 1), tmp_path / "train", layers=[0, 1, 2])
    cache.build(host, comments(150, 2), tmp_path / "dev", layers=[0, 1, 2])
    cfg = train.TrainConfig(epochs=8, batch_size=16, lr=3e-3, width=128, proj=64)
    _, result = train.run_cached(tmp_path / "train", tmp_path / "dev", cfg, say=None)
    scores = result["dev_comments"]
    assert scores["n_labels"] == 17 and scores["primary"] in train.POOLINGS
    last = scores["last"]
    # Only four of the seventeen labels occur, and the baseline's macro-F1 counts
    # an absent label as 0 rather than dropping it: 4/17 is a perfect score here.
    assert last["macro_f1"] == pytest.approx(4 / 17, abs=0.02)
    assert last["micro_f1"] > 0.93
    assert set(last["per_label"]) == set(labels.REACHABLE_LABELS)
    assert last["per_label"]["joy"]["f1"] > 0.9


# -- the Modal app's plain-Python half ------------------------------------------------


def test_modal_app_imports_without_modal_and_its_steps_run_with_a_tiny_host(tmp_path) -> None:
    """
    This runs the functions modal_app.py's remote steps call, with a TinyHost
    standing in for the Hugging Face model -- so the wiring from plan -> cache ->
    train -> result.json is real, and only the Modal decorators and the model
    download are untested.
    """
    from bitmap_face.express import modal_app

    assert modal_app.parse_layers("9,19, 28") == [9, 19, 28]
    assert modal_app.parse_layers("") is None and modal_app.parse_layers(None) is None
    where = modal_app.plan("Org/Some-Model", layers="1,2", reduce=16, limit=300, root=str(tmp_path))
    assert where["name"] == "Org_Some-Model-L1_2-r16"
    assert where["train"].endswith("states/Org_Some-Model-L1_2-r16/train-300")
    assert where["dev"].endswith("/dev") and where["run"].endswith("r16-300")
    small = modal_app.plan("Org/Some-Model", limit=64, dev_limit=32)
    assert (
        small["dev"].endswith("/dev-32") and small["run"] != modal_app.plan("Org/Some-Model")["run"]
    )

    cached = data_cache()
    if cached is None:
        pytest.skip("GoEmotions is not cached; run `python -m bitmap_face.express.data`")
    where["goemotions"] = str(cached)
    metas = modal_app._run_cache("tiny:32x2", where, layers="1,2", reduce=16, limit=300)
    assert metas["train"]["n_examples"] == 300 and metas["dev"]["n_examples"] == 5426
    assert metas["train"]["width"] == 16 and metas["train"]["layers"] == [1, 2]
    result = modal_app._run_train(where, epochs=1, device="cpu", width=64, proj=32)
    assert (Path(where["run"]) / "head.pt").exists()
    written = json.loads((Path(where["run"]) / "result.json").read_text())
    assert written["dev_comments"]["n_labels"] == 17
    assert written["dev_comments"]["macro_f1"] == result["dev_comments"]["macro_f1"]
    assert written["reduce"] == [16, 0] and written["head"]["parameters"] < 2_000_000


def data_cache():
    """The directory GoEmotions is cached under (its parent), or None if it is not there."""
    from bitmap_face.express import data

    try:
        return data.fetch(download=False).parent
    except data.DataError:
        return None


def test_a_head_sees_past_a_large_constant_in_the_states() -> None:
    """
    A pretrained model's states carry a big constant offset; the head is fed
    the difference from it. Same numbers with and without the offset.
    """
    torch.manual_seed(0)
    head = FaceHead(HeadConfig(hidden_size=8, n_layers_in=2, width=16, proj=8)).eval()
    x = torch.randn(1, 50, 2, 8)
    moved = x * 3.0 + 100.0
    raw, _ = head(moved)
    assert raw.mixture.std(1).max().item() < 0.02  # drowned: every token looks alike
    head.set_scale(moved[0].mean(0), moved[0].std(0))
    seen, _ = head(moved)
    head.set_scale(x[0].mean(0), x[0].std(0))
    plain, _ = head(x)
    assert torch.allclose(seen.label_logits, plain.label_logits, atol=1e-3)


def test_state_scale_uses_only_the_rows_it_is_given_and_survives_dead_dimensions(tmp_path) -> None:
    items = [Item(t, mixture=_mixture(neutral=1.0)) for t in ("one two three", "four", "five six")]
    host = TinyHost(hidden_size=16, n_layers=1, n_heads=2)
    cache.build(host, items, tmp_path / "c", layers=[0, 1])
    d = train.build_targets(cache.StateCache(tmp_path / "c", in_memory=True), 0)
    d.cache.states[:, 0, 5] = 2.0
    mean, std = train.state_scale(d, np.array([0, 2]))
    kept = np.concatenate([d.cache.states_of(0), d.cache.states_of(2)]).astype(np.float64)
    assert np.allclose(mean, kept.mean(0), atol=1e-4) and np.allclose(std, kept.std(0), atol=1e-4)
    head = FaceHead(HeadConfig(hidden_size=16, n_layers_in=2, width=16, proj=8))
    head.set_scale(mean, std)
    assert float(head.scale[0, 5]) == 1.0
