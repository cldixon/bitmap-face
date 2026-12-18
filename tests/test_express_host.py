"""Hosts: tokenizer offsets, layer selection, causality, and HFHost against a tiny local model."""

from __future__ import annotations

import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from bitmap_face.express.host import (
    HFHost,
    Host,
    TinyHost,
    default_layers,
    make_host,
    pad,
    resolve_layers,
)

TEXT = "Oh no, I'm so sorry -- that's AWFUL!  Truly."


def test_tinyhost_satisfies_the_protocol_and_reports_its_shape() -> None:
    host = TinyHost(hidden_size=32, n_layers=2, n_heads=2)
    assert isinstance(host, Host)
    assert (host.hidden_size, host.n_layers) == (32, 2)
    assert not any(p.requires_grad for p in host.parameters())


def test_tinyhost_offsets_are_exact_and_cover_every_non_space_character() -> None:
    host = TinyHost(hidden_size=32, n_layers=1, n_heads=2)
    tokens = host.tokenize(TEXT)
    assert len(tokens.ids) == len(tokens.offsets) == len(tokens) > 0
    covered = set()
    for a, b in tokens.offsets:
        assert 0 <= a < b <= len(TEXT) and not TEXT[a:b].isspace()
        covered.update(range(a, b))
    assert covered == {i for i, c in enumerate(TEXT) if not c.isspace()}
    assert list(tokens.offsets) == sorted(tokens.offsets)
    assert all(0 <= i < host.vocab_size for i in tokens.ids)


def test_tinyhost_tokenizer_ignores_case_and_is_stable_across_processes() -> None:
    host = TinyHost(hidden_size=32, n_layers=1, n_heads=2)
    assert host.tokenize("Sorry").ids == host.tokenize("sorry").ids
    code = (
        "from bitmap_face.express.host import TinyHost;"
        "print(TinyHost(hidden_size=32, n_layers=1, n_heads=2).tokenize('so sorry!').ids)"
    )
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert other.stdout.strip() == str(host.tokenize("so sorry!").ids)


def test_tinyhost_weights_depend_on_the_seed_and_on_nothing_else() -> None:
    a = TinyHost(hidden_size=32, n_layers=2, n_heads=2, seed=3)
    torch.manual_seed(99)
    torch.randn(5)
    b = TinyHost(hidden_size=32, n_layers=2, n_heads=2, seed=3)
    c = TinyHost(hidden_size=32, n_layers=2, n_heads=2, seed=4)
    ids = [list(a.tokenize(TEXT).ids)]
    assert torch.equal(a.forward(ids, [0, 2])[0], b.forward(ids, [0, 2])[0])
    assert not torch.equal(a.forward(ids, [0, 2])[0], c.forward(ids, [0, 2])[0])


def test_forward_returns_the_layers_asked_for_in_order() -> None:
    host = TinyHost(hidden_size=32, n_layers=3, n_heads=2)
    ids = [list(host.tokenize(TEXT).ids), [5, 6, 7]]
    states, mask = host.forward(ids, [0, 1, 2, 3])
    assert states.shape == (2, len(ids[0]), 4, 32)
    assert mask.sum(1).tolist() == [len(ids[0]), 3]
    picked, _ = host.forward(ids, [-1, 1])
    assert torch.equal(picked[:, :, 0], states[:, :, 3])
    assert torch.equal(picked[:, :, 1], states[:, :, 1])


def test_tinyhost_is_causal_and_padding_changes_nothing() -> None:
    host = TinyHost(hidden_size=32, n_layers=3, n_heads=2)
    ids = list(host.tokenize(TEXT).ids)
    cut = 5
    changed = ids[:cut] + [(i + 17) % host.vocab_size for i in ids[cut:]]
    a, _ = host.forward([ids], [0, 2, 3])
    b, _ = host.forward([changed], [0, 2, 3])
    assert torch.allclose(a[0, :cut], b[0, :cut], atol=1e-5)
    assert not torch.allclose(a[0, cut:], b[0, cut:], atol=1e-3)
    batch, _ = host.forward([ids[:4], ids], [0, 2, 3])
    alone, _ = host.forward([ids[:4]], [0, 2, 3])
    assert torch.allclose(batch[0, :4], alone[0], atol=1e-5)


def test_tinyhost_reads_past_its_position_table() -> None:
    host = TinyHost(hidden_size=32, n_layers=1, n_heads=2, max_len=8)
    states, _ = host.forward([list(range(20))], [1])
    assert states.shape == (1, 20, 1, 32) and torch.isfinite(states).all()


def test_layer_helpers() -> None:
    assert resolve_layers([0, -1, 2], 4) == (0, 4, 2)
    with pytest.raises(ValueError):
        resolve_layers([5], 4)
    with pytest.raises(ValueError):
        resolve_layers([4, -1], 4)
    with pytest.raises(ValueError):
        resolve_layers([], 4)
    assert default_layers(28)[-1] == 28 and len(default_layers(28)) == 3
    assert default_layers(4) == (1, 3, 4)
    assert default_layers(1, 3) == (0, 1)
    with pytest.raises(ValueError):
        pad([])


def test_make_host() -> None:
    host = make_host("tiny:64x2")
    assert isinstance(host, TinyHost) and (host.hidden_size, host.n_layers) == (64, 2)
    with pytest.raises(ValueError):
        make_host("gpt")
    for original in (host, TinyHost(hidden_size=32, n_layers=1, n_heads=2, vocab_size=500, seed=9)):
        again = make_host(original.name)
        assert isinstance(again, TinyHost) and again.name == original.name
        ids = [[1, 2, 3, 4]]
        assert torch.equal(again.forward(ids, [-1])[0], original.forward(ids, [-1])[0])


# -- HFHost, against a model built here -----------------------------------------
#
# No pretrained weights can be downloaded where this was written, so these build
# a two-layer Qwen2 from a config with random weights and a word-level tokenizer
# from a ten-word vocabulary, save both to a temporary directory, and load that
# directory the way a hub repo would be loaded. They prove the wrapper drives the
# transformers API correctly; they say nothing about any real model.


@pytest.fixture(scope="module")
def tiny_hf_dir(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = [
        "[PAD]",
        "[UNK]",
        "oh",
        "no",
        "i",
        "am",
        "so",
        "sorry",
        "that",
        "is",
        "awful",
        ",",
        ".",
        "!",
    ]
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    tok.normalizer = tokenizers.normalizers.Lowercase()
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]"
    )
    config = transformers.Qwen2Config(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(config)
    path = tmp_path_factory.mktemp("tiny-qwen2")
    model.save_pretrained(path)
    # The tokenizer goes in beside the model, not into the same directory: next
    # to a Qwen2 config AutoTokenizer would read the file as Qwen's own BPE.
    fast.save_pretrained(path / "tokenizer")
    return path


def _load(path, **kwargs) -> HFHost:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    return HFHost(str(path), local_files_only=True, device="cpu", tokenizer=tokenizer, **kwargs)


@pytest.fixture(scope="module")
def hf_host(tiny_hf_dir) -> HFHost:
    return _load(tiny_hf_dir)


def test_hfhost_reports_the_models_shape(hf_host: HFHost) -> None:
    assert isinstance(hf_host, Host)
    assert (hf_host.hidden_size, hf_host.n_layers) == (32, 2)
    assert hf_host.name.startswith("hf:")
    assert not any(p.requires_grad for p in hf_host.model.parameters())
    assert not hf_host.model.training


def test_hfhost_offsets_point_at_the_text(hf_host: HFHost) -> None:
    text = "Oh no, I am so sorry!"
    tokens = hf_host.tokenize(text)
    pieces = [text[a:b].lower() for a, b in tokens.offsets]
    assert pieces == ["oh", "no", ",", "i", "am", "so", "sorry", "!"]
    assert len(tokens.ids) == len(pieces)


def test_hfhost_selects_layers_and_matches_the_model(hf_host: HFHost) -> None:
    ids = [list(hf_host.tokenize("oh no , i am so sorry !").ids), [2, 3, 4]]
    states, mask = hf_host.forward(ids, [0, 1, 2])
    assert states.shape == (2, 8, 3, 32) and states.dtype == torch.float32
    assert mask.sum(1).tolist() == [8, 3]
    with torch.no_grad():
        direct = hf_host.model(
            input_ids=torch.tensor([ids[0]]), output_hidden_states=True
        ).hidden_states
    for column, layer in enumerate(direct):
        assert torch.allclose(states[0, :, column], layer[0], atol=1e-5)
    last, _ = hf_host.forward(ids, [-1])
    assert torch.equal(last[:, :, 0], states[:, :, 2])


def test_hfhost_is_causal_and_right_padding_is_harmless(hf_host: HFHost) -> None:
    ids = list(hf_host.tokenize("oh no , i am so sorry !").ids)
    changed = ids[:4] + [7, 8, 9, 10]
    a, _ = hf_host.forward([ids], [0, 1, 2])
    b, _ = hf_host.forward([changed], [0, 1, 2])
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-5)
    batch, _ = hf_host.forward([ids[:3], ids], [0, 1, 2])
    alone, _ = hf_host.forward([ids[:3]], [0, 1, 2])
    assert torch.allclose(batch[0, :3], alone[0], atol=1e-5)


def test_hfhost_loads_in_half_precision(tiny_hf_dir) -> None:
    host = _load(tiny_hf_dir, dtype="float16")
    assert next(host.model.parameters()).dtype == torch.float16
    states, _ = host.forward([[2, 3, 4, 5]], [-1])
    assert states.dtype == torch.float16 and torch.isfinite(states).all()
