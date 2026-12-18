"""
GoEmotions is somebody else's file from the internet and the baseline is the
number later work is judged against, so both get the strict treatment: the
parser refuses what it does not understand, and the metrics are checked by
hand on a case small enough to do on paper.

None of this needs the network. The fixture is twelve invented comments in the
GoEmotions format; the one test that downloads is opt-in:

    BITMAP_FACE_NETWORK=1 pytest tests/test_express_data.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from bitmap_face.express import baseline as B
from bitmap_face.express import data as D
from bitmap_face.express import labels as L

FIXTURE = Path(__file__).parent / "fixtures" / "goemotions_tiny.tsv"


# -- parsing ------------------------------------------------------------------


def test_fixture_parses() -> None:
    examples = D.parse_tsv(FIXTURE)
    assert len(examples) == 12
    assert examples[0] == D.Example("Thank you so much, this made my day!", (15,), "fix0001")
    assert examples[1].labels == (6, 7)
    assert L.GOEMOTIONS[15] == "gratitude"


def test_quotes_and_odd_characters_are_just_text(tmp_path: Path) -> None:
    p = tmp_path / "x.tsv"
    p.write_text(
        '"Unbalanced quote, =SUM(A1) and a , comma\t0,27\tid1\n\u00e9\u00e8 \U0001f600\t3\tid2\n'
    )
    a, b = D.parse_tsv(p)
    assert a.text.startswith('"Unbalanced') and a.labels == (0, 27)
    assert b.text == "\u00e9\u00e8 \U0001f600"


@pytest.mark.parametrize(
    "line, fragment",
    [
        ("only text\t3\n", "expected 3 fields, found 2"),
        ("a\tb\t3\tid\n", "expected 3 fields, found 4"),
        ("text\tjoy\tid\n", "not integers"),
        ("text\t3,\tid\n", "not integers"),
        ("text\t28\tid\n", "outside 0..27"),
        ("text\t-1\tid\n", "outside 0..27"),
        ("text\t1.5\tid\n", "not integers"),
        ("  \t3\tid\n", "empty text"),
    ],
)
def test_malformed_lines_stop_the_parse_with_a_line_number(
    tmp_path: Path, line: str, fragment: str
) -> None:
    p = tmp_path / "bad.tsv"
    p.write_text("fine\t27\tid0\n" + line)
    with pytest.raises(D.DataError, match="bad.tsv:2: .*" + fragment):
        D.parse_tsv(p)


def test_offline_fetch_refuses_a_missing_or_altered_cache(tmp_path: Path) -> None:
    with pytest.raises(D.DataError, match="not cached"):
        D.fetch(tmp_path, download=False)
    for name in D.FILES:
        (tmp_path / name).write_text("not the real file\n")
    with pytest.raises(D.DataError, match="SHA-256"):
        D.fetch(tmp_path, download=False)
    with pytest.raises(ValueError):
        D.load("validation", tmp_path, download=False)


def test_cache_location(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BITMAP_FACE_CACHE", raising=False)
    assert D.cache_dir() == D.ROOT / "data" / "express" / "cache" / "goemotions"
    monkeypatch.setenv("BITMAP_FACE_CACHE", str(tmp_path))
    assert D.cache_dir() == tmp_path / "goemotions"


def test_the_cache_is_gitignored() -> None:
    assert "data/express/cache/" in (D.ROOT / ".gitignore").read_text().splitlines()


@pytest.mark.skipif(
    os.environ.get("BITMAP_FACE_NETWORK") != "1", reason="set BITMAP_FACE_NETWORK=1 to download"
)
def test_official_files_download_and_match_their_pins(tmp_path: Path) -> None:
    for split, (_, n) in zip(D.SPLITS, [D.FILES[f"{s}.tsv"] for s in D.SPLITS]):
        assert len(D.load(split, tmp_path)) == n


# -- targets and metrics ------------------------------------------------------


def test_native_and_mapped_targets() -> None:
    examples = D.parse_tsv(FIXTURE)
    y = B.native_targets(examples)
    assert y.shape == (12, 28) and y.sum() == 15
    m = B.to_mapped(y)
    assert m.shape == (12, len(L.REACHABLE_LABELS))
    col = {name: i for i, name in enumerate(L.REACHABLE_LABELS)}
    assert m[0, col["warm"]] == 1 and m[0].sum() == 1  # gratitude
    assert m[1, col["confused"]] == 1 and m[1, col["curious"]] == 1  # confusion + curiosity
    assert m[2, col["anger"]] == 1 and m[2, col["disgust"]] == 1
    assert m[4, col["sympathetic"]] == 1 and m[4, col["sadness"]] == 1  # caring + remorse


def test_mapping_merges_labels_that_share_a_teaching_label() -> None:
    y = np.zeros((1, 28), dtype=np.int8)
    y[0, [L.GOEMOTIONS.index("annoyance"), L.GOEMOTIONS.index("anger")]] = 1
    assert B.to_mapped(y).sum() == 1


def test_f1_by_hand() -> None:
    #            a  b  c
    t = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]])
    p = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
    s = B.score(t, p, ["a", "b", "c"])
    # a: tp 1 fp 1 fn 1 -> 0.5;  b: tp 2 fp 0 fn 0 -> 1;  c: never true, never predicted -> 0
    assert s["per_label"]["a"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert s["per_label"]["b"]["f1"] == 1.0 and s["per_label"]["c"]["f1"] == 0.0
    assert s["macro_f1"] == 0.5
    assert s["micro_f1"] == 0.75  # tp 3, fp 1, fn 1


def test_majority_baseline_and_distribution() -> None:
    train = np.array([[1, 0], [1, 0], [0, 1]])
    dev = np.array([[1, 0], [0, 1], [1, 1], [1, 0]])
    m = B.majority(train, dev, ["x", "y"])
    assert m["label"] == "x"
    assert m["micro_f1"] == round(2 * 3 / (2 * 3 + 1 + 2), 4)  # tp 3, fp 1, fn 2
    assert m["macro_f1"] == round((6 / 7 + 0) / 2, 4)
    assert B.distribution(dev, ["x", "y"]) == {
        "x": {"count": 3, "share": 0.75},
        "y": {"count": 2, "share": 0.5},
    }


def test_decide_always_answers_something() -> None:
    proba = np.array([[0.9, 0.6, 0.1], [0.2, 0.3, 0.1]])
    assert B.decide(proba, 0.5).tolist() == [[1, 1, 0], [0, 1, 0]]


def test_baseline_learns_the_fixture() -> None:
    """A smoke test of the whole fit path, not a claim about accuracy."""
    pytest.importorskip("sklearn")
    examples = D.parse_tsv(FIXTURE)
    cfg = B.Config(n_features=2**12, n_jobs=1, holdout=0.25)
    x = B.Featurizer(cfg).fit_transform([e.text for e in examples])
    assert x.shape == (12, 2 * 2**12)
    y = B.to_mapped(B.native_targets(examples))
    keep = y.sum(0) > 0  # one-vs-rest needs each column to occur
    names = [n for n, k in zip(L.REACHABLE_LABELS, keep) if k]
    result, pred = B.evaluate(x, y[:, keep], x, y[:, keep], names, cfg)
    assert pred.shape == (12, int(keep.sum()))
    assert result["threshold"] in cfg.thresholds
    assert result["micro_f1"] > result["majority_baseline"]["micro_f1"]
    assert set(result["per_label"]) == set(names)
    assert result["majority_baseline"]["label"] in ("neutral", "warm")


# -- the committed numbers ----------------------------------------------------


def test_committed_baseline_is_about_the_current_labels() -> None:
    """If this fails, the mapping changed: rerun `python -m bitmap_face.express.baseline`."""
    r = json.loads(B.OUT_PATH.read_text())
    assert r["mapping"] == {
        g: {"label": t.label, "intensity": t.intensity} for g, t in L.GOEMOTIONS_TO_FACE.items()
    }
    assert r["teaching_labels"] == list(L.LABELS)
    assert list(r["native"]["per_label"]) == list(L.GOEMOTIONS)
    assert list(r["mapped"]["per_label"]) == list(L.REACHABLE_LABELS)
    assert r["unreachable"]["teaching_labels"] == list(L.UNREACHABLE_LABELS)
    assert r["data"]["sha256"] == {name: digest for name, (digest, _) in D.FILES.items()}
    assert (r["data"]["train"], r["data"]["dev"]) == (43410, 5426)
    for key in ("native", "mapped"):
        block = r[key]
        assert 0 < block["majority_baseline"]["macro_f1"] < block["macro_f1"] < 1
        assert 0 < block["majority_baseline"]["micro_f1"] < block["micro_f1"] < 1
        f1s = [v["f1"] for v in block["per_label"].values()]
        assert block["macro_f1"] == pytest.approx(sum(f1s) / len(f1s), abs=1e-3)
    dev = r["mapped"]["distribution"]["dev"]
    assert sum(v["count"] for v in dev.values()) >= r["data"]["dev"]
