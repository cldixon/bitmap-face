"""
The floor: hashed n-grams and logistic regression on GoEmotions.

The face head will read a language model's hidden states. Whatever it scores,
the question is "compared to what" -- and the honest comparison is a model that
sees only the surface of the text. This is that model: word and character
n-grams hashed into a fixed number of buckets, tf-idf, and one logistic
regression per label. If a probe on hidden states cannot beat it, the hidden
states are not earning their keep.

It is scored twice on the official dev split, training on the official train
split both times:

- **native**: the 28 GoEmotions labels, comparable to published numbers;
- **mapped**: the teaching labels GoEmotions reaches through
  `labels.GOEMOTIONS_TO_FACE` -- the task the head will actually be given.

Both are multi-label (a comment can carry several emotions), scored with
macro- and micro-F1. The decision threshold is one number shared by all labels,
chosen on a slice held out of *train*; dev is never used to choose anything.
The majority-class baseline (always answer the commonest label) is reported
beside each so the F1s have a zero to be read against.

    python -m bitmap_face.express.baseline     # writes data/express/baseline.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from bitmap_face.express import data
from bitmap_face.express.labels import (
    GOEMOTIONS,
    GOEMOTIONS_TO_FACE,
    LABELS,
    REACHABLE_LABELS,
    UNREACHABLE_LABELS,
    unreachable_expressions,
)

OUT_PATH = data.ROOT / "data" / "express" / "baseline.json"


@dataclass(frozen=True)
class Config:
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 5)  # within word boundaries
    n_features: int = 2**18  # buckets per vectorizer; the two are concatenated
    lowercase: bool = True
    sublinear_tf: bool = True
    C: float = 2.0  # chosen on the train holdout among 0.25..4; the curve is flat
    class_weight: str | None = "balanced"
    solver: str = "lbfgs"
    max_iter: int = 200
    #: Share of train held out to choose the threshold. The model scored on dev
    #: is refitted on all of train afterwards.
    holdout: float = 0.1
    thresholds: tuple[float, ...] = tuple(round(0.1 + 0.05 * i, 2) for i in range(17))
    seed: int = 0
    n_jobs: int = 2


# -- targets ------------------------------------------------------------------

#: GoEmotions id -> column in the mapped target matrix.
_MAPPED_COLUMN = {name: i for i, name in enumerate(REACHABLE_LABELS)}
NATIVE_TO_MAPPED: tuple[int, ...] = tuple(
    _MAPPED_COLUMN[GOEMOTIONS_TO_FACE[g].label] for g in GOEMOTIONS
)


def native_targets(examples: Sequence[data.Example]) -> np.ndarray:
    """(n, 28) 0/1: one column per GoEmotions label."""
    y = np.zeros((len(examples), len(GOEMOTIONS)), dtype=np.int8)
    for row, e in enumerate(examples):
        y[row, list(e.labels)] = 1
    return y


def to_mapped(y_native: np.ndarray) -> np.ndarray:
    """(n, 28) GoEmotions indicators -> (n, reachable teaching labels) indicators."""
    y = np.zeros((len(y_native), len(REACHABLE_LABELS)), dtype=np.int8)
    for g, column in enumerate(NATIVE_TO_MAPPED):
        y[:, column] |= y_native[:, g].astype(np.int8)
    return y


# -- metrics ------------------------------------------------------------------


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> tuple[np.ndarray, ...]:
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return precision, recall, f1


def score(y_true: np.ndarray, y_pred: np.ndarray, names: Sequence[str]) -> dict:
    """
    Multi-label F1. Macro is the plain mean of per-label F1 over every label in
    `names` (a label never predicted scores 0, it is not dropped); micro pools
    every decision.
    """
    t, p = y_true.astype(bool), y_pred.astype(bool)
    tp = (t & p).sum(0).astype(np.float64)
    fp = (~t & p).sum(0).astype(np.float64)
    fn = (t & ~p).sum(0).astype(np.float64)
    precision, recall, f1 = _f1(tp, fp, fn)
    _, _, micro = _f1(tp.sum(), fp.sum(), fn.sum())
    return {
        "macro_f1": round(float(f1.mean()), 4),
        "micro_f1": round(float(micro), 4),
        "per_label": {
            name: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(t[:, i].sum()),
            }
            for i, name in enumerate(names)
        },
    }


def majority(y_train: np.ndarray, y_true: np.ndarray, names: Sequence[str]) -> dict:
    """Always answer the label that is commonest in train, and nothing else."""
    top = int(y_train.sum(0).argmax())
    pred = np.zeros_like(y_true)
    pred[:, top] = 1
    s = score(y_true, pred, names)
    return {"label": names[top], "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"]}


def distribution(y: np.ndarray, names: Sequence[str]) -> dict:
    """How often each label occurs, as a count and a share of examples."""
    counts = y.sum(0)
    return {
        name: {"count": int(counts[i]), "share": round(float(counts[i]) / len(y), 4)}
        for i, name in enumerate(names)
    }


# -- the model ----------------------------------------------------------------


class Featurizer:
    """Word and character n-grams, hashed, then tf-idf weighted."""

    def __init__(self, cfg: Config) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

        common = {
            "n_features": cfg.n_features,
            "alternate_sign": False,
            "norm": None,
            "lowercase": cfg.lowercase,
        }
        self._hashers = [
            HashingVectorizer(analyzer="word", ngram_range=cfg.word_ngrams, **common),
            HashingVectorizer(analyzer="char_wb", ngram_range=cfg.char_ngrams, **common),
        ]
        self._tfidf = TfidfTransformer(sublinear_tf=cfg.sublinear_tf)

    def _hash(self, texts: Sequence[str]):
        from scipy.sparse import hstack

        return hstack([h.transform(texts) for h in self._hashers], format="csr")

    def fit_transform(self, texts: Sequence[str]):
        return self._tfidf.fit_transform(self._hash(texts))

    def transform(self, texts: Sequence[str]):
        return self._tfidf.transform(self._hash(texts))


def fit(x, y: np.ndarray, cfg: Config):
    """One binary logistic regression per column of y."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    # scikit-learn 1.10 renamed the regularisation strength: C became alpha = 1/C.
    # The config keeps C (larger = weaker) and is translated for whichever is installed.
    renamed = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    strength = {"alpha": 1.0 / cfg.C} if renamed else {"C": cfg.C}
    base = LogisticRegression(
        **strength,
        class_weight=cfg.class_weight,
        solver=cfg.solver,
        max_iter=cfg.max_iter,
        random_state=cfg.seed,
    )
    return OneVsRestClassifier(base, n_jobs=cfg.n_jobs).fit(x, y)


def decide(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Every label at or over the threshold; if none is, the single likeliest."""
    pred = (proba >= threshold).astype(np.int8)
    empty = pred.sum(1) == 0
    pred[empty, proba[empty].argmax(1)] = 1
    return pred


def choose_threshold(proba: np.ndarray, y: np.ndarray, cfg: Config) -> tuple[float, dict]:
    """The threshold with the best macro-F1 on held-out train, and the whole curve."""
    names = [str(i) for i in range(y.shape[1])]
    curve = {t: score(y, decide(proba, t), names)["macro_f1"] for t in cfg.thresholds}
    best = max(curve, key=lambda t: (curve[t], -abs(t - 0.5)))
    return best, {str(t): v for t, v in curve.items()}


def evaluate(
    x_train, y_train: np.ndarray, x_dev, y_dev: np.ndarray, names: Sequence[str], cfg: Config
) -> tuple[dict, np.ndarray]:
    """Choose a threshold inside train, refit on all of train, score on dev."""
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(y_train))
    n_held = max(1, round(cfg.holdout * len(order)))
    held, kept = order[:n_held], order[n_held:]
    inner = fit(x_train[kept], y_train[kept], cfg)
    threshold, curve = choose_threshold(inner.predict_proba(x_train[held]), y_train[held], cfg)

    model = fit(x_train, y_train, cfg)
    pred = decide(model.predict_proba(x_dev), threshold)
    result = score(y_dev, pred, names)
    result = {
        "n_labels": len(names),
        "macro_f1": result["macro_f1"],
        "micro_f1": result["micro_f1"],
        "threshold": threshold,
        "holdout_macro_f1_by_threshold": curve,
        "majority_baseline": majority(y_train, y_dev, names),
        "per_label": result["per_label"],
    }
    return result, pred


def run(cfg: Config | None = None, directory: Path | None = None, *, download: bool = True) -> dict:
    cfg = cfg or Config()
    started = time.time()
    train = data.load("train", directory, download=download)
    dev = data.load("dev", directory, download=download)

    features = Featurizer(cfg)
    x_train = features.fit_transform([e.text for e in train])
    x_dev = features.transform([e.text for e in dev])
    y_train, y_dev = native_targets(train), native_targets(dev)
    m_train, m_dev = to_mapped(y_train), to_mapped(y_dev)

    native, native_pred = evaluate(x_train, y_train, x_dev, y_dev, GOEMOTIONS, cfg)
    mapped, _ = evaluate(x_train, m_train, x_dev, m_dev, REACHABLE_LABELS, cfg)

    # The other way to get teaching labels: predict GoEmotions, then map. Same
    # features, so the gap between the two is the cost or benefit of the mapping.
    via = score(m_dev, to_mapped(native_pred), REACHABLE_LABELS)
    mapped["via_native_predictions"] = {"macro_f1": via["macro_f1"], "micro_f1": via["micro_f1"]}
    mapped["distribution"] = {
        "train": distribution(m_train, REACHABLE_LABELS),
        "dev": distribution(m_dev, REACHABLE_LABELS),
    }

    return {
        "task": "GoEmotions, multi-label; fit on official train, scored on official dev",
        "model": "hashed word + char n-grams, tf-idf, one-vs-rest logistic regression",
        "config": asdict(cfg),
        "data": {
            "source": data.BASE_URL,
            "license": data.LICENSE,
            "sha256": {name: digest for name, (digest, _) in data.FILES.items()},
            "train": len(train),
            "dev": len(dev),
            "train_multi_label": int((y_train.sum(1) > 1).sum()),
            "dev_multi_label": int((y_dev.sum(1) > 1).sum()),
            "dev_multi_label_after_mapping": int((m_dev.sum(1) > 1).sum()),
        },
        "native": native,
        "mapped": mapped,
        "mapping": {g: asdict(t) for g, t in GOEMOTIONS_TO_FACE.items()},
        "teaching_labels": list(LABELS),
        "unreachable": {
            "teaching_labels": list(UNREACHABLE_LABELS),
            "face_expressions": list(unreachable_expressions()),
            "face_expressions_at_mapped_intensity": list(unreachable_expressions(True)),
        },
        "seconds": round(time.time() - started, 1),
    }


def summary(result: dict) -> str:
    lines = []
    for key in ("native", "mapped"):
        r = result[key]
        m = r["majority_baseline"]
        lines.append(
            f"{key:<7} {r['n_labels']:>2} labels  macro-F1 {r['macro_f1']:.4f}  "
            f"micro-F1 {r['micro_f1']:.4f}  (threshold {r['threshold']})   "
            f"majority '{m['label']}': macro {m['macro_f1']:.4f}  micro {m['micro_f1']:.4f}"
        )
    via = result["mapped"]["via_native_predictions"]
    lines.append(
        f"mapped, via native predictions: macro-F1 {via['macro_f1']:.4f}  "
        f"micro-F1 {via['micro_f1']:.4f}"
    )
    lines.append("mapped class distribution (dev):")
    dist = result["mapped"]["distribution"]["dev"]
    per = result["mapped"]["per_label"]
    for name in sorted(dist, key=lambda n: -dist[n]["count"]):
        lines.append(
            f"  {name:<12} {dist[name]['count']:>5}  {dist[name]['share']:>6.1%}   "
            f"F1 {per[name]['f1']:.3f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--C", type=float, default=Config.C)
    ap.add_argument("--n-features", type=int, default=Config.n_features)
    ap.add_argument("--jobs", type=int, default=Config.n_jobs)
    ap.add_argument("--no-download", action="store_true", help="fail if the data is not cached")
    args = ap.parse_args(argv)

    cfg = Config(C=args.C, n_features=args.n_features, n_jobs=args.jobs)
    result = run(cfg, download=not args.no_download)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(summary(result))
    print(f"wrote {args.out} in {result['seconds']}s")


if __name__ == "__main__":
    main()
