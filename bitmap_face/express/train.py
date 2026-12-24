"""
Train the face head on cached hidden states.

The loss has four parts, per token, averaged over real tokens:

- **labels**: cross-entropy against a distribution over the teaching labels.
  For span labels it is one-hot; for a GoEmotions comment it is the comment's
  mixture (`labels.comment_target`), the same at every token.
- **intensity**: squared error, only where the target is not neutral. Neutral
  has no strength -- its intensity target is 0 by convention, and training on
  that would teach the head to lower intensity when it is unsure, on top of the
  mixture already leaning toward rest.
- **cue**: cross-entropy over (none, about to joke, uncertain, wink).
- **smoothness**: squared change in the predicted mixture and intensity between
  consecutive tokens, counted only where the *target* did not change. It asks
  for a steady face inside a span and says nothing about how fast to turn at
  an edge.

**Look-ahead** is in the targets, not the model: `labels.token_targets` shifts
every span `lookahead` tokens early, so the head is asked at token t what the
text will be doing at t + lookahead. Caches store unshifted labels, so the same
cache trains any look-ahead. Predicted faces are also compared, in knob space,
with `labels.track` -- the smoothed, leading track the labels define.

**Scoring** on GoEmotions follows `baseline.py` so the numbers sit in the same
table: multi-label macro- and micro-F1 over the 17 teaching labels GoEmotions
reaches, a comment's labels being every label at or over one shared threshold
(or the likeliest, if none is), the threshold chosen on a slice held out of
train, dev used for nothing but the final score. One difference, stated in the
output: the baseline refits on all of train after choosing its threshold; the
head is not refitted, so it trains on 90%.

    python -m bitmap_face.express.train goemotions --host tiny:256x4   # the CPU experiment
    python -m bitmap_face.express.train planted --lookahead 4          # pipeline self-check
    python -m bitmap_face.express.train fit --train DIR --dev DIR      # any two caches
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bitmap_face.express import baseline, cache, planted
from bitmap_face.express.cache import StateCache
from bitmap_face.express.head import (
    FaceHead,
    HeadConfig,
    HeadOutput,
    save_head,
    to_knobs,
)
from bitmap_face.express.host import make_host
from bitmap_face.express.labels import (
    DEFAULT_LOOKAHEAD,
    LABEL_INDEX,
    LABELS,
    NEUTRAL_LABEL,
    REACHABLE_LABELS,
    token_targets,
    track,
)

OUT_PATH = cache.data.ROOT / "data" / "express" / "head_tinyhost.json"
_NEUTRAL = LABEL_INDEX[NEUTRAL_LABEL]
_REACHABLE = [LABEL_INDEX[n] for n in REACHABLE_LABELS]


@dataclass(frozen=True)
class TrainConfig:
    lookahead: int = DEFAULT_LOOKAHEAD
    epochs: int = 4
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 0.01
    warmup: float = 0.05  # share of steps; cosine decay after
    w_intensity: float = 1.0
    w_cue: float = 0.5
    w_smooth: float = 0.1
    #: 0 leaves the label loss alone; 1 weights each token by the inverse
    #: frequency of its label, which is what the baseline's `balanced` does.
    class_balance: float = 0.0
    grad_clip: float = 1.0
    proj: int | None = 256
    width: int = 256
    depth: int = 2
    dropout: float = 0.1
    #: Share of the training cache held out: epoch selection, and the decision
    #: threshold for multi-label scoring. Never trained on.
    holdout: float = 0.1
    seed: int = 0
    threads: int = 4
    #: "cpu", "cuda", or "auto" (cuda if there is one). The head is small enough
    #: that a CPU is fine; only CPU has been run.
    device: str = "cpu"


# -- targets ----------------------------------------------------------------------


@dataclass
class TokenData:
    """A cache with its per-token targets built, texts end to end like the states."""

    cache: StateCache
    lookahead: int
    mixture: np.ndarray  # (N, n_labels) float32
    intensity: np.ndarray  # (N,) float32
    cue: np.ndarray  # (N,) int64
    #: (N,) bool: this token's target equals the previous token's, in the same text.
    steady: np.ndarray

    def __len__(self) -> int:
        return len(self.cache)


def build_targets(source: StateCache, lookahead: int) -> TokenData:
    """Per-token targets for every text: `token_targets` for spans, a broadcast for comments."""
    n = source.n_tokens
    mixture = np.zeros((n, len(LABELS)), dtype=np.float32)
    intensity = np.zeros(n, dtype=np.float32)
    cue = np.zeros(n, dtype=np.int64)
    steady = np.zeros(n, dtype=bool)
    for i, example in enumerate(source.examples):
        a, b = int(source.index[i]), int(source.index[i + 1])
        spans = source.spans_of(i)
        if spans is not None:
            t = token_targets(spans, b - a, lookahead)
            mixture[a:b] = t.mixture
            intensity[a:b] = t.intensity
            cue[a:b] = t.cue
            steady[a + 1 : b] = (
                (t.label[1:] == t.label[:-1])
                & (t.cue[1:] == t.cue[:-1])
                & (t.intensity[1:] == t.intensity[:-1])
            )
        else:
            for name, weight in example["mixture"].items():
                mixture[a:b, LABEL_INDEX[name]] = weight
            intensity[a:b] = example["intensity"]
            steady[a + 1 : b] = True
    return TokenData(source, lookahead, mixture, intensity, cue, steady)


def batch_of(d: TokenData, rows: Sequence[int]) -> dict[str, torch.Tensor]:
    """Texts `rows`, right-padded: states (B, T, L, H) float32, targets, and the mask."""
    index = d.cache.index
    lengths = [int(index[i + 1] - index[i]) for i in rows]
    longest = max(lengths)
    shape = d.cache.states.shape[1:]
    states = np.zeros((len(rows), longest, *shape), dtype=np.float16)
    mixture = np.zeros((len(rows), longest, len(LABELS)), dtype=np.float32)
    intensity = np.zeros((len(rows), longest), dtype=np.float32)
    cue = np.zeros((len(rows), longest), dtype=np.int64)
    steady = np.zeros((len(rows), longest), dtype=bool)
    mask = np.zeros((len(rows), longest), dtype=bool)
    for r, i in enumerate(rows):
        a, b, n = int(index[i]), int(index[i + 1]), lengths[r]
        states[r, :n] = d.cache.states[a:b]
        mixture[r, :n] = d.mixture[a:b]
        intensity[r, :n] = d.intensity[a:b]
        cue[r, :n] = d.cue[a:b]
        steady[r, :n] = d.steady[a:b]
        mask[r, :n] = True
    return {
        "states": torch.from_numpy(states).float(),
        "mixture": torch.from_numpy(mixture),
        "intensity": torch.from_numpy(intensity),
        "cue": torch.from_numpy(cue),
        "steady": torch.from_numpy(steady),
        "mask": torch.from_numpy(mask),
    }


# -- the loss ---------------------------------------------------------------------


def losses(
    out: HeadOutput,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
    class_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    mask = batch["mask"]
    n = mask.sum().clamp(min=1)
    target = batch["mixture"]

    per_token = -(target * F.log_softmax(out.label_logits, -1)).sum(-1)
    if class_weight is not None:
        w = (target * class_weight).sum(-1)
        label = (per_token * w * mask).sum() / (w * mask).sum().clamp(min=1e-8)
    else:
        label = (per_token * mask).sum() / n

    felt = mask & (target[..., _NEUTRAL] < 1.0)
    intensity = ((out.intensity - batch["intensity"]) ** 2 * felt).sum() / felt.sum().clamp(min=1)

    cue = F.cross_entropy(out.cue_logits.transpose(1, 2), batch["cue"], reduction="none")
    cue = (cue * mask).sum() / n

    p = out.mixture
    step = (p[:, 1:] - p[:, :-1]).pow(2).sum(-1) + (
        out.intensity[:, 1:] - out.intensity[:, :-1]
    ) ** 2
    steady = batch["steady"][:, 1:] & mask[:, 1:]
    smooth = (step * steady).sum() / steady.sum().clamp(min=1)

    total = label + cfg.w_intensity * intensity + cfg.w_cue * cue + cfg.w_smooth * smooth
    return {"loss": total, "label": label, "intensity": intensity, "cue": cue, "smooth": smooth}


# -- training ---------------------------------------------------------------------


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return batch if device.type == "cpu" else {k: v.to(device) for k, v in batch.items()}


def _where(head: FaceHead) -> torch.device:
    return head.mix.device


def state_scale(
    d: TokenData, rows: np.ndarray, max_tokens: int = 100_000
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mean and standard deviation of every state dimension over the tokens of
    `rows`, each (layers, width). Stops after `max_tokens`: `rows` is already
    shuffled, and the caches can be larger than memory.
    """
    total = np.zeros(d.cache.states.shape[1:], dtype=np.float64)
    squares = np.zeros_like(total)
    n = 0
    for i in rows:
        x = d.cache.states_of(int(i)).astype(np.float64)
        total += x.sum(0)
        squares += (x**2).sum(0)
        n += len(x)
        if n >= max_tokens:
            break
    mean = total / max(n, 1)
    std = np.sqrt(np.maximum(squares / max(n, 1) - mean**2, 0.0))
    return torch.from_numpy(mean).float(), torch.from_numpy(std).float()


def _split(n: int, holdout: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    held = max(1, round(holdout * n)) if holdout > 0 else 0
    return order[held:], order[:held]


def _class_weight(d: TokenData, rows: np.ndarray, power: float) -> torch.Tensor | None:
    if power <= 0:
        return None
    index = d.cache.index
    mass = np.zeros(len(LABELS))
    for i in rows:
        mass += d.mixture[index[i] : index[i + 1]].sum(0)
    seen = mass > 0
    weight = np.ones(len(LABELS))
    weight[seen] = (mass[seen].sum() / (seen.sum() * mass[seen])) ** power
    return torch.from_numpy(weight.astype(np.float32))


@torch.no_grad()
def mean_loss(head: FaceHead, d: TokenData, rows: np.ndarray, cfg: TrainConfig) -> float:
    head.eval()
    total, count = 0.0, 0
    for start in range(0, len(rows), 256):
        batch = _to(batch_of(d, rows[start : start + 256].tolist()), _where(head))
        out, _ = head(batch["states"])
        n = int(batch["mask"].sum())
        total += float(losses(out, batch, cfg)["loss"]) * n
        count += n
    return total / max(count, 1)


def fit(
    d: TokenData,
    cfg: TrainConfig,
    *,
    say: Callable[[str], None] | None = None,
) -> tuple[FaceHead, dict]:
    """
    Train a head on `d`, holding `cfg.holdout` of it out.

    Returns the head (the weights from the epoch with the lowest held-out loss)
    and a log: seconds and losses per epoch, and which rows were held out.
    """
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rows, held = _split(len(d), cfg.holdout, cfg.seed)
    meta = d.cache.meta
    head = FaceHead(
        HeadConfig(
            hidden_size=meta["width"],
            n_layers_in=len(meta["layers"]),
            proj=cfg.proj,
            width=cfg.width,
            depth=cfg.depth,
            dropout=cfg.dropout,
        )
    )
    head.set_scale(*state_scale(d, rows))
    device = _device(cfg.device)
    head.to(device)
    class_weight = _class_weight(d, rows, cfg.class_balance)
    if class_weight is not None:
        class_weight = class_weight.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, cfg.epochs * -(-len(rows) // cfg.batch_size))
    warm = max(1, round(cfg.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    rng = np.random.default_rng(cfg.seed + 1)
    log: list[dict] = []
    best: tuple[float, dict] | None = None
    for epoch in range(cfg.epochs):
        started = time.time()
        head.train()
        order = rng.permutation(rows)
        running: dict[str, float] = {}
        n_batches = 0
        for start in range(0, len(order), cfg.batch_size):
            batch = _to(batch_of(d, order[start : start + cfg.batch_size].tolist()), device)
            out, _ = head(batch["states"])
            parts = losses(out, batch, cfg, class_weight)
            opt.zero_grad(set_to_none=True)
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + float(v.detach())
            n_batches += 1
        seconds = time.time() - started
        entry = {
            "epoch": epoch + 1,
            "seconds": round(seconds, 2),
            "texts_per_second": round(len(order) / seconds, 1),
            **{f"train_{k}": round(v / n_batches, 4) for k, v in running.items()},
        }
        if len(held):
            entry["holdout_loss"] = round(mean_loss(head, d, held, cfg), 4)
            if best is None or entry["holdout_loss"] < best[0]:
                best = (
                    entry["holdout_loss"],
                    {k: v.clone() for k, v in head.state_dict().items()},
                )
        log.append(entry)
        if say:
            say("  " + "  ".join(f"{k} {v}" for k, v in entry.items()))
    if best is not None:
        head.load_state_dict(best[1])
    head.cpu().eval()
    return head, {
        "epochs": log,
        "train_rows": rows,
        "holdout_rows": held,
        "kept_epoch": 1 + int(np.argmin([e["holdout_loss"] for e in log])) if len(held) else None,
    }


# -- evaluation -------------------------------------------------------------------


@torch.no_grad()
def predict(
    head: FaceHead, d: TokenData, rows: Sequence[int] | None = None
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per text: (mixture (T, n_labels), intensity (T,), cue probabilities (T, n_cues))."""
    head.eval()
    rows = list(range(len(d))) if rows is None else list(rows)
    index = d.cache.index
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for start in range(0, len(rows), 256):
        chunk = rows[start : start + 256]
        batch = _to(batch_of(d, chunk), _where(head))
        out, _ = head(batch["states"])
        mixture, intensity, cue = (x.cpu().numpy() for x in (out.mixture, out.intensity, out.cue))
        for r, i in enumerate(chunk):
            n = int(index[i + 1] - index[i])
            found.append((mixture[r, :n], intensity[r, :n], cue[r, :n]))
    return found


def token_metrics(
    head: FaceHead, d: TokenData, rows: Sequence[int] | None = None, *, knob_texts: int = 200
) -> dict:
    """
    How well the head follows the per-token targets.

    `label_accuracy` counts a token right when the likeliest label is one the
    target gives weight to (for one-hot targets: plain accuracy).
    `transition_accuracy` is the same over tokens where the target has just
    changed -- the tokens look-ahead is about. `knob_mae` compares the face the
    head would draw with `labels.track` on up to `knob_texts` span-labelled
    texts.
    """
    rows = list(range(len(d))) if rows is None else list(rows)
    index = d.cache.index
    right = total = edge_right = edge_total = 0
    cue_right = cue_on = cue_on_right = 0
    felt_err, felt_n, flicker, flicker_n = 0.0, 0, 0.0, 0
    knob_err: list[float] = []
    for i, (mixture, intensity, cue) in zip(rows, predict(head, d, rows)):
        a, b = int(index[i]), int(index[i + 1])
        target = d.mixture[a:b]
        hit = target[np.arange(b - a), mixture.argmax(-1)] > 0
        right += int(hit.sum())
        total += b - a
        edge = ~d.steady[a:b]
        edge[0] = False
        edge_right += int(hit[edge].sum())
        edge_total += int(edge.sum())
        guess = cue.argmax(-1)
        cue_right += int((guess == d.cue[a:b]).sum())
        on = d.cue[a:b] > 0
        cue_on += int(on.sum())
        cue_on_right += int((guess[on] == d.cue[a:b][on]).sum())
        felt = target[:, _NEUTRAL] < 1.0
        felt_err += float(np.abs(intensity[felt] - d.intensity[a:b][felt]).sum())
        felt_n += int(felt.sum())
        steady = d.steady[a:b]
        flicker += float(np.abs(np.diff(mixture, axis=0)).sum(-1)[steady[1:]].sum())
        flicker_n += int(steady[1:].sum())
        spans = d.cache.spans_of(i)
        if spans is not None and len(knob_err) < knob_texts:
            drawn = to_knobs(
                HeadOutput(
                    torch.from_numpy(np.log(mixture + 1e-9)),
                    torch.from_numpy(intensity),
                    torch.from_numpy(np.log(cue + 1e-9)),
                )
            )[3]
            knob_err.append(float(np.abs(drawn - track(spans, b - a, d.lookahead)).mean()))
    result = {
        "texts": len(rows),
        "tokens": total,
        "label_accuracy": round(right / max(total, 1), 4),
        "transition_tokens": edge_total,
        "transition_accuracy": round(edge_right / edge_total, 4) if edge_total else None,
        "intensity_mae": round(felt_err / felt_n, 4) if felt_n else None,
        "cue_accuracy": round(cue_right / max(total, 1), 4),
        "cue_tokens": cue_on,
        "cue_recall": round(cue_on_right / cue_on, 4) if cue_on else None,
        "flicker": round(flicker / flicker_n, 4) if flicker_n else None,
    }
    if knob_err:
        result["knob_mae_vs_track"] = round(float(np.mean(knob_err)), 4)
        result["knob_texts"] = len(knob_err)
    return result


POOLINGS = ("last", "mean")


def comment_probabilities(
    head: FaceHead, d: TokenData, rows: Sequence[int] | None, pooling: str
) -> np.ndarray:
    """
    One distribution per comment over the reachable labels.

    `last` is the head's output at the final token -- the only one that has
    read the whole comment. `mean` averages every token's output, which is
    closer to what a viewer sees over the comment's duration.
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}")
    found = predict(head, d, rows)
    pooled = [m[-1] if pooling == "last" else m.mean(0) for m, _, _ in found]
    return np.stack(pooled)[:, _REACHABLE]


def comment_truth(d: TokenData, rows: Sequence[int] | None = None) -> np.ndarray:
    """(n, 17) 0/1 over REACHABLE_LABELS, from each cached example's comment labels."""
    rows = list(range(len(d))) if rows is None else list(rows)
    column = {name: i for i, name in enumerate(REACHABLE_LABELS)}
    y = np.zeros((len(rows), len(REACHABLE_LABELS)), dtype=np.int8)
    for r, i in enumerate(rows):
        names = d.cache.examples[i].get("labels")
        if not names:
            raise ValueError(f"example {i} has no comment-level labels to score against")
        y[r, [column[n] for n in names]] = 1
    return y


#: The softmax spreads a multi-label comment's mass over its labels, so useful
#: thresholds sit lower than the baseline's independent sigmoids need.
THRESHOLDS: tuple[float, ...] = tuple(round(0.04 + 0.02 * i, 2) for i in range(24))


def comment_scores(
    head: FaceHead, train: TokenData, holdout_rows: Sequence[int], dev: TokenData
) -> dict:
    """
    Multi-label F1 on `dev`, by the baseline's convention.

    For each pooling the threshold is the one with the best macro-F1 on the
    held-out slice of train; the pooling reported as `primary` is chosen the
    same way. Dev decides nothing.
    """
    names = list(REACHABLE_LABELS)
    y_held, y_dev = comment_truth(train, holdout_rows), comment_truth(dev)
    result: dict = {"n_labels": len(names), "dev_comments": len(dev), "holdout": len(holdout_rows)}
    best: tuple[float, str] | None = None
    for pooling in POOLINGS:
        p_held = comment_probabilities(head, train, holdout_rows, pooling)
        curve = {
            t: baseline.score(y_held, baseline.decide(p_held, t), names)["macro_f1"]
            for t in THRESHOLDS
        }
        threshold = max(curve, key=lambda t: (curve[t], -t))
        scored = baseline.score(
            y_dev,
            baseline.decide(comment_probabilities(head, dev, None, pooling), threshold),
            names,
        )
        result[pooling] = {
            "macro_f1": scored["macro_f1"],
            "micro_f1": scored["micro_f1"],
            "threshold": threshold,
            "holdout_macro_f1": curve[threshold],
            "holdout_macro_f1_by_threshold": {str(t): v for t, v in curve.items()},
            "per_label": scored["per_label"],
        }
        if best is None or curve[threshold] > best[0]:
            best = (curve[threshold], pooling)
    assert best is not None
    result["primary"] = best[1]
    result["macro_f1"] = result[best[1]]["macro_f1"]
    result["micro_f1"] = result[best[1]]["micro_f1"]
    return result


# -- runs -------------------------------------------------------------------------


def _say(line: str) -> None:
    print(line, flush=True)


def _describe(head: FaceHead, source: StateCache, cfg: TrainConfig, log: dict) -> dict:
    epochs = log["epochs"]
    return {
        "host": source.meta["host"],
        "layers": source.meta["layers"],
        "reduce": source.meta["reduce"],
        "state_width": source.meta["width"],
        "head": {
            "config": asdict(head.cfg),
            "parameters": head.n_params,
            "layer_weights": [round(float(w), 4) for w in head.layer_weights],
        },
        "train_config": asdict(cfg),
        "training": {
            "texts": len(log["train_rows"]),
            "holdout_texts": len(log["holdout_rows"]),
            "epochs": epochs,
            "kept_epoch": log["kept_epoch"],
            "seconds_per_epoch": round(float(np.mean([e["seconds"] for e in epochs])), 2),
            "texts_per_second": round(float(np.mean([e["texts_per_second"] for e in epochs])), 1),
        },
    }


def run_cached(
    train_dir: Path,
    dev_dir: Path,
    cfg: TrainConfig,
    *,
    save: Path | None = None,
    in_memory: bool = True,
    say: Callable[[str], None] | None = _say,
) -> tuple[FaceHead, dict]:
    """
    Train on one cache, score on another. Works for span caches and comment caches.

    `in_memory=False` leaves the states memory-mapped, for a cache larger than RAM.
    """
    source = StateCache(train_dir, in_memory=in_memory)
    held_out = StateCache(dev_dir, in_memory=in_memory)
    for key in ("host", "layers", "width", "reduce"):
        if source.meta[key] != held_out.meta[key]:
            raise ValueError(f"the two caches differ in {key!r}; they are not the same features")
    train, dev = build_targets(source, cfg.lookahead), build_targets(held_out, cfg.lookahead)
    if say:
        say(
            f"training on {len(train)} texts ({source.n_tokens} tokens) from {source.meta['host']}, "
            f"layers {source.meta['layers']}"
        )
    head, log = fit(train, cfg, say=say)
    result = _describe(head, source, cfg, log)
    result["dev_tokens"] = token_metrics(head, dev)
    if all(e.get("labels") for e in held_out.examples[:50]) and source.examples[0].get("labels"):
        result["dev_comments"] = comment_scores(head, train, log["holdout_rows"].tolist(), dev)
    if save is not None:
        save_head(
            head,
            save,
            {
                "host": source.meta["host"],
                "layers": source.meta["layers"],
                "reduce": source.meta["reduce"],
                "lookahead": cfg.lookahead,
            },
        )
        result["checkpoint"] = str(save)
    return head, result


def run_planted(
    cfg: TrainConfig,
    *,
    host: str = "tiny:64x2",
    n_train: int = 800,
    n_dev: int = 200,
    layers: Sequence[int] | None = None,
    directory: Path | None = None,
    say: Callable[[str], None] | None = _say,
) -> tuple[FaceHead, dict]:
    """
    The self-check: planted texts through tokenizer, host, cache, targets and head.

    Held-out texts come from a different seed. Nothing is reused from disk
    unless `directory` is given and already holds the caches.
    """
    import tempfile

    cfg = replace(cfg, holdout=0.1)
    with tempfile.TemporaryDirectory() as scratch:
        root = directory or Path(scratch)
        dirs = {}
        for name, n, seed in (("train", n_train, cfg.seed), ("dev", n_dev, cfg.seed + 10_000)):
            dirs[name] = root / f"planted-la{cfg.lookahead}-{name}-{n}"
            cache.ensure(
                lambda: make_host(host),
                lambda n=n, seed=seed: planted.items(n, lookahead=cfg.lookahead, seed=seed),
                dirs[name],
                layers=layers,
                source=f"planted-{name}",
            )
        head, result = run_cached(dirs["train"], dirs["dev"], cfg, say=say)
    result["task"] = "planted markers; see planted.py"
    return head, result


def _baseline_numbers() -> dict | None:
    path = baseline.OUT_PATH
    if not path.exists():
        return None
    mapped = json.loads(path.read_text())["mapped"]
    return {
        "model": "hashed word + char n-grams, tf-idf, logistic regression (baseline.py)",
        "macro_f1": mapped["macro_f1"],
        "micro_f1": mapped["micro_f1"],
        "always_neutral": {
            "macro_f1": mapped["majority_baseline"]["macro_f1"],
            "micro_f1": mapped["majority_baseline"]["micro_f1"],
        },
    }


def run_goemotions(
    cfg: TrainConfig,
    *,
    host: str = "tiny:256x4",
    layers: Sequence[int] | None = None,
    reduce: int | None = None,
    limit: int | None = None,
    dev_limit: int | None = None,
    save: Path | None = None,
    say: Callable[[str], None] | None = _say,
) -> tuple[FaceHead, dict]:
    """Cache a host over GoEmotions train and dev (if not cached already), train, score."""
    started = time.time()
    dirs: dict[str, Path] = {}
    cache_seconds: dict[str, float] = {}
    built = None
    for split, n in (("train", limit), ("dev", dev_limit)):
        source = f"goemotions-{split}" + (f"-{n}" if n else "")
        suffix = "" if layers is None else "-L" + "_".join(str(i) for i in layers)
        suffix += f"-r{reduce}" if reduce else ""

        def factory():
            nonlocal built
            built = built or make_host(host)
            return built

        # The directory is named after the host, which needs the host built; a
        # TinyHost is cheap, and an HF host has to be loaded to cache anyway.
        directory = cache.default_dir(factory(), source + suffix)
        _, seconds = cache.ensure(
            factory,
            lambda split=split, n=n: cache.goemotions_items(split, n),
            directory,
            layers=layers,
            reduce=(reduce, 0) if reduce else None,
            source=source,
            progress=say,
        )
        dirs[split], cache_seconds[split] = directory, round(seconds, 1)
        if say:
            say(
                f"{split}: {directory} ({'built in ' + str(round(seconds, 1)) + 's' if seconds else 'cached'})"
            )
    head, result = run_cached(dirs["train"], dirs["dev"], cfg, save=save, say=say)
    train_meta = StateCache(dirs["train"]).meta
    # Build times come from the caches' own records, so a run that found them
    # already built still reports what they cost.
    cache_seconds = {split: StateCache(dirs[split]).meta["seconds"] for split in dirs}
    result = {
        "task": "GoEmotions, comment-level labels broadcast to every token; "
        "head trained on 90% of official train, scored on official dev",
        "cache": {
            "train_tokens": train_meta["n_tokens"],
            "train_bytes": train_meta["bytes"],
            "seconds_to_build": cache_seconds,
        },
        **result,
        "baseline": _baseline_numbers(),
        "reading": READING_RANDOM_HOST if host.startswith("tiny") else READING_PROTOCOL,
        "seconds": round(time.time() - started, 1),
    }
    return head, result


READING_PROTOCOL = (
    "Scored like baseline.py (multi-label macro/micro-F1 over the 17 reachable teaching "
    "labels, one shared threshold chosen on a slice held out of train, official dev used "
    "only for the final score), with three differences: the head trains on 90% of train "
    "and is not refitted on all of it; its output is one softmax mixture rather than an "
    "independent probability per label; and it is trained per token on the comment's "
    "labels, so early tokens are asked for labels they cannot know yet."
)
READING_RANDOM_HOST = (
    "The host here has random weights. Its hidden states record which tokens went by, "
    "not what they mean, so the head is a recurrent classifier over hashed word "
    "identities seen through a random network. Beating always-neutral by a wide margin "
    "shows the pipeline works end to end: tokenizer offsets, float16 cache, targets, "
    "training, and scoring by the baseline's convention. Falling short of the n-gram "
    "baseline is expected and says nothing about the idea being tested, which is that a "
    "trained language model's hidden states carry more than the surface of the text. "
    "That needs a real host. " + READING_PROTOCOL
)


def summary(result: dict) -> str:
    t = result["training"]
    lines = [
        (
            f"head: {result['head']['parameters']:,} parameters on {result['host']} "
            f"layers {result['layers']} (mix {result['head']['layer_weights']})"
        ),
        (
            f"training: {t['texts']} texts, {t['seconds_per_epoch']}s an epoch "
            f"({t['texts_per_second']} texts/s), kept epoch {t['kept_epoch']}"
        ),
    ]
    tok = result["dev_tokens"]
    lines.append(
        f"dev tokens: label accuracy {tok['label_accuracy']}  at transitions "
        f"{tok['transition_accuracy']}  intensity MAE {tok['intensity_mae']}  "
        f"cue recall {tok['cue_recall']}  flicker {tok['flicker']}"
        + (f"  knob MAE vs track {tok['knob_mae_vs_track']}" if "knob_mae_vs_track" in tok else "")
    )
    if "dev_comments" in result:
        c = result["dev_comments"]
        for pooling in POOLINGS:
            p = c[pooling]
            mark = " (primary)" if c["primary"] == pooling else ""
            lines.append(
                f"dev comments, {pooling:<4} pooling: macro-F1 {p['macro_f1']:.4f}  "
                f"micro-F1 {p['micro_f1']:.4f}  threshold {p['threshold']}{mark}"
            )
        b = result.get("baseline")
        if b:
            lines.append(
                f"n-gram baseline:             macro-F1 {b['macro_f1']:.4f}  "
                f"micro-F1 {b['micro_f1']:.4f}   always neutral: "
                f"{b['always_neutral']['macro_f1']:.4f} / {b['always_neutral']['micro_f1']:.4f}"
            )
    return "\n".join(lines)


def _config(args: argparse.Namespace) -> TrainConfig:
    fields = TrainConfig.__dataclass_fields__
    given = {k: v for k, v in vars(args).items() if k in fields and v is not None}
    return TrainConfig(**given)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the face head on cached hidden states.")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lookahead", type=int)
        p.add_argument("--epochs", type=int)
        p.add_argument("--batch-size", type=int, dest="batch_size")
        p.add_argument("--lr", type=float)
        p.add_argument("--width", type=int)
        p.add_argument("--depth", type=int)
        p.add_argument("--proj", type=int)
        p.add_argument("--dropout", type=float)
        p.add_argument("--w-smooth", type=float, dest="w_smooth")
        p.add_argument("--class-balance", type=float, dest="class_balance")
        p.add_argument("--seed", type=int)
        p.add_argument("--threads", type=int)
        p.add_argument("--save", type=Path, help="write the head's checkpoint here")
        p.add_argument("--out", type=Path, help="write the result JSON here")

    g = sub.add_parser("goemotions", help="cache a host over GoEmotions, train, score on dev")
    common(g)
    g.add_argument("--host", default="tiny:256x4")
    g.add_argument("--layers", type=int, nargs="+")
    g.add_argument("--reduce", type=int)
    g.add_argument("--limit", type=int, help="use only the first N training comments")
    g.add_argument("--dev-limit", type=int, help="score on only the first N dev comments")

    p = sub.add_parser("planted", help="the planted-signal self-check")
    common(p)
    p.add_argument("--host", default="tiny:64x2")
    p.add_argument("--n-train", type=int, default=800)

    f = sub.add_parser("fit", help="train on one cache directory and score on another")
    common(f)
    f.add_argument("--train", type=Path, required=True)
    f.add_argument("--dev", type=Path, required=True)

    args = ap.parse_args(argv)
    cfg = _config(args)
    if args.command == "goemotions":
        _, result = run_goemotions(
            cfg,
            host=args.host,
            layers=args.layers,
            reduce=args.reduce,
            limit=args.limit,
            dev_limit=args.dev_limit,
            save=args.save,
        )
        out = args.out or (
            OUT_PATH
            if args.host.startswith("tiny") and not (args.limit or args.dev_limit)
            else None
        )
    elif args.command == "planted":
        _, result = run_planted(cfg, host=args.host, n_train=args.n_train)
        out = args.out
    else:
        _, result = run_cached(args.train, args.dev, cfg, save=args.save)
        out = args.out
    print(summary(result))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
