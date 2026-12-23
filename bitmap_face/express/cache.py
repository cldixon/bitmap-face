"""
Run a host over texts once and keep what the head needs: hidden states and labels.

The host is frozen, so its hidden states for a training set never change, and
running a 2B model every epoch to train a 1M head would be nearly all waste.
The states are computed once and written to disk in float16.

**Size.** One token of one layer of a 2,048-wide host is 4 KB in float16, so a
million tokens cost about 4 GB *per layer cached*. GoEmotions is roughly a
million tokens. That is why only a few layers are cached (`host.default_layers`
picks three), and why `reduce` exists: a fixed random projection applied to
each layer before it is stored (2,048 -> 256 makes the same million tokens
0.5 GB a layer). A random projection keeps distances, not axes, so a head
trained behind one must be run behind the same one -- `host_states` is the one
function both the cache and inference go through, and the projection's size and
seed are in the cache's `meta.json`.

A cache is a directory:

    meta.json       host name, layers, width, counts, the reduction if any
    states.npy      float16, (total tokens, layers, width), texts end to end
    index.npy       int64, (texts + 1,): text i is rows index[i]:index[i+1]
    examples.jsonl  one line per text: id, token count, and its labels --
                    either `spans` over tokens, or a comment-level `mixture`

Labels are stored as given, *before* any look-ahead: `train.py` applies
`labels.token_targets` when it loads, so one cache serves any look-ahead.

    python -m bitmap_face.express.cache --host tiny --split train --out DIR
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from bitmap_face.express import data
from bitmap_face.express.host import Host, default_layers, make_host, resolve_layers
from bitmap_face.express.labels import (
    GOEMOTIONS,
    GOEMOTIONS_TO_FACE,
    LABELS,
    Span,
    comment_target,
    span_problems,
)
from bitmap_face.express.teacher import spans_to_tokens

VERSION = 1
STATES_ROOT = data.ROOT / "data" / "express" / "cache" / "states"  # gitignored
#: Texts longer than this are cut. GoEmotions comments are all far shorter.
DEFAULT_MAX_TOKENS = 128
_F16_MAX = float(np.finfo(np.float16).max)


@dataclass(frozen=True)
class Item:
    """
    One text and what the face should do over it.

    Give `spans` (over whitespace-delimited *words*, as a teacher labels them;
    they are moved onto the host's tokens here) or a comment-level `mixture`
    over LABELS with one `intensity`, which every token inherits.
    """

    text: str
    id: str = ""
    spans: tuple[Span, ...] | None = None
    mixture: tuple[float, ...] | None = None
    intensity: float = 0.0
    #: Comment-level teaching labels, for multi-label scoring.
    labels: tuple[str, ...] = field(default=())


def goemotions_items(split: str, limit: int | None = None, *, download: bool = True) -> list[Item]:
    """GoEmotions comments as Items: `labels.comment_target` broadcast to every token."""
    out = []
    for e in data.load(split, download=download)[:limit]:
        mixture, intensity = comment_target(e.labels)
        names = {GOEMOTIONS_TO_FACE[GOEMOTIONS[g]].label for g in e.labels}
        out.append(
            Item(
                e.text,
                e.id,
                mixture=tuple(float(w) for w in mixture),
                intensity=intensity,
                labels=tuple(n for n in LABELS if n in names),
            )
        )
    return out


# -- reading a host ---------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def projection(hidden: int, dim: int, seed: int = 0) -> torch.Tensor:
    """A fixed (hidden, dim) Gaussian projection, scaled to keep vector norms on average."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(hidden, dim, generator=g) / dim**0.5


def reduced(states: torch.Tensor, reduce: tuple[int, int] | None) -> torch.Tensor:
    """(..., hidden) states as float32, through the `(dim, seed)` projection if there is one."""
    states = states.float()
    if reduce is None:
        return states
    return states @ projection(states.shape[-1], reduce[0], reduce[1])


def host_states(
    host: Host,
    ids: Sequence[Sequence[int]],
    layers: Sequence[int],
    reduce: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    What a head is fed: float32 (B, T, layers, width) and the (B, T) mask.

    `reduce` is `(dim, seed)` for the random projection, or None. Caching and
    inference both come through here (or, a token at a time, through `reduced`)
    so they cannot disagree.
    """
    states, mask = host.forward(ids, layers)
    return reduced(states, reduce), mask


# -- writing ----------------------------------------------------------------------


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def default_dir(host: Host, source: str) -> Path:
    return STATES_ROOT / _slug(host.name) / _slug(source)


def build(
    host: Host,
    items: Sequence[Item],
    out: Path,
    *,
    layers: Sequence[int] | None = None,
    reduce: tuple[int, int] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_size: int = 64,
    source: str = "",
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Tokenize, run the host, and write a cache directory. Returns its meta."""
    started = time.time()
    chosen = resolve_layers(layers or default_layers(host.n_layers), host.n_layers)
    width = reduce[0] if reduce is not None else host.hidden_size
    out.mkdir(parents=True, exist_ok=True)

    all_ids: list[tuple[int, ...]] = []
    records: list[dict] = []
    for n, item in enumerate(items):
        tokens = host.tokenize(item.text)
        if len(tokens) == 0:
            raise ValueError(f"item {n} ({item.id!r}) has no tokens: {item.text!r}")
        kept = min(len(tokens), max_tokens)
        record: dict = {"id": item.id, "n_tokens": kept}
        if (item.spans is None) == (item.mixture is None):
            raise ValueError(f"item {n} ({item.id!r}) needs exactly one of spans or mixture")
        if item.spans is not None:
            spans = spans_to_tokens(item.spans, item.text, tokens.offsets)
            spans = [
                Span(s.start, min(s.end, kept), s.emotion, s.intensity, s.cue)
                for s in spans
                if s.start < kept
            ]
            problems = span_problems(spans, kept)
            if problems:
                raise ValueError(f"item {n} ({item.id!r}): " + "; ".join(problems))
            record["spans"] = [s.as_dict() for s in spans]
        else:
            if len(item.mixture or ()) != len(LABELS):
                raise ValueError(f"item {n} ({item.id!r}): mixture must have {len(LABELS)} weights")
            record["mixture"] = {
                LABELS[i]: round(float(w), 6) for i, w in enumerate(item.mixture or ()) if w > 0
            }
            record["intensity"] = round(float(item.intensity), 6)
        if item.labels:
            record["labels"] = list(item.labels)
        all_ids.append(tokens.ids[:kept])
        records.append(record)

    index = np.zeros(len(all_ids) + 1, dtype=np.int64)
    np.cumsum([len(i) for i in all_ids], out=index[1:])
    total = int(index[-1])
    states = np.lib.format.open_memmap(
        out / "states.npy", mode="w+", dtype=np.float16, shape=(total, len(chosen), width)
    )
    # Longest first: batches pad little, and the first batch is the memory high-water mark.
    order = sorted(range(len(all_ids)), key=lambda i: -len(all_ids[i]))
    clipped = 0
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        got, _ = host_states(host, [all_ids[i] for i in batch], chosen, reduce)
        got = got.numpy()
        for row, i in enumerate(batch):
            x = got[row, : len(all_ids[i])]
            clipped += int((np.abs(x) > _F16_MAX).sum())
            states[index[i] : index[i + 1]] = np.clip(x, -_F16_MAX, _F16_MAX)
        if progress and (start // batch_size) % 50 == 0:
            progress(f"  cached {min(start + batch_size, len(order)):>6} / {len(order)} texts")
    states.flush()
    del states

    np.save(out / "index.npy", index)
    with (out / "examples.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    meta = {
        "version": VERSION,
        "host": host.name,
        "host_hidden_size": host.hidden_size,
        "host_n_layers": host.n_layers,
        "layers": list(chosen),
        "width": width,
        "reduce": list(reduce) if reduce is not None else None,
        "dtype": "float16",
        "n_examples": len(records),
        "n_tokens": total,
        "max_tokens": max_tokens,
        "bytes": total * len(chosen) * width * 2,
        "values_clipped_to_float16": clipped,
        "labels": list(LABELS),
        "source": source,
        "seconds": round(time.time() - started, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# -- reading ----------------------------------------------------------------------


class StateCache:
    """A cache directory, opened. States stay on disk (memory-mapped) unless `load`ed."""

    def __init__(self, directory: Path, *, in_memory: bool = False) -> None:
        self.directory = directory
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{directory} is not a state cache (no meta.json)")
        self.meta: dict = json.loads(meta_path.read_text())
        if self.meta.get("version") != VERSION:
            raise ValueError(f"{directory}: cache version {self.meta.get('version')} != {VERSION}")
        if self.meta["labels"] != list(LABELS):
            raise ValueError(f"{directory}: cached under a different label set")
        self.index: np.ndarray = np.load(directory / "index.npy")
        self.states: np.ndarray = np.load(
            directory / "states.npy", mmap_mode=None if in_memory else "r"
        )
        with (directory / "examples.jsonl").open(encoding="utf-8") as f:
            self.examples: list[dict] = [json.loads(line) for line in f if line.strip()]
        expected = (int(self.index[-1]), len(self.meta["layers"]), self.meta["width"])
        if self.states.shape != expected or len(self.examples) != len(self.index) - 1:
            raise ValueError(f"{directory}: files disagree with each other; rebuild the cache")

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def n_tokens(self) -> int:
        return int(self.index[-1])

    def lengths(self) -> np.ndarray:
        return np.diff(self.index)

    def states_of(self, i: int) -> np.ndarray:
        """(tokens, layers, width) float16 for text i."""
        return self.states[self.index[i] : self.index[i + 1]]

    def spans_of(self, i: int) -> list[Span] | None:
        spans = self.examples[i].get("spans")
        if spans is None:
            return None
        return [Span(s["start"], s["end"], s["emotion"], s["intensity"], s["cue"]) for s in spans]


def ensure(
    host_factory: Callable[[], Host],
    items_factory: Callable[[], Sequence[Item]],
    out: Path,
    **kwargs,
) -> tuple[StateCache, float]:
    """Open the cache at `out`, building it first if it is not there. Returns (cache, seconds)."""
    if (out / "meta.json").exists():
        return StateCache(out), 0.0
    started = time.time()
    build(host_factory(), items_factory(), out, **kwargs)
    return StateCache(out), time.time() - started


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Cache a host's hidden states over GoEmotions.")
    ap.add_argument("--host", default="tiny", help="tiny, tiny:HIDDENxLAYERS, or hf:REPO_OR_PATH")
    ap.add_argument("--split", default="train", choices=data.SPLITS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: three, spread")
    ap.add_argument("--reduce", type=int, default=None, help="random-project each layer to N")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = ap.parse_args(argv)

    host = make_host(args.host)
    source = f"goemotions-{args.split}" + (f"-{args.limit}" if args.limit else "")
    out = args.out or default_dir(host, source)
    meta = build(
        host,
        goemotions_items(args.split, args.limit),
        out,
        layers=args.layers,
        reduce=(args.reduce, 0) if args.reduce else None,
        max_tokens=args.max_tokens,
        batch_size=args.batch,
        source=source,
        progress=lambda line: print(line, flush=True),
    )
    print(
        f"{meta['n_examples']} texts, {meta['n_tokens']} tokens, layers {meta['layers']} "
        f"x {meta['width']}: {meta['bytes'] / 1e6:.1f} MB in {meta['seconds']}s -> {out}"
    )


if __name__ == "__main__":
    main()
