"""
Train the face tokenizer on CPU.

    python -m bitmap_face.wide.train                     # about 75 minutes on 4 cores
    python -m bitmap_face.wide.train --lessons 20000 --epochs 1 --out /tmp/t.pt

Four phases, for the reason given in model.py:

    name   reader and unpacker: codes that keep a face's knobs, no pictures involved
    draw   decoder: from a face's knobs to codes to its picture
    look   encoder: from the picture to a description, with nothing drawn, so it is quick
    fit    decoder: from picture to picture, so it learns to live with the encoder's slips

Writes `data/wide/tokenizer.pt`. The lessons are drawn from a seed by a pool of
processes, kept packed in memory, and never written down.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from bitmap_face.face32 import SIZE
from bitmap_face.face32.vocab import ROOT
from bitmap_face.wide.model import (
    Config,
    FaceTokenizer,
    both_described,
    describe,
    lesson_loss,
    load,
    looking_loss,
    naming_loss,
    quantize,
    save,
)
from bitmap_face.wide.sample import lessons

OUT = ROOT / "data" / "wide" / "tokenizer.pt"
PICTURES = ("a", "b", "mixed", "between")
WORDS = ("knobs_a", "knobs_b", "choices_a", "choices_b", "t")
CHUNK = 1000


def _packed(n: int, seed: int) -> dict[str, np.ndarray]:
    d = lessons(n, seed)
    return {k: np.packbits(v.reshape(n, -1), 1) if k in PICTURES else v for k, v in d.items()}


def packed_lessons(n: int, seed: int) -> dict[str, np.ndarray]:
    """n lessons (rounded up to a whole chunk), each chunk from its own seed."""
    seeds = [seed * 1_000_000 + i for i in range(math.ceil(n / CHUNK))]
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(partial(_packed, CHUNK), seeds))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def unpack(data: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(
            np.unpackbits(v[idx], 1).reshape(-1, SIZE, SIZE) if k in PICTURES else v[idx]
        )
        for k, v in data.items()
    }


@torch.no_grad()
def errors(
    model: FaceTokenizer, d: dict[str, torch.Tensor], told: bool = False
) -> dict[str, float]:
    """Wrong pixels per picture on lessons, for each thing a lesson teaches."""
    model.eval()
    if told:
        za, zb = (model.reader(describe(d[f"knobs_{x}"], d[f"choices_{x}"])) for x in "ab")
    else:
        za, zb = model.encode(d["a"]), model.encode(d["b"])
    qa, qb = quantize(za), quantize(zb)

    def wrong(z, truth):
        return round((model.decode(z) != truth).sum((1, 2)).float().mean().item(), 2)

    out = {
        "same": wrong(qa, d["a"]),
        "unrounded": wrong(za, d["a"]),
        "between": wrong(qa + (qb - qa) * d["t"][:, None], d["between"]),
    }
    out["mixed"] = wrong(model.take(qa, qb, d["groups"]), d["mixed"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--lessons", type=int, default=400_000)
    ap.add_argument("--name", type=float, default=5, help="epochs of the first phase")
    ap.add_argument("--draw", type=float, default=4)
    ap.add_argument("--look", type=float, default=5)
    ap.add_argument("--fit", type=float, default=0.4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--unrounded", type=float, default=0.1, help="share of steps without rounding")
    ap.add_argument("--cache", type=Path, help="keep the drawn lessons here between runs (.npz)")
    ap.add_argument("--resume", type=Path, help="start from this checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    if args.cache and args.cache.exists():
        data = dict(np.load(args.cache))
    else:
        data = packed_lessons(args.lessons, seed=args.seed + 1)
        if args.cache:
            np.savez(args.cache, **data)
    n = len(data["t"])
    held = unpack(packed_lessons(2000, seed=args.seed + 900), np.arange(2000))
    print(f"drew {n:,} lessons, {4 * n:,} faces, in {time.time() - t0:.0f}s", flush=True)

    model = FaceTokenizer(Config())
    if args.resume:
        model = load(args.resume)
    history = []

    def phase(name: str, epochs: float, parts, lr: float, size: int = args.batch) -> None:
        per_epoch = n // size
        total = int(per_epoch * epochs)
        if total < 1:
            return
        weights = [p for part in parts for p in part.parameters()]
        opt = torch.optim.AdamW(weights, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=total, pct_start=0.05
        )
        report = max(total // 16, 1)
        order = None
        words = name == "name"
        for step in range(total):
            k = step % per_epoch
            if k == 0:
                order = rng.permutation(n)
            model.train()
            model.reader.train(words)
            idx = order[k * size : (k + 1) * size]
            batch = unpack({k: v for k, v in data.items() if k in WORDS} if words else data, idx)
            with torch.autocast("cpu", torch.bfloat16):
                if words:
                    loss = naming_loss(model, both_described(batch), batch["t"])
                elif name == "look":
                    loss = looking_loss(model, batch)
                else:
                    rounded = rng.random() >= args.unrounded
                    loss = lesson_loss(model, batch, rounded, told=name == "draw")["loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 500.0)
            opt.step()
            sched.step()
            if (step + 1) % report == 0:
                row = {"phase": name, "step": step + 1, "loss": round(loss.item(), 2)}
                if not words:
                    row |= errors(model, held, told=name == "draw")
                history.append(row)
                print(row, f"[{time.time() - t0:.0f}s]", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(model, args.out)

    phase("name", args.name, [model.reader, model.dec.unpack], args.lr, size=512)
    model.reader.requires_grad_(False)
    phase("draw", args.draw, [model.dec], args.lr)
    phase("look", args.look, [model.enc], args.lr / 3)
    model.enc.requires_grad_(False)
    phase("fit", args.fit, [model.dec], args.lr / 5)
    save(
        model,
        args.out,
        {
            "lessons": n,
            "epochs": {"name": args.name, "draw": args.draw, "look": args.look, "fit": args.fit},
            "seconds": round(time.time() - t0),
            "decoder_parameters": sum(p.numel() for p in model.dec.parameters()),
            "held_out": errors(model, held),
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
