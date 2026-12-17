"""
Train the face autoencoder on CPU.

    python -m bitmap_face.face32.train                 # defaults: ~5 min on 4 cores
    python -m bitmap_face.face32.train --epochs 5      # a smoke test

Writes `data/face32/autoencoder.pt` (weights, config, metrics) and
`data/face32/metrics.json`. The training set is regenerated from a seed each
run; nothing is downloaded.

The numbers that matter, all measured on the vocabulary keyframes (which the
sampler can produce but never exactly repeats):

    pixel_errors   mean wrong pixels per 32 x 32 face; under 1 is "looks identical"
    exact          share of keyframes reconstructed pixel-perfect
    smoothness     mean pixels changed per step along latent interpolations between
                   keyframes, against the same for a pixel crossfade; lower than the
                   crossfade means motion through the latent is gradual
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from bitmap_face.face32.autoencoder import Config, FaceVAE, losses, save
from bitmap_face.face32.parts import NAMES as PARAM_NAMES
from bitmap_face.face32.vocab import ROOT, keyframes, stack, training_set

OUT = ROOT / "data" / "face32"


def _rel(p: Path) -> str:
    """Paths in the record are repo-relative, so it doesn't carry anyone's home directory."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return p.name


@torch.no_grad()
def evaluate(model: FaceVAE, data: dict[str, np.ndarray]) -> dict[str, float]:
    model.eval()
    x = torch.from_numpy(data["bits"])
    mu, _ = model.encode(x)
    rec = model.decode(mu)
    errs = (rec != x).sum((1, 2)).float()
    return {"pixel_errors": errs.mean().item(), "exact": (errs == 0).float().mean().item()}


@torch.no_grad()
def smoothness(model: FaceVAE, data: dict[str, np.ndarray], pairs: int = 64, steps: int = 8):
    """Pixels flipped per interpolation step, latent path vs a hard crossfade."""
    model.eval()
    rng = np.random.default_rng(1)
    x = torch.from_numpy(data["bits"])
    mu, _ = model.encode(x)
    lat, fade = [], []
    for _ in range(pairs):
        i, j = rng.choice(len(x), 2, replace=False)
        ts = torch.linspace(0, 1, steps + 1).unsqueeze(1)
        frames = model.decode(mu[i] + (mu[j] - mu[i]) * ts)
        lat.append((frames[1:] != frames[:-1]).sum((1, 2)).float().max().item())
        # A crossfade in 1-bit space is a hard cut: every differing pixel flips at once.
        fade.append((x[i] != x[j]).sum().item())
    return {"latent_max_step": float(np.mean(lat)), "crossfade_step": float(np.mean(fade))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=40_000, help="training faces")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--beta", type=float, default=0.5, help="KL weight, reached after warmup")
    ap.add_argument("--gamma", type=float, default=20.0, help="param-readout weight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    train = training_set(args.n, seed=args.seed)
    held = training_set(2_000, seed=args.seed + 1000)
    keys = stack(keyframes())
    print(f"rendered {args.n:,} training faces in {time.time() - t0:.1f}s")

    model = FaceVAE(Config(n_params=len(PARAM_NAMES)))
    n_weights = sum(p.numel() for p in model.parameters())
    n_decoder = sum(p.numel() for m in (model.dec_fc, model.dec) for p in m.parameters())
    print(f"model: {n_weights:,} parameters ({n_decoder:,} in the decoder)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(args.n / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total)

    bits = torch.from_numpy(train["bits"])
    params = torch.from_numpy(train["params"])
    step = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(args.n)
        agg = {"recon": 0.0, "kl": 0.0, "aux": 0.0}
        for k in range(steps_per_epoch):
            idx = perm[k * args.batch : (k + 1) * args.batch]
            beta = args.beta * min(1.0, step / (0.3 * total))  # warm up so it learns to draw first
            out = model(bits[idx])
            ls = losses(out, bits[idx], params[idx], beta=beta, gamma=args.gamma)
            opt.zero_grad()
            ls["loss"].backward()
            opt.step()
            sched.step()
            step += 1
            for key in agg:
                agg[key] += ls[key].item() / steps_per_epoch
        ev_held = evaluate(model, held)
        ev_keys = evaluate(model, keys)
        row = {
            "epoch": epoch + 1,
            **{k: round(v, 3) for k, v in agg.items()},
            "held_pixel_errors": round(ev_held["pixel_errors"], 3),
            "key_pixel_errors": round(ev_keys["pixel_errors"], 3),
            "key_exact": round(ev_keys["exact"], 3),
        }
        history.append(row)
        print(
            f"epoch {epoch + 1:3d}  recon {agg['recon']:7.2f}  kl {agg['kl']:6.2f}  "
            f"aux {agg['aux']:.4f}  held err {ev_held['pixel_errors']:.2f}px  "
            f"keyframes err {ev_keys['pixel_errors']:.2f}px exact {ev_keys['exact']:.0%}  "
            f"[{time.time() - t0:.0f}s]"
        )

    metrics = {
        "train_faces": args.n,
        "epochs": args.epochs,
        "parameters": n_weights,
        "decoder_parameters": n_decoder,
        "seconds": round(time.time() - t0, 1),
        "held_out": evaluate(model, held),
        "keyframes": evaluate(model, keys),
        "interpolation": smoothness(model, keys),
        "args": {k: (_rel(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "history": history,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        model,
        args.out / "autoencoder.pt",
        metrics={k: v for k, v in metrics.items() if k != "history"},
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("history", "args")}, indent=2))


if __name__ == "__main__":
    main()
