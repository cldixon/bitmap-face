"""
Train the motion model on coded recordings.

The data is one `.npz`: `codes` (n, slots) uint8, `talk` (n,) bool, and segment
tables `start`, `length`, `held` (True for people kept out of training). Windows
never cross a segment. Runs stop at a step count or a wall-clock limit, whichever
comes first, because the GPU is billed by the second.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bitmap_face.motion.model import UNTOLD, MotionConfig, MotionModel


@dataclass
class TrainConfig:
    steps: int = 20000
    minutes: float = 60.0
    batch: int = 64
    lr: float = 6e-4
    warmup: int = 500
    decay: float = 0.05
    untold: float = 0.2  # share of windows not told who is talking
    corrupt: float = 0.05  # share of past codes replaced, so its own mistakes do not derail it
    val_every: int = 1000
    val_batches: int = 20
    seed: int = 0


class Windows:
    """Random windows of `context + 1` frames, all segments weighted by length."""

    def __init__(self, data, held: bool, context: int, device):
        keep = (data["held"] == held) & (data["length"] > context + 1)
        self.start, self.length = data["start"][keep], data["length"][keep]
        room = self.length - context
        self.edge = np.cumsum(room)
        self.context = context
        # Kept on the device whole: 6 M frames of 15 bytes is under 100 MB.
        self.codes = torch.as_tensor(data["codes"], device=device)
        self.talk = torch.as_tensor(data["talk"], device=device)
        self.span = torch.arange(context + 1, device=device)

    def draw(self, n: int, rng: np.random.Generator):
        u = rng.integers(0, self.edge[-1], n)
        i = np.searchsorted(self.edge, u, side="right")
        at = self.start[i] + u - (self.edge[i] - (self.length[i] - self.context))
        idx = torch.as_tensor(at, device=self.codes.device)[:, None] + self.span
        return self.codes[idx].long(), self.talk[idx].long()


def corrupted(past: torch.Tensor, share: float, codes: int, slots: list[int]) -> torch.Tensor:
    if share <= 0:
        return past
    # The share varies by window, so clean pasts stay common.
    rate = torch.rand(past.shape[0], 1, 1, device=past.device) * 2 * share
    hit = torch.rand(past.shape, device=past.device) < rate
    may = torch.zeros(past.shape[-1], dtype=torch.bool, device=past.device)
    may[slots] = True
    hit &= may
    return torch.where(hit, torch.randint_like(past, codes), past)


@torch.no_grad()
def validate(model, windows, n: int, batch: int) -> dict[str, float]:
    """Bits per face on held-out people, beside the share of codes that simply repeat."""
    model.eval()
    rng = np.random.default_rng(1)
    total, moved, moved_n, right, same, count = 0.0, 0.0, 0, 0, 0, 0
    for _ in range(n):
        seq, talk = windows.draw(batch, rng)
        past, target = seq[:, :-1], seq[:, 1:]
        logits = model(past, talk[:, 1:], target).float()[:, model.moving]
        past, target = past[..., model.moving], target[..., model.moving]
        flat = target.flatten(0, 1)
        loss = F.cross_entropy(logits.flatten(0, 1), flat.flatten(), reduction="none").view_as(flat)
        change = (past != target).flatten(0, 1).any(1)
        total += loss.sum().item()
        moved += loss[change].sum().item()
        moved_n += int(change.sum())
        right += (logits.argmax(-1) == flat).sum().item()
        same += (past == target).sum().item()
        count += len(flat)
    model.train()
    slots = flat.shape[1]
    return {
        "bits_per_face": total / count / math.log(2),
        "bits_per_changed_face": moved / max(moved_n, 1) / math.log(2),
        "code_accuracy": right / count / slots,
        "repeat_accuracy": same / count / slots,
        "share_changed": moved_n / count,
    }


def train(
    data,
    mcfg: MotionConfig,
    cfg: TrainConfig,
    out: Path,
    device="cuda",
    on_save=lambda: None,
    begin: Path | None = None,
):
    began = time.time()
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(cfg.seed)
    fit = Windows(data, False, mcfg.context, device)
    held = Windows(data, True, mcfg.context, device)
    model = MotionModel(mcfg).to(device)
    if begin:
        model.load_state_dict(torch.load(begin, map_location=device, weights_only=True)["state"])
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    slots = model.moving
    fwd = torch.compile(model) if device == "cuda" else model
    decay = [p for p in model.parameters() if p.dim() >= 2]
    plain = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.decay}, {"params": plain, "weight_decay": 0}],
        lr=cfg.lr,
        betas=(0.9, 0.98),
        fused=device == "cuda",
    )
    out.mkdir(parents=True, exist_ok=True)
    log, best, step = [], float("inf"), 0
    amp = torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")
    while True:
        # Cosine over whichever limit is nearer, so a run cut by the clock still cools down.
        done = max(step / cfg.steps, (time.time() - began) / 60 / cfg.minutes)
        if done < 1:
            scale = min(1, (step + 1) / cfg.warmup) * (
                0.03 + 0.97 * (1 + math.cos(math.pi * done)) / 2
            )
            for g in opt.param_groups:
                g["lr"] = cfg.lr * scale
            seq, talk = fit.draw(cfg.batch, rng)
            hide = torch.rand(len(talk), 1, device=talk.device) < cfg.untold
            talk = torch.where(hide, UNTOLD, talk)
            past = corrupted(seq[:, :-1], cfg.corrupt, mcfg.codes, slots)
            with amp:
                logits = fwd(past, talk[:, 1:], seq[:, 1:])
            loss = F.cross_entropy(
                logits.float()[:, slots].flatten(0, 1), seq[:, 1:, slots].flatten()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        if step % cfg.val_every == 0 or done >= 1:
            with amp:
                v = validate(model, held, cfg.val_batches, cfg.batch)
            v.update(step=step, train_loss=loss.item(), minutes=(time.time() - began) / 60)
            log.append(v)
            print(json.dumps({k: round(x, 4) for k, x in v.items()}), flush=True)
            if v["bits_per_face"] < best:
                best = v["bits_per_face"]
                model.save(out / "motion.pt", step=step, val=v)
            (out / "log.json").write_text(json.dumps(log, indent=1))
            on_save()
        if done >= 1:
            return log
