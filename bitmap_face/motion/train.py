"""
Train the motion model on coded recordings.

The data is one `.npz`: `codes` (n, slots) uint8, `talk` (n,) bool, and segment
tables `start`, `length`, `held` (True for people kept out of training). Windows
never cross a segment. Runs stop at a step count or a wall-clock limit, whichever
comes first, because the GPU is billed by the second.

A model that takes moods also needs `mood`, one row per frame of the first copy of
the recordings; later copies of `codes` are the same motion on other characters.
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
    untold_mood: float = 0.15  # share of windows not told the mood
    loose_mood: float = 0.0  # most a told mood strays from the face's own, in its units
    base_lr: float = 1.0  # times `lr`, for the weights that came from `begin`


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
        self.mood = None
        if "mood" in data:
            self.mood = torch.as_tensor(data["mood"].astype(np.float32), device=device)

    def draw(self, n: int, rng: np.random.Generator):
        """Codes (n, context + 1, slots), talk (n, context + 1) and moods, if there are any."""
        u = rng.integers(0, self.edge[-1], n)
        i = np.searchsorted(self.edge, u, side="right")
        at = self.start[i] + u - (self.edge[i] - (self.length[i] - self.context))
        idx = torch.as_tensor(at, device=self.codes.device)[:, None] + self.span
        mood = None if self.mood is None else self.mood[idx % len(self.mood)]
        return self.codes[idx].long(), self.talk[idx].long(), mood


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


def strayed(mood: torch.Tensor, most: float, every: int = 15) -> torch.Tensor:
    """
    Moods (b, t, k) with slow noise, by a different amount per window. A mood guessed from
    words never quite fits the face so far; a model that has only seen moods that fit
    keeps correcting itself, and flickers.
    """
    b, t, k = mood.shape
    knots = torch.randn(b, k, t // every + 2, device=mood.device)
    noise = F.interpolate(knots, size=t, mode="linear", align_corners=True)
    noise = noise + torch.randn(b, k, 1, device=mood.device)
    return mood + most * torch.rand(b, 1, 1, device=mood.device) * noise.transpose(1, 2)


@torch.no_grad()
def validate(model, windows, n: int, batch: int, told: bool = True) -> dict[str, float]:
    """
    Bits per face on held-out people, beside the share of codes that simply repeat.
    `told` is whether a model that takes moods is given them.
    """
    model.eval()
    rng = np.random.default_rng(1)
    total, moved, moved_n, right, same, count = 0.0, 0.0, 0, 0, 0, 0
    for _ in range(n):
        seq, talk, mood = windows.draw(batch, rng)
        mood = mood[:, 1:] if told and model.mood_in is not None else None
        past, target = seq[:, :-1], seq[:, 1:]
        logits = model(past, talk[:, 1:], target, mood).float()[:, model.moving]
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
        found = torch.load(begin, map_location=device, weights_only=True)["state"]
        missing, extra = model.load_state_dict(found, strict=False)
        if extra or any(not k.startswith("mood_in.") for k in missing):
            raise ValueError(f"{begin} is another shape of model: {missing} {extra}")
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    slots = model.moving
    fwd = torch.compile(model) if device == "cuda" else model
    groups = []
    for name, p in model.named_parameters():
        rate = 1.0 if name.startswith("mood_in.") else cfg.base_lr
        groups.append({"params": [p], "weight_decay": cfg.decay * (p.dim() >= 2), "rate": rate})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), fused=device == "cuda")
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
                g["lr"] = cfg.lr * scale * g["rate"]
            seq, talk, mood = fit.draw(cfg.batch, rng)
            hide = torch.rand(len(talk), 1, device=talk.device) < cfg.untold
            talk = torch.where(hide, UNTOLD, talk)
            if mcfg.moods:
                hide = torch.rand(len(talk), 1, 1, device=talk.device) < cfg.untold_mood
                mood = strayed(mood[:, 1:], cfg.loose_mood).masked_fill(hide, float("nan"))
            else:
                mood = None
            past = corrupted(seq[:, :-1], cfg.corrupt, mcfg.codes, slots)
            with amp:
                logits = fwd(past, talk[:, 1:], seq[:, 1:], mood)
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
                if mcfg.moods:
                    v["bits_untold"] = validate(model, held, cfg.val_batches, cfg.batch, False)[
                        "bits_per_face"
                    ]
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
