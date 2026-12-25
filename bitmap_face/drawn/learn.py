"""
Train a `PictureTokenizer` on packed pairs of neighbouring frames.

Three things are asked of it: draw the picture back; give two neighbouring frames
nearby values, so that a still face keeps its codes; and nothing else. The pictures
are varied on the way in, by means that know nothing about faces: slid by a few
pixels, mirrored, and cut together with another picture.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from bitmap_face.drawn.net import Config, PictureTokenizer

#: AdamW's rate, for the parameters Muon does not take, as a share of Muon's.
REST = 0.06


def unpack(p: Tensor) -> Tensor:
    """(..., 128) packed bytes -> (..., 32, 32) bits, on whatever device they are on."""
    shift = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    return ((p[..., None] >> shift) & 1).view(*p.shape[:-1], 32, 32)


def vary(x: Tensor, slide: float = 0.35, mirror: float = 0.5, cut: float = 0.25) -> Tensor:
    """(B, 2, 32, 32): the same change for both frames of a pair."""
    b, dev = len(x), x.device
    x = torch.where((torch.rand(b, device=dev) < mirror)[:, None, None, None], x.flip(-1), x)
    # slide by up to 3 pixels, bringing in paper
    d = torch.randint(-3, 4, (b, 2), device=dev) * (torch.rand(b, 1, device=dev) < slide)
    at = torch.arange(32, device=dev)
    ys, xs = at[None] - d[:, :1] + 3, at[None] - d[:, 1:] + 3
    p = F.pad(x, (3, 3, 3, 3))
    n = torch.arange(b, device=dev)[:, None, None]
    x = p.transpose(1, 2).transpose(2, 3)[n, ys[:, :, None], xs[:, None, :]].permute(0, 3, 1, 2)
    # a rectangle of somebody else
    w = torch.randint(6, 20, (b, 2), device=dev)
    o = (torch.rand(b, 2, device=dev) * (33 - w)).long()
    row = (at[None] >= o[:, :1]) & (at[None] < o[:, :1] + w[:, :1])
    col = (at[None] >= o[:, 1:]) & (at[None] < o[:, 1:] + w[:, 1:])
    hole = row[:, :, None] & col[:, None, :] & (torch.rand(b, device=dev) < cut)[:, None, None]
    return torch.where(hole[:, None], x.roll(1, 0), x)


def train(
    cfg: Config, data: np.ndarray, *, minutes: float, batch: int = 768, lr: float = 0.02,
    calm: float = 0.05, tests: dict[str, np.ndarray] | None = None, say=print, seed: int = 0,
) -> tuple[PictureTokenizer, list[dict]]:  # fmt: skip
    """Runs for a fixed time, with the learning rate falling to nothing at the end of it."""
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool = torch.from_numpy(data).to(dev)
    model = PictureTokenizer(cfg).to(dev)
    slow = copy.deepcopy(model).eval()
    # Muon learns the transformers' matrices from far fewer pictures than AdamW does.
    inside = [
        p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith(("reader", "writer"))
    ]
    taken = {id(p) for p in inside}
    rest = [p for p in model.parameters() if id(p) not in taken]
    opts = [
        torch.optim.Muon(inside, lr=lr, weight_decay=0.02),
        torch.optim.AdamW(rest, lr=lr * REST, betas=(0.9, 0.98), weight_decay=0.0),
    ]

    def loss_fn(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = model.encode(x.flatten(0, 1))
        lg = model.logits(model.round(z))
        draw = F.binary_cross_entropy_with_logits(lg, x.flatten(0, 1).float()) * 1024
        z = z.view(len(x), 2, *z.shape[1:])
        moved = (z[:, 0] - z[:, 1]).square().mean((1, 2))
        # Frames that differ more may move further.
        near = 1 / (1 + (x[:, 0] ^ x[:, 1]).flatten(1).sum(1).float() / 8)
        return draw, (moved * near).mean() * 1024, (lg > 0)

    step_fn = torch.compile(loss_fn) if dev == "cuda" else loss_fn
    start, step, log = time.time(), 0, []
    warm = min(0.4, minutes * 0.05) * 60
    while True:
        spent = time.time() - start
        if spent > minutes * 60 and step > 3:
            break
        if step == 3:  # compiling is not training
            start = time.time()
            spent = 0
        frac = min(1.0, spent / (minutes * 60))
        rate = lr * min(1.0, (spent + 1) / warm) * 0.5 * (1 + math.cos(math.pi * frac))
        for opt, part in zip(opts, (1.0, REST)):
            for g in opt.param_groups:
                g["lr"] = max(rate, 1e-5) * part
        x = vary(unpack(pool[torch.randint(len(pool), (batch // 2,), device=dev)]))
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            draw, still, _ = step_fn(x)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        (draw + calm * still).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 40.0)
        for opt in opts:
            opt.step()
        step += 1
        with torch.no_grad():
            k = min(0.999, (step + 1) / (step + 10))
            torch._foreach_lerp_(list(slow.parameters()), list(model.parameters()), 1 - k)
            slow.spread.load_state_dict(model.spread.state_dict())
        if step % 1000 == 0:
            row = {"step": step, "minutes": round(spent / 60, 2), "draw": round(draw.item(), 2),
                   "still": round(still.item(), 3)}  # fmt: skip
            if tests and step % 4000 == 0:
                row |= score(slow, tests)
            log.append(row)
            say(row)
    log.append({"step": step, "minutes": minutes, **(score(slow, tests) if tests else {})})
    return slow, log


@torch.no_grad()
def score(model: PictureTokenizer, tests: dict[str, np.ndarray]) -> dict[str, float]:
    """Wrong pixels of 1,024, on average, for each set of stills."""
    dev, was = next(model.parameters()).device, model.training
    model.eval()
    out = {}
    for name, a in tests.items():
        x = torch.from_numpy(a).to(dev)
        got = torch.cat([model.rebuild(c) for c in x.split(1024)])
        out[name] = round((got != x).flatten(1).sum(1).float().mean().item(), 2)
    model.train(was)
    return out
