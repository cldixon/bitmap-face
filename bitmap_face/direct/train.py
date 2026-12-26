"""
Train the direct face on recorded people.

`data` holds the pictures (`bits`, 128 bytes a frame), the tracks of `motion.words`
(`now`, `soon`, `who`, `talk`) and the segment tables `start`, `length`, `held`. `states`
has one row per word, row 0 for none.

`hear="other"` trains the control: the same words at the same times, but borrowed from
elsewhere in the recordings. Whatever the real words teach is what is left between the two.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bitmap_face.direct.model import UNTOLD, DirectConfig, DirectFace
from bitmap_face.motion.mood import sooner

LATER = 3.0  # seconds that `later` looks beyond `soon`
HORIZONS = (1, 8, 30, 60)


@dataclass
class TrainConfig:
    minutes: float = 15.0
    batch: int = 64
    faces: int = 12  # drawn per window
    near: float = 0.6  # share of them that are the very next face
    lr: float = 4e-4
    warmup: int = 500
    decay: float = 0.02
    untold: float = 0.2  # share of windows without words, and as many not told who talks
    specks: float = 0.02  # most pixels flipped in a past, so its own slips do not derail it
    smudges: float = 0.3  # most frames of a past with a patch wiped or left over from before
    average: float = 0.999
    every: int = 2000
    hear: str = "own"
    seed: int = 0


def unpack(bits: torch.Tensor) -> torch.Tensor:
    """(..., 128) bytes -> (..., 32, 32) of -1 and 1."""
    place = torch.arange(7, -1, -1, device=bits.device)
    return ((bits[..., None] >> place & 1).flatten(-2).unflatten(-1, (32, 32)) * 2 - 1).float()


class Windows:
    def __init__(self, data: dict, states: torch.Tensor, held: bool, cfg: DirectConfig, hear="own"):
        dev = states.device
        self.states, self.cfg, self.hear = states, cfg, hear
        self.reach = cfg.context + cfg.ahead
        keep = (data["held"] == held) & (data["length"] > self.reach)
        self.start, self.length = data["start"][keep], data["length"][keep]
        self.edge = np.cumsum(self.length - self.reach)
        self.track = {
            k: torch.as_tensor(data[k], device=dev)
            for k in ("bits", "now", "soon", "later", "who", "talk")
        }
        rows = np.concatenate([data["now"][a : a + n : 7] for a, n in zip(self.start, self.length)])
        self.rows = torch.as_tensor(np.unique(np.r_[0, rows])[1:], device=dev)

    def draw(self, n: int, rng: np.random.Generator):
        """Faces (n, context + ahead) and, for frames 1..context, words, who and talk."""
        u = rng.integers(0, self.edge[-1], n)
        i = np.searchsorted(self.edge, u, side="right")
        at = self.start[i] + u - (self.edge[i] - (self.length[i] - self.reach))
        dev, c = self.states.device, self.cfg.context
        at = torch.as_tensor(at, device=dev)[:, None]
        faces = self.track["bits"][at + torch.arange(self.reach, device=dev)]
        near = at + torch.arange(1, c + 1, device=dev)
        rows = torch.stack([self.track[k][near] for k in ("now", "soon", "later")], -1).long()
        if self.hear == "other":
            far = rng.integers(len(self.rows) // 8, len(self.rows) * 7 // 8, n)
            far = torch.as_tensor(far, device=dev)[:, None, None]
            k = torch.searchsorted(self.rows, rows).clamp(max=len(self.rows) - 1)
            rows = torch.where(rows > 0, self.rows[(k + far) % len(self.rows)].long(), rows)
        words = self.states[rows].float()
        return unpack(faces), words, self.track["who"][near].long(), self.track["talk"][near].long()


def smudged(past: torch.Tensor, most: float) -> torch.Tensor:
    """
    In half the windows, some frames lose a box of pixels: wiped to paper, or left as they
    were up to two seconds before. Those are the slips the model makes when it continues its
    own faces, and it has to learn to put a lost eyebrow back from the frames before.
    """
    b, t = past.shape[:2]
    dev = past.device
    rate = (torch.rand(b, 1, device=dev) * 2 - 1).clamp(min=0) * most
    hit = torch.rand(b, t, device=dev) < rate
    line = torch.arange(32, device=dev)

    def span():
        size = torch.randint(3, 14, (b, t, 1), device=dev)
        first = torch.randint(-2, 30, (b, t, 1), device=dev)
        return (line >= first) & (line < first + size)

    box = span()[..., None] & span()[..., None, :] & hit[..., None, None]
    back = torch.randint(1, 31, (b, t), device=dev)
    old = (torch.arange(t, device=dev) - back).clamp(min=0)
    before = past[torch.arange(b, device=dev)[:, None], old]
    wiped = torch.rand(b, t, 1, 1, device=dev) < 0.5
    return torch.where(box, torch.where(wiped, -1.0, before), past)


@torch.no_grad()
def validate(model, windows: Windows, batches: int, batch: int) -> dict[str, float]:
    """Error at each horizon on held-out people, told the words and not, same noise for both."""
    dev, c = windows.states.device, model.cfg.context
    rng, out = np.random.default_rng(1), {}
    noise = torch.Generator(dev)
    for b in range(batches):
        faces, words, who, talk = windows.draw(batch, rng)
        last = faces[:, c - 1]
        for name, w in (("told", words), ("untold", torch.zeros_like(words))):
            moment = model.read(faces[:, :c], w, who, talk)[:, -1]
            for h in (h for h in HORIZONS if h <= model.cfg.ahead):
                ahead = torch.full((batch,), h, device=dev)
                noise.manual_seed(1000 * b + h)
                e = [
                    model.loss(faces[:, c - 1 + h], last, moment, ahead, noise).mean().item()
                    for _ in range(4)
                ]
                out.setdefault(f"{name}_{h}", []).append(np.mean(e))
    return {k: float(np.mean(v)) for k, v in out.items()}


def train(
    data: dict, states: torch.Tensor, mcfg: DirectConfig, cfg: TrainConfig, out: Path,
    on_save=lambda: None,
) -> list[dict]:  # fmt: skip
    began = time.time()
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    rng, dev = np.random.default_rng(cfg.seed), states.device
    data = dict(data)
    data["later"] = sooner(data["soon"], LATER, data["start"], data["length"])
    fit = Windows(data, states, False, mcfg, cfg.hear)
    held = Windows(data, states, True, mcfg, cfg.hear)
    model = DirectFace(mcfg).to(dev)
    model.loud.fill_(states[1::101].float().square().mean().sqrt())
    slow = copy.deepcopy(model).requires_grad_(False)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M weights", flush=True)
    gpu = dev.type == "cuda"
    read, loss_of = model.read, model.loss
    if gpu:
        read, loss_of = torch.compile(read), torch.compile(loss_of)
    groups = [
        {"params": [p for p in model.parameters() if (p.dim() >= 2) == wide], "weight_decay": d}
        for wide, d in ((True, cfg.decay), (False, 0.0))
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), fused=gpu)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=gpu)
    out.mkdir(parents=True, exist_ok=True)
    log, step, c, running = [], 0, mcfg.context, []
    while True:
        done = (time.time() - began) / 60 / cfg.minutes
        if done < 1:
            scale = min(1, (step + 1) / cfg.warmup) * (
                0.02 + 0.98 * (1 + math.cos(math.pi * done)) / 2
            )
            for g in opt.param_groups:
                g["lr"] = cfg.lr * scale
            faces, words, who, talk = fit.draw(cfg.batch, rng)
            b = len(faces)
            words = words * (torch.rand(b, 1, 1, 1, device=dev) >= cfg.untold)
            hide = torch.rand(b, 1, device=dev) < cfg.untold
            talk = torch.where(hide, UNTOLD, talk)
            rate = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1).clamp(min=0) * cfg.specks
            past = torch.where(torch.rand_like(faces[:, :c]) < rate, -faces[:, :c], faces[:, :c])
            past = smudged(past, cfg.smudges)
            at = torch.randint(0, c, (b, cfg.faces), device=dev)
            ahead = torch.randint(2, mcfg.ahead + 1, at.shape, device=dev)
            ahead = torch.where(torch.rand(at.shape, device=dev) < cfg.near, 1, ahead)
            row = torch.arange(b, device=dev)[:, None]
            with amp:
                moment = read(past, words, who, talk)[row, at].flatten(0, 1)
                face = faces[row, at + ahead].flatten(0, 1)
                last = past[row, at].flatten(0, 1)
                loss = loss_of(face, last, moment, ahead.flatten()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            keep = min(cfg.average, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(slow.parameters()), list(model.parameters()), 1 - keep)
            running.append(loss.detach())
        if step % cfg.every == 0 or done >= 1:
            with amp:
                v = validate(slow, held, 16, 64)
            mean = torch.stack(running).mean().item() if running else float("nan")
            v |= {"step": step, "train": mean, "minutes": (time.time() - began) / 60}
            running = []
            log.append(v)
            print(json.dumps({k: round(x, 4) for k, x in v.items()}), flush=True)
            slow.save(out / "direct.pt", step=step, val=v)
            (out / "log.json").write_text(json.dumps(log, indent=1))
            on_save()
        if done >= 1:
            return log
