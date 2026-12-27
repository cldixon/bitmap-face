"""
Teach the quick painter to move more like a person and less like a flicker.

Acting, a face goes on from its own drawings. Small slips add up there: brows and smiles are
redrawn a little differently every few frames, and a prop once smeared stays smeared. The
recordings hold no such pasts, so nothing in training says what to do about them. This stage
learns from two kinds of scene, half and half:

    takes    the model's own acting, and beside it the same acting tidied: each frame is read as
             a pose of the character, the poses are kept from fluttering, and drawn afresh.
             From the past as it was, slips and all, it learns to draw the tidy frame
    people   recordings, with the flutter of the face tracker taken out in the same way

The quick painter carries each noise to one face, and that has to stay so for a few strides to
be enough. In a take, the noise behind every frame is known. For a recording it is chosen: of a
few noises, the one that a frozen copy already carries nearest to what the person did next. The
frozen copy's journey is then bent, evenly, so that it ends at the face wanted.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from bitmap_face.direct.model import DirectFace
from bitmap_face.direct.quick import lessons
from bitmap_face.direct.train import smudged, unpack


@dataclass
class SmoothConfig:
    minutes: float = 20.0
    windows: int = 16  # of each kind, a step
    faces: int = 8  # drawn per window
    tries: int = 6  # noises to choose from for a recorded face
    tidy: float = 0.5  # share of takes shown with a tidy past as well as a tidy next frame
    lr: float = 1e-4
    trunk: float = 0.4  # the trunk's learning rate, as a share of the painter's
    warmup: int = 100
    specks: float = 0.01
    smudges: float = 0.3
    average: float = 0.998
    every: int = 500
    seed: int = 0


@torch.no_grad()
def strides(model, paint, noise, last, moment, portrait) -> torch.Tensor:
    """Where a quick painter is before its first stride and after each: (strides + 1, n, 32, 32)."""
    n, k = len(noise), model.cfg.strides
    ahead, x, stops = torch.ones(n, dtype=torch.long, device=noise.device), noise, [noise]
    for i in range(k):
        t = torch.full((n,), i / k, device=noise.device)
        clean = paint(x, t, last, moment, ahead, None, portrait).float()
        x = x + (clean - x) / (k - i)
        stops.append(x)
    return torch.stack(stops)


def bent(stops: torch.Tensor, face: torch.Tensor) -> torch.Tensor:
    """The same journey, led evenly aside so that it ends at `face`."""
    share = torch.linspace(0, 1, len(stops), device=stops.device).view(-1, 1, 1, 1)
    return stops + share * (face - stops[-1])


def nearest(stops: torch.Tensor, face: torch.Tensor, tries: int):
    """`stops` for `tries` noises a face, one try after another -> the best of each, and its miss."""
    ends = stops[-1].unflatten(0, (tries, len(face)))
    miss = ((ends > 0) != (face > 0)).flatten(2).sum(-1)
    best = miss.argmin(0)
    one = torch.arange(len(face), device=face.device)
    return stops.unflatten(1, (tries, len(face)))[:, best, one], miss[best, one]


class Scenes:
    """
    `scenes` has faces (n, long, 128), portrait (n, 128), rows (n, long, 3), who, talk (n, long)
    and clocks (n, long, 4). The first of them were acted from frame `first` on: `takes` and
    `tidy` (m, long - first, 128), and `noise` (m, long - first, 32, 32).
    """

    def __init__(self, scenes: dict, takes, tidy, noise, states, context: int):
        dev = states.device
        self.states, self.context = states, context
        self.track = {
            k: torch.as_tensor(scenes[k], device=dev)
            for k in ("faces", "portrait", "rows", "who", "talk", "clocks")
        }
        self.noise, self.acted = noise, len(takes)
        self.long = self.track["faces"].shape[1]
        self.first = self.long - takes.shape[1]
        before = self.track["faces"][: self.acted, : self.first]
        self.takes, self.tidy = (
            torch.cat([before, torch.as_tensor(x, device=dev)], 1) for x in (takes, tidy)
        )

    def draw(self, n: int, faces: int, acted: bool, tidy: float):
        """Windows, and in each some frames to draw: what `read` takes, places, faces, noises."""
        dev, c = self.states.device, self.context
        i = torch.randint(self.acted if acted else len(self.track["faces"]), (n,), device=dev)
        a = torch.randint(self.long - c, (n,), device=dev)
        if acted:  # with at least half a window of its own frames to draw
            a = torch.randint(max(self.first - c // 2, 0), self.long - c, (n,), device=dev)
        ix = a[:, None] + torch.arange(c, device=dev)
        near = (i[:, None], ix + 1)
        low = (self.first - 1 - a).clamp(min=0) if acted else torch.zeros_like(a)
        at = low[:, None] + (torch.rand(n, faces, device=dev) * (c - low)[:, None]).long()
        aim = (i[:, None], a[:, None] + at + 1)
        if acted:
            kept = torch.rand(n, 1, 1, device=dev) < tidy
            past = torch.where(kept, self.tidy[i[:, None], ix], self.takes[i[:, None], ix])
            face, noise = self.tidy[aim], self.noise[aim[0], aim[1] - self.first].float()
        else:
            past, face, noise = self.track["faces"][i[:, None], ix], self.track["faces"][aim], None
        t = self.track
        told = (
            self.states[t["rows"][near].long()].float(), t["who"][near].long(),
            t["talk"][near].long(), t["clocks"][near].long(), unpack(t["portrait"][i]),
        )  # fmt: skip
        return unpack(past), told, at, unpack(face), noise


def smooth(
    quick: DirectFace, scenes: Scenes, cfg: SmoothConfig, out: Path, on_save=lambda: None
) -> list[dict]:
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    dev = scenes.states.device
    old = quick.eval().requires_grad_(False)
    model = copy.deepcopy(old).requires_grad_(True)
    best = copy.deepcopy(old)
    reading = ("see", "hear", "talk", "who", "when", "clock", "know", "trunk", "settle")
    parts = {True: [], False: []}
    for name, p in model.named_parameters():
        parts[name.split(".")[0] in reading].append(p)
    groups = [
        {"params": parts[False], "lr": cfg.lr},
        {"params": parts[True], "lr": cfg.lr * cfg.trunk},
    ]
    gpu = dev.type == "cuda"
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=0.0, fused=gpu)
    full = [g["lr"] for g in opt.param_groups]
    see, walk, read, paint = old.read, old.paint, model.read, model.paint
    if gpu:
        see, walk, read, paint = map(torch.compile, (see, walk, read, paint))
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=gpu)
    learns, kept = list(model.parameters()), list(best.parameters())
    out.mkdir(parents=True, exist_ok=True)
    log, step, running, n, k = [], 0, [], cfg.windows, old.cfg.strides
    row, began = torch.arange(n, device=dev)[:, None], time.time()
    while True:
        done = (time.time() - began) / 60 / cfg.minutes
        if done < 1:
            scale = min(1, (step + 1) / cfg.warmup) * (1 + math.cos(math.pi * done)) / 2
            for g, rate in zip(opt.param_groups, full):
                g["lr"] = rate * max(scale, 0.02)
            losses, note = [], []
            opt.zero_grad(set_to_none=True)
            for acted in (True, False):
                past, told, at, face, noise = scenes.draw(n, cfg.faces, acted, cfg.tidy)
                if not acted:
                    rate = (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1).clamp(min=0) * cfg.specks
                    past = torch.where(torch.rand_like(past) < rate, -past, past)
                    past = smudged(past, cfg.smudges)
                last, face = past[row, at].flatten(0, 1), face.flatten(0, 1)
                shown = told[-1].repeat_interleave(cfg.faces, 0)
                with amp, torch.no_grad():
                    moment = see(past, *told)[row, at].flatten(0, 1).float()
                    if acted:
                        stops = strides(old, walk, noise.flatten(0, 1), last, moment, shown)
                        miss = ((stops[-1] > 0) != (face > 0)).flatten(1).sum(-1)
                    else:
                        r = cfg.tries
                        noise = old.cfg.noise * torch.randn(r * len(face), 32, 32, device=dev)
                        many = (x.repeat(r, *[1] * (x.dim() - 1)) for x in (last, moment, shown))
                        stops, miss = nearest(strides(old, walk, noise, *many), face, r)
                    x, t, aim = lessons(bent(stops, face))
                with amp:
                    moment = read(past, *told)[row, at].flatten(0, 1)
                    ahead = torch.ones(len(x), dtype=torch.long, device=dev)
                    last, moment, shown = (
                        v.repeat(k, *[1] * (v.dim() - 1)) for v in (last, moment, shown)
                    )
                    guess = paint(x, t, last, moment, ahead, None, shown)
                error = (guess.float() - aim).square().mean((1, 2)) / (1 - t) ** 2
                loss = error.mean()
                loss.backward()
                losses.append(loss.detach())
                note.append(miss.float().mean())
            torch.nn.utils.clip_grad_norm_(learns, 1.0)
            opt.step()
            step += 1
            keep = min(cfg.average, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(kept, learns, 1 - keep)
            running.append(torch.stack(losses + note))
        if step % cfg.every == 0 or done >= 1:
            names = ("takes", "people", "takes_px", "people_px")
            v = dict(zip(names, torch.stack(running).mean(0).tolist())) if running else {}
            v |= {"step": step, "minutes": (time.time() - began) / 60}
            running = []
            log.append(v)
            print(json.dumps({a: round(b, 4) for a, b in v.items()}), flush=True)
            best.save(out / "direct.pt", step=step, val=v, options=asdict(cfg))
            (out / "log.json").write_text(json.dumps(log, indent=1))
            on_save()
        if done >= 1:
            return log


def noises(cfg, seed: int, clips: int, batch: int, frames: int, dev) -> torch.Tensor:
    """The noise that `roll` drew `clips` takes from, `batch` at a time, seeded `seed` + first."""
    out = torch.empty(clips, frames, 32, 32, dtype=torch.float16, device=dev)
    for a in range(0, clips, batch):
        g = torch.Generator(dev).manual_seed(seed + a)
        n = min(batch, clips - a)
        for i in range(frames):
            out[a : a + n, i] = cfg.noise * torch.randn((n, 32, 32), device=dev, generator=g)
    return out


__all__ = ["Scenes", "SmoothConfig", "bent", "nearest", "noises", "smooth", "strides"]
