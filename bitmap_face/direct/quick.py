"""
Teach the direct face to draw in a few passes what takes it 64.

The slow painter carries noise to a face in many small steps, and the same noise always ends
at the same face. A copy of it learns to cover each stretch of that journey in one stride: it
is put at the start of the stretch and asked where the slow painter is at the end. How closely
to follow the words is learned too, so the copy needs no second pass without them.

Only the painter learns. The trunk, which reads the words and the past, stays as it was.

A run that is cut off and started again carries on from its last save, time already spent
included.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from bitmap_face.direct.clocks import clocks
from bitmap_face.direct.model import DirectConfig, DirectFace
from bitmap_face.direct.train import LATER, Windows, redrawn, smudged
from bitmap_face.motion.mood import sooner


@dataclass
class QuickConfig:
    minutes: float = 80.0
    batch: int = 128  # journeys a step, each giving one lesson per stride
    strides: int = 8
    passes: int = 64  # of the slow painter; a multiple of `strides`
    guide: float = 2.0  # furthest the words are followed
    plain: float = 0.3  # share of journeys with the words followed as they are
    lr: float = 2e-4
    warmup: int = 200
    specks: float = 0.02
    smudges: float = 0.3
    hold: float = 1.0  # how closely the slow painter keeps to the portrait
    links: int = 0  # frames before each lesson that the slow painter has drawn again itself
    average: float = 0.999
    every: int = 1000
    seed: int = 0


@torch.no_grad()
def journey(
    paint, noise, last, told, untold, guide, passes: int, strides: int, portrait=None,
    stranger=None, hold: float = 1.0,
) -> torch.Tensor:  # fmt: skip
    """Where the slow painter is before the first stride and after each: (strides + 1, n, 32, 32)."""
    n = len(noise)
    ahead = torch.ones(2 * n, dtype=torch.long, device=noise.device)
    twice, moments = torch.cat([last, last]), torch.cat([told, untold])
    shown = None if portrait is None else torch.cat([portrait, portrait])
    x, stops, g = noise, [noise], guide[:, None, None]
    for i in range(passes):
        t = torch.full((2 * n,), i / passes, device=noise.device)
        clean, plain = (
            paint(torch.cat([x, x]), t, twice, moments, ahead, None, shown).float().chunk(2)
        )
        clean = plain + g * (clean - plain)
        if stranger is not None and hold != 1:
            loose = paint(x, t[:n], last, stranger, ahead[:n], None, None).float()
            clean = clean + (hold - 1) * (clean - loose)
        x = x + (clean - x) / (passes - i)
        if (i + 1) % (passes // strides) == 0:
            stops.append(x)
    return torch.stack(stops)


def lessons(stops: torch.Tensor):
    """
    For each stride: where it starts, the share of face there, and the face to aim for so that
    the stride lands where the slow painter does. All flat, stride by stride.
    """
    k, n = len(stops) - 1, stops.shape[1]
    t = (torch.arange(k, device=stops.device) / k).repeat_interleave(n)
    left = (k - torch.arange(k, device=stops.device)).view(-1, 1, 1, 1)
    aim = stops[:-1] + (stops[1:] - stops[:-1]) * left
    return stops[:-1].flatten(0, 1), t, aim.flatten(0, 1)


def moments(model, past, scene, at):
    """The trunk's view of the moments `at`, with the words and without, and the last faces."""
    row, words = torch.arange(len(past), device=past.device), scene.words
    told, untold = (
        model.read(past, w, scene.who, scene.talk, scene.clocks, scene.portrait, scene.sounds)[
            row, at
        ].float()
        for w in (words, torch.zeros_like(words))
    )
    return told, untold, past[row, at]


def unknown(model, past, scene, at):
    """The trunk's view of the moments `at` without the portrait."""
    row = torch.arange(len(past), device=past.device)
    seen = model.read(past, scene.words, scene.who, scene.talk, scene.clocks, None, scene.sounds)
    return seen[row, at].float()


@torch.no_grad()
def compare(slow, quick, windows: Windows, cfg: QuickConfig, batches: int) -> dict[str, float]:
    """
    From the same noise, on held-out people: pixels that differ from the slow painter's face, for
    the quick one and for the slow one cut to as many passes; and how often each moves at all.
    """
    dev, c, out = windows.states.device, slow.cfg.context, {}
    for g in (1.0, cfg.guide):
        rng, seed = np.random.default_rng(1), torch.Generator(dev)
        for b in range(batches):
            s = windows.draw(cfg.batch, rng)
            at = torch.full((cfg.batch,), c - 1, device=dev)
            told, untold, last = moments(slow, s.faces[:, :c], s, at)
            stranger = unknown(slow, s.faces[:, :c], s, at) if cfg.hold != 1 else None
            drawn = {}
            for name, m, n in (
                ("slow", slow, cfg.passes), ("cut", slow, cfg.strides), ("quick", quick, 0)
            ):  # fmt: skip
                seed.manual_seed(b)
                drawn[name] = m.draw(
                    last, told, untold, g, n, generator=seed, portrait=s.portrait,
                    stranger=None if m is quick else stranger, hold=cfg.hold,
                )  # fmt: skip
            for name, x in drawn.items():
                moved = (x != last).any(-1).any(-1).float().mean().item()
                out.setdefault(f"{name}_moves_{g:g}", []).append(moved)
            for key, name in (("wrong", "quick"), ("wrong_cut", "cut")):
                wrong = (drawn[name] != drawn["slow"]).float().mean().item() * 1024
                out.setdefault(f"{key}_{g:g}", []).append(wrong)
    return {k: float(np.mean(v)) for k, v in out.items()}


def quicken(
    slow: DirectFace, data: dict, states: torch.Tensor, cfg: QuickConfig, out: Path,
    on_save=lambda: None,
) -> list[dict]:  # fmt: skip
    began = time.time()
    if cfg.passes % cfg.strides:
        raise ValueError("passes must be a multiple of strides")
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    rng, dev = np.random.default_rng(cfg.seed), states.device
    data = dict(data)
    data["later"] = sooner(data["soon"], LATER, data["start"], data["length"])
    data["bits"] = torch.as_tensor(data["bits"], device=dev)  # one copy for every `Windows`
    data["clocks"] = clocks(data["now"], data["who"], data["talk"], data["start"], data["length"])
    fit, held = (Windows(data, states, h, slow.cfg) for h in (False, True))
    slow = slow.eval().requires_grad_(False)
    model = DirectFace(replace(DirectConfig(**asdict(slow.cfg)), strides=cfg.strides)).to(dev)
    missing, extra = model.load_state_dict(slow.state_dict(), strict=False)
    if extra or any(not k.startswith("lean.") for k in missing):
        raise ValueError(f"weights do not line up: {missing} {extra}")
    for name in ("see", "hear", "talk", "who", "when", "clock", "say", "know", "trunk", "settle"):
        if hasattr(model, name):
            getattr(model, name).requires_grad_(False)
    learns = [p for p in model.parameters() if p.requires_grad]
    best = copy.deepcopy(model).requires_grad_(False)
    kept = [q for p, q in zip(model.parameters(), best.parameters()) if p.requires_grad]
    print(f"{sum(p.numel() for p in learns) / 1e6:.2f} M weights learn", flush=True)
    gpu = dev.type == "cuda"
    walk, paint = slow.paint, model.paint
    if gpu:
        walk, paint = torch.compile(walk), torch.compile(paint)
    opt = torch.optim.AdamW(learns, lr=cfg.lr, betas=(0.9, 0.98), weight_decay=0.0, fused=gpu)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=gpu)
    out.mkdir(parents=True, exist_ok=True)
    log, step, c, running = [], 0, slow.cfg.context, []
    halfway = out / "halfway.pt"
    if halfway.exists():
        h = torch.load(halfway, map_location=dev, weights_only=True)
        if h["options"] != asdict(cfg):
            raise ValueError(f"{halfway} is from a run with other options")
        model.load_state_dict(h["model"])
        best.load_state_dict(h["best"])
        opt.load_state_dict(h["opt"])
        log, step, began = h["log"], h["step"], time.time() - 60 * h["log"][-1]["minutes"]
        rng = np.random.default_rng(cfg.seed + step)
        torch.manual_seed(cfg.seed + step)
        print(f"carrying on from step {step}", flush=True)
    while True:
        done = (time.time() - began) / 60 / cfg.minutes
        if done < 1:
            scale = min(1, (step + 1) / cfg.warmup)
            for g in opt.param_groups:
                g["lr"] = cfg.lr * scale * (0.02 + 0.98 * (1 + math.cos(math.pi * done)) / 2)
            s = fit.draw(cfg.batch, rng, 0.25)
            b, past = cfg.batch, s.faces[:, :c]
            rate = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1).clamp(min=0) * cfg.specks
            past = torch.where(torch.rand_like(past) < rate, -past, past)
            past = smudged(past, cfg.smudges)
            at = torch.randint(c // 2, c, (b,), device=dev)
            if cfg.links:
                with amp, torch.no_grad():
                    told = (s.words, s.who, s.talk, s.clocks, s.portrait, s.sounds)
                    seen = slow.read(past, *told)
                    past = redrawn(walk, past, seen, s.portrait, at[:, None], cfg.links)
            guide = 1 + (cfg.guide - 1) * torch.rand(b, device=dev)
            guide = torch.where(torch.rand(b, device=dev) < cfg.plain, 1.0, guide)
            noise = slow.cfg.noise * torch.randn(b, 32, 32, device=dev)
            with amp:
                with torch.no_grad():
                    told, untold, last = moments(slow, past, s, at)
                    stranger = unknown(slow, past, s, at) if cfg.hold != 1 else None
                    lean = (told - untold) * (guide[:, None] - 1)
                    stops = journey(
                        walk, noise, last, told, untold, guide, cfg.passes, cfg.strides, s.portrait,
                        stranger, cfg.hold,
                    )  # fmt: skip
                    x, t, aim = lessons(stops)
                k = cfg.strides
                ahead = torch.ones(k * b, dtype=torch.long, device=dev)
                guess = paint(
                    x,
                    t,
                    last.repeat(k, 1, 1),
                    told.repeat(k, 1),
                    ahead,
                    lean.repeat(k, 1),
                    s.portrait.repeat(k, 1, 1),
                )
            error = (guess.float() - aim).square().mean((1, 2))
            loss = (error / (1 - t) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learns, 1.0)
            opt.step()
            step += 1
            keep = min(cfg.average, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(kept, learns, 1 - keep)
            running.append(loss.detach())
        if step % cfg.every == 0 or done >= 1:
            with amp:
                v = compare(slow, best, held, cfg, 4)
            mean = torch.stack(running).mean().item() if running else float("nan")
            v |= {"step": step, "train": mean, "minutes": (time.time() - began) / 60}
            running = []
            log.append(v)
            print(json.dumps({k: round(x, 4) for k, x in v.items()}), flush=True)
            best.save(out / "direct.pt", step=step, val=v)
            (out / "log.json").write_text(json.dumps(log, indent=1))
            here = {
                "options": asdict(cfg), "model": model.state_dict(), "best": best.state_dict(),
                "opt": opt.state_dict(), "log": log, "step": step,
            }  # fmt: skip
            torch.save(here, halfway.with_suffix(".part"))
            halfway.with_suffix(".part").replace(halfway)
            on_save()
        if done >= 1:
            return log
