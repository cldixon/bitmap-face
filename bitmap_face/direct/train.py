"""
Train the direct face on recorded people.

`data` holds the pictures (`bits`, 128 bytes a frame), the tracks of `motion.words`
(`now`, `soon`, `who`, `talk`) and the segment tables `start`, `length`, `held`. `states`
has one row per word, row 0 for none.

`hear="other"` trains the control: the same words at the same times, but borrowed from
elsewhere in the recordings. Whatever the real words teach is what is left between the two.

A recording can be drawn several times over, as different characters. `bits` then holds one
take after another, each as long as the tracks, and `portraits` (takes, segments, 128) one
picture of each character. `share` says how often each take is picked, `weight` how often
each segment is.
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

from bitmap_face.direct.clocks import clocks
from bitmap_face.direct.model import LONGEST, UNTOLD, DirectConfig, DirectFace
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
    unseen: float = 0.1  # share of windows without a portrait
    candid: float = 0.25  # share with any frame of the recording for a portrait
    muon: float = 0.0  # learning rate for the blocks' matrices under Muon; 0 is AdamW for all
    chains: int = 0  # runs of frames in each past that the model draws again itself
    links: int = 4  # frames in such a run
    hear: str = "own"
    seed: int = 0


@dataclass
class Scene:
    """Faces (n, context + ahead, 32, 32) and, for frames 1..context, what goes with them."""

    faces: torch.Tensor
    words: torch.Tensor
    who: torch.Tensor
    talk: torch.Tensor
    clocks: torch.Tensor
    portrait: torch.Tensor
    sounds: torch.Tensor | None = None  # (n, context, cfg.sounds, SOUNDS) if the face reads them


def unpack(bits: torch.Tensor) -> torch.Tensor:
    """(..., 128) bytes -> (..., 32, 32) of -1 and 1."""
    place = torch.arange(7, -1, -1, device=bits.device)
    return ((bits[..., None] >> place & 1).flatten(-2).unflatten(-1, (32, 32)) * 2 - 1).float()


class Windows:
    def __init__(
        self, data: dict, states: torch.Tensor, held: bool, cfg: DirectConfig, hear="own",
        take: int | None = None,
    ):  # fmt: skip
        dev = states.device
        self.states, self.cfg, self.hear = states, cfg, hear
        self.reach, self.long = cfg.context + cfg.ahead, len(data["now"])
        self.which = np.flatnonzero((data["held"] == held) & (data["length"] > self.reach))
        self.start, self.length = data["start"][self.which], data["length"][self.which]
        weight = data["weight"][self.which] if "weight" in data else np.ones(len(self.which))
        self.edge = np.cumsum((self.length - self.reach) * weight)
        takes = len(data["bits"]) // self.long
        self.share = np.asarray(data.get("share", np.full(takes, 1 / takes)), float)
        if take is not None:
            self.share = np.eye(takes)[take]
        self.track = {
            k: torch.as_tensor(data[k], device=dev)
            for k in ("bits", "now", "soon", "later", "who", "talk")
        }
        ticks = data["clocks"] if "clocks" in data else clocks(
            data["now"], data["who"], data["talk"], data["start"], data["length"]
        )  # fmt: skip
        self.track["clocks"] = torch.as_tensor(ticks, device=dev)
        if cfg.sounds:
            self.track["sounds"] = torch.as_tensor(data["sounds"], device=dev)
        self.portraits = None
        if "portraits" in data:
            self.portraits = torch.as_tensor(data["portraits"], device=dev)
        rows = np.concatenate([data["now"][a : a + n : 7] for a, n in zip(self.start, self.length)])
        self.rows = torch.as_tensor(np.unique(np.r_[0, rows])[1:], device=dev)

    def draw(self, n: int, rng: np.random.Generator, candid: float = 0.0) -> Scene:
        """`candid` is the share of portraits that are any frame of the same recording."""
        i = np.searchsorted(self.edge, rng.uniform(0, self.edge[-1], n), side="right")
        i = np.minimum(i, len(self.edge) - 1)
        first = self.start[i] + rng.integers(0, self.length[i] - self.reach)
        take = rng.choice(len(self.share), n, p=self.share)
        dev, c = self.states.device, self.cfg.context
        at = torch.as_tensor(first, device=dev)[:, None]
        drawn = at + torch.as_tensor(take * self.long, device=dev)[:, None]
        faces = self.track["bits"][drawn + torch.arange(self.reach, device=dev)]
        near = at + torch.arange(1, c + 1, device=dev)
        rows = torch.stack([self.track[k][near] for k in ("now", "soon", "later")], -1).long()
        if self.hear == "other":
            far = rng.integers(len(self.rows) // 8, len(self.rows) * 7 // 8, n)
            far = torch.as_tensor(far, device=dev)[:, None, None]
            k = torch.searchsorted(self.rows, rows).clamp(max=len(self.rows) - 1)
            rows = torch.where(rows > 0, self.rows[(k + far) % len(self.rows)].long(), rows)
        some = self.start[i] + rng.integers(0, self.length[i]) + take * self.long
        shown = self.track["bits"][torch.as_tensor(some, device=dev)]
        if self.portraits is not None:
            posed = self.portraits[
                torch.as_tensor(take, device=dev), torch.as_tensor(self.which[i], device=dev)
            ]
            loose = torch.as_tensor(rng.random(n) < candid, device=dev)[:, None]
            shown = torch.where(loose, shown, posed)
        mouth = None
        if self.cfg.sounds:
            soon = near[..., None] + torch.arange(self.cfg.sounds, device=dev)
            mouth = self.track["sounds"][soon].float() / 255
        return Scene(
            unpack(faces), self.states[rows].float(), self.track["who"][near].long(),
            self.track["talk"][near].long(), self.track["clocks"][near].long(), unpack(shown),
            mouth,
        )  # fmt: skip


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
def redrawn(paint, past, moment, portrait, ends: torch.Tensor, links: int, passes: int = 2):
    """
    The past with some of its frames in the model's own hand. Acting, it only ever continues its
    own drawings, and small slips in one are copied into the next; a recording has no such slips
    to learn from. So a few frames running, up to and including `ends` (b, chains), are blurred
    with noise until little but the pose is left, and drawn again, each from the one before.
    `moment` is the trunk's view of the past as it was.
    """
    b, k = ends.shape
    dev, out = past.device, past.clone()
    row = torch.arange(b, device=dev)[:, None].expand(b, k)
    shown = portrait.repeat_interleave(k, 0)
    ahead = torch.ones(b * k, dtype=torch.long, device=dev)
    for link in range(links):
        at = ends - (links - 1 - link)
        face, last = past[row, at].flatten(0, 1), out[row, at - 1].flatten(0, 1)
        told = moment[row, at - 1].flatten(0, 1)
        t = 0.15 + 0.3 * torch.rand(b * k, device=dev)
        x = t[:, None, None] * face + (1 - t[:, None, None]) * 2 * torch.randn_like(face)
        for i in range(passes):
            clean = paint(x, t, last, told, ahead, None, shown).float()
            step = 1 / (passes - i)
            x, t = x + (clean - x) * step, t + (1 - t) * step
        out[row, at] = torch.where(x > 0, 1.0, -1.0).view(b, k, 32, 32)
    return out


@torch.no_grad()
def validate(model, windows: Windows, batches: int, batch: int) -> dict[str, float]:
    """Error at each horizon on held-out people, told the words and not, same noise for both."""
    dev, c = windows.states.device, model.cfg.context
    rng, out = np.random.default_rng(1), {}
    noise = torch.Generator(dev)
    for b in range(batches):
        s = windows.draw(batch, rng)
        last = s.faces[:, c - 1]
        for name, w in (("told", s.words), ("untold", torch.zeros_like(s.words))):
            told = (w, s.who, s.talk, s.clocks, s.portrait, s.sounds)
            moment = model.read(s.faces[:, :c], *told)[:, -1]
            for h in (h for h in HORIZONS if h <= model.cfg.ahead):
                ahead = torch.full((batch,), h, device=dev)
                noise.manual_seed(1000 * b + h)
                e = [
                    model.loss(s.faces[:, c - 1 + h], last, moment, ahead, noise, s.portrait)
                    .mean()
                    .item()
                    for _ in range(4)
                ]
                out.setdefault(f"{name}_{h}", []).append(np.mean(e))
    return {k: float(np.mean(v)) for k, v in out.items()}


def train(
    data: dict, states: torch.Tensor, mcfg: DirectConfig, cfg: TrainConfig, out: Path,
    on_save=lambda: None, after: DirectFace | None = None,
) -> list[dict]:  # fmt: skip
    """`after` is a trained face to carry on from. It may lack the reading of sounds."""
    began = time.time()
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    rng, dev = np.random.default_rng(cfg.seed), states.device
    data = dict(data)
    data["later"] = sooner(data["soon"], LATER, data["start"], data["length"])
    data["bits"] = torch.as_tensor(data["bits"], device=dev)  # one copy for every `Windows`
    data["clocks"] = clocks(data["now"], data["who"], data["talk"], data["start"], data["length"])
    fit = Windows(data, states, False, mcfg, cfg.hear)
    takes = len(data["bits"]) // len(data["now"])
    held = [Windows(data, states, True, mcfg, cfg.hear, k) for k in range(takes)]
    model = DirectFace(mcfg).to(dev)
    model.loud.fill_(states[1::101].float().square().mean().sqrt())
    if after is not None:
        missing, extra = model.load_state_dict(after.state_dict(), strict=False)
        if extra or any(not k.startswith("say.") for k in missing):
            raise ValueError(f"weights do not line up: {missing} {extra}")
    slow = copy.deepcopy(model).requires_grad_(False)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M weights", flush=True)
    gpu = dev.type == "cuda"
    read, loss_of, paint = model.read, model.loss, model.paint
    if gpu:
        read, loss_of, paint = map(torch.compile, (read, loss_of, paint))
    blocks = [p for part in (model.trunk, model.painter) for p in part.parameters() if p.dim() == 2]
    muon = {id(p) for p in blocks} if cfg.muon else set()
    rest = [p for p in model.parameters() if id(p) not in muon]
    groups = [
        {"params": [p for p in rest if (p.dim() >= 2) == wide], "weight_decay": d}
        for wide, d in ((True, cfg.decay), (False, 0.0))
    ]
    opts = [torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), fused=gpu)]
    if muon:
        opts.append(torch.optim.Muon(blocks, lr=cfg.muon, weight_decay=cfg.decay))
    full = [[g["lr"] for g in o.param_groups] for o in opts]
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=gpu)
    out.mkdir(parents=True, exist_ok=True)
    log, step, c, running = [], 0, mcfg.context, []
    while True:
        done = (time.time() - began) / 60 / cfg.minutes
        if done < 1:
            scale = min(1, (step + 1) / cfg.warmup) * (
                0.02 + 0.98 * (1 + math.cos(math.pi * done)) / 2
            )
            for o, rates in zip(opts, full):
                for g, rate in zip(o.param_groups, rates):
                    g["lr"] = rate * scale
            s = fit.draw(cfg.batch, rng, cfg.candid)
            faces, talk, b = s.faces, s.talk, len(s.faces)
            words = s.words * (torch.rand(b, 1, 1, 1, device=dev) >= cfg.untold)
            hide = torch.rand(b, 1, device=dev) < cfg.untold
            talk = torch.where(hide, UNTOLD, talk)
            ticks = torch.where(hide[..., None], LONGEST + 1, s.clocks)
            portrait = s.portrait * (torch.rand(b, 1, 1, device=dev) >= cfg.unseen)
            mouth = None if s.sounds is None else s.sounds * ~hide[..., None, None]
            rate = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1).clamp(min=0) * cfg.specks
            past = torch.where(torch.rand_like(faces[:, :c]) < rate, -faces[:, :c], faces[:, :c])
            past = smudged(past, cfg.smudges)
            at = torch.randint(0, c, (b, cfg.faces), device=dev)
            ahead = torch.randint(2, mcfg.ahead + 1, at.shape, device=dev)
            ahead = torch.where(torch.rand(at.shape, device=dev) < cfg.near, 1, ahead)
            row = torch.arange(b, device=dev)[:, None]
            if cfg.chains:
                ends = torch.randint(cfg.links, c, (b, cfg.chains), device=dev)
                at = torch.cat([ends, at[:, cfg.chains :]], 1)
                with amp, torch.no_grad():
                    seen = read(past, words, s.who, talk, ticks, portrait, mouth)
                    past = redrawn(paint, past, seen, portrait, ends, cfg.links)
            with amp:
                moment = read(past, words, s.who, talk, ticks, portrait, mouth)[row, at]
                moment = moment.flatten(0, 1)
                face = faces[row, at + ahead].flatten(0, 1)
                last = past[row, at].flatten(0, 1)
                shown = portrait.repeat_interleave(cfg.faces, 0)
                loss = loss_of(face, last, moment, ahead.flatten(), None, shown).mean()
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            step += 1
            keep = min(cfg.average, (step + 1) / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(slow.parameters()), list(model.parameters()), 1 - keep)
            running.append(loss.detach())
        if step % cfg.every == 0 or done >= 1:
            with amp:
                v = validate(slow, held[0], 16, 64)
                for k, one in enumerate(held[1:], 1):
                    v |= {f"take{k}_{n}": x for n, x in validate(slow, one, 8, 64).items()}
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
