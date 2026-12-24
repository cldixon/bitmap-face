"""
A tokenizer that only ever sees pictures: 32x32 bits -> a few codes -> 32x32 bits.

Nothing here knows what a mouth is. A small transformer reads the picture in 4x4
patches and writes `codes` numbers-in-a-box (finite scalar quantisation: a few
values, each rounded to a few levels); another draws the picture back from them.

With `grid`, code i belongs to a place in a 4x4 grid; without it, the codes are a
plain list and each may describe anything anywhere.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PATCH, SIDE = 4, 8  # 8x8 patches of 4x4 pixels


@dataclass(frozen=True)
class Config:
    codes: int = 32
    grid: bool = False
    levels: tuple[int, ...] = (4, 4, 4, 4)  # 256 per code, one byte
    width: int = 320
    depth: int = 6
    heads: int = 5

    @property
    def vocab(self) -> int:
        return math.prod(self.levels)

    @property
    def bits(self) -> float:
        return self.codes * math.log2(self.vocab)


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x: Tensor) -> Tensor:
        b, n, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, w // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.out(a.transpose(1, 2).reshape(b, n, w))
        return x + self.mlp(self.n2(x))


def _places(side: int, width: int) -> Tensor:
    """Fixed 2-D sine positions, in units of the picture, so any grid size lines up."""
    at = (torch.arange(side) + 0.5) / side
    f = torch.exp(torch.linspace(0, math.log(32), width // 4)) * math.pi
    one = torch.cat([(at[:, None] * f).sin(), (at[:, None] * f).cos()], 1)
    y = one[:, None].expand(side, side, -1)
    x = one[None].expand(side, side, -1)
    return torch.cat([y, x], 2).reshape(side * side, -1)


class PictureTokenizer(nn.Module):
    def __init__(self, cfg: Config = Config()) -> None:
        super().__init__()
        self.cfg = cfg
        w, d = cfg.width, len(cfg.levels)
        self.register_buffer("levels", torch.tensor(cfg.levels, dtype=torch.float32))
        self.register_buffer("patch_at", _places(SIDE, w), persistent=False)
        if cfg.grid:
            per = cfg.codes // 16
            at = _places(4, w).repeat_interleave(per, 0)
        else:
            at = torch.zeros(cfg.codes, w)
        self.register_buffer("code_at", at, persistent=False)
        self.ask, self.tell = (nn.Parameter(torch.randn(cfg.codes, w) * 0.5) for _ in range(2))
        self.blank = nn.Parameter(torch.randn(1, w) * 0.1)
        self.look = nn.Linear(PATCH * PATCH, w)
        self.reader = nn.Sequential(*[Block(w, cfg.heads) for _ in range(cfg.depth)])
        self.writer = nn.Sequential(*[Block(w, cfg.heads) for _ in range(cfg.depth)])
        self.squeeze = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, d))
        # Keeps every value spread over its levels instead of piling up at the ends.
        self.spread = nn.BatchNorm1d(cfg.codes * d, affine=False)
        self.widen = nn.Linear(d, w)
        self.draw = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, PATCH * PATCH))

    def encode(self, x: Tensor) -> Tensor:
        """(B, 32, 32) bits -> (B, codes, dims) in (-1, 1), before rounding."""
        b = len(x)
        p = x.float().view(b, SIDE, PATCH, SIDE, PATCH).transpose(2, 3).reshape(b, SIDE * SIDE, -1)
        h = self.look(p * 2 - 1) + self.patch_at
        ask = (self.ask + self.code_at).expand(b, -1, -1)
        h = self.reader(torch.cat([ask, h], 1))[:, : self.cfg.codes]
        z = self.squeeze(h).float()
        return torch.tanh(self.spread(z.flatten(1)).view_as(z) * 0.9)

    def round(self, z: Tensor) -> Tensor:
        """To the nearest level, passing gradients straight through."""
        n = self.levels - 1
        q = torch.round((z + 1) / 2 * n) / n * 2 - 1
        return z + (q - z).detach()

    def logits(self, z: Tensor) -> Tensor:
        b = len(z)
        told = self.widen(z) + self.tell + self.code_at
        h = torch.cat([told, (self.blank + self.patch_at).expand(b, -1, -1)], 1)
        out = self.draw(self.writer(h)[:, self.cfg.codes :]).float()
        return out.view(b, SIDE, SIDE, PATCH, PATCH).transpose(2, 3).reshape(b, 32, 32)

    # -- for use ---------------------------------------------------------------

    @torch.no_grad()
    def tokenize(self, x: Tensor) -> Tensor:
        """(B, 32, 32) -> (B, codes) whole numbers below `cfg.vocab`."""
        return self.ids(self.encode(x))

    def ids(self, z: Tensor) -> Tensor:
        n = self.levels - 1
        d = torch.round((z + 1) / 2 * n).long()
        out = torch.zeros_like(d[..., 0])
        for i, k in enumerate(self.cfg.levels):
            out = out * k + d[..., i]
        return out

    def values(self, ids: Tensor) -> Tensor:
        d = []
        for k in reversed(self.cfg.levels):
            d.append(ids % k / (k - 1) * 2 - 1)
            ids = ids // k
        return torch.stack(d[::-1], -1).float()

    @torch.no_grad()
    def detokenize(self, ids: Tensor) -> Tensor:
        return (self.logits(self.values(ids)) > 0).to(torch.uint8)

    @torch.no_grad()
    def rebuild(self, x: Tensor) -> Tensor:
        return (self.logits(self.round(self.encode(x))) > 0).to(torch.uint8)


@torch.no_grad()
def steady_ids(model: PictureTokenizer, z: Tensor, slack: float = 0.2) -> Tensor:
    """
    (frames, codes, dims) unrounded -> (frames, codes) ids that do not chatter.

    A code moves only once one of its values is `slack` of a level past the point where
    rounding alone would have moved it.
    """
    n = model.levels - 1
    u = (z + 1) / 2 * n
    held = torch.round(u[0])
    out = [held]
    for t in range(1, len(u)):
        far = ((u[t] - held).abs() > 0.5 + slack).any(-1, keepdim=True)
        held = torch.where(far, torch.round(u[t]), held)
        out.append(held)
    return model.ids(torch.stack(out) / n * 2 - 1)


def save(model: PictureTokenizer, path: Path, **extra) -> None:
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"config": asdict(model.cfg), "state": state, **extra}, path)


def load(path: Path) -> PictureTokenizer:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = {**ckpt["config"], "levels": tuple(ckpt["config"]["levels"])}
    model = PictureTokenizer(Config(**cfg))
    model.load_state_dict(ckpt["state"])
    return model.float().eval()
