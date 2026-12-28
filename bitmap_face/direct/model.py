"""
Recent faces and a language model's states -> the next face, pixel by pixel.

Two networks trained as one. The `trunk` runs once per frame and is causal in time. It
sees each past face as its 1,024 pixels, the states of the words around the moment, and
who is talking. The `painter` starts from noise and cleans up the whole grid in a few
passes, told what the trunk makes of the moment and shown the last face. The pixels are
settled together, so they agree on one face.

Nothing in here knows what an eye is. The words come in three ways, as in
`motion.words`: the word being said now, the one 1.5 seconds later and the one 4.5
seconds later. Words are dropped from some windows in training, so in use their pull can
be turned up (`guide`): the painter's answer with them, pushed away from its answer
without them.

The painter is also asked for faces further ahead than the next one. The next face is
nearly all in the last one. What someone is saying shows over seconds, and without this
the trunk has little reason to listen.

From Dot 2 on, three things more, each switched on in the config. A `portrait` is one
picture of the character: the painter sees it beside the last face, so an eye that has been
shut for a while, or a pair of glasses, is drawn back as it was, and any picture can be asked
to act. `clocks` say how long ago this word and this turn began and how soon the next do, so
the mouth need not guess. `turning` positions in time are relative, so a face can start from
a single picture as well as from eight seconds of past.

Settling a face well takes about 64 passes, too slow to keep up live. `quick.py` teaches a
copy of the painter to make the same journey in a few long strides, `guide` included.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

PATCH, SIDE = 4, 8
QUIET, TALKING, UNTOLD = 0, 1, 2
WORDS = 3  # now, soon, later
CLOCKS = 4  # frames since this word began, until their next, until and since their turn changes
SOUNDS = 8  # what the mouth does for a sound, seven kinds, and being inside a word: sounds.py
LONGEST = 23  # frames that a clock counts to; the value after it stands for not told


@dataclass
class DirectConfig:
    context: int = 120  # frames of the past, eight seconds
    states: int = 512  # width of a word's state
    width: int = 384
    layers: int = 6
    heads: int = 6
    paint_width: int = 256
    paint_layers: int = 6
    paint_heads: int = 4
    ahead: int = 60  # furthest frame ahead that the painter is asked for
    noise: float = 2.0  # spread of the noise a face starts from; pixels are -1 and 1
    portrait: bool = False  # shown a picture of the character
    clocks: bool = False  # told the timing of words and turns
    turning: bool = False  # positions in time by rotation, not learned one by one
    sounds: int = 0  # frames from the next on whose sounds it reads; 0 for a face told none
    strides: int = 0  # passes that a quick painter was taught to draw in; 0 for one that was not


def cut(x: torch.Tensor) -> torch.Tensor:
    """(n, 32, 32) -> (n, 64, 16) patches."""
    return x.view(-1, SIDE, PATCH, SIDE, PATCH).transpose(2, 3).reshape(-1, SIDE**2, PATCH**2)


def join(p: torch.Tensor) -> torch.Tensor:
    return p.view(-1, SIDE, SIDE, PATCH, PATCH).transpose(2, 3).reshape(-1, 32, 32)


def waves(x: torch.Tensor, width: int, most: float) -> torch.Tensor:
    f = torch.exp(torch.linspace(0, math.log(most), width // 2, device=x.device))
    return torch.cat([(x[:, None] * f).sin(), (x[:, None] * f).cos()], 1)


def turned(x: torch.Tensor) -> torch.Tensor:
    """Rotate (b, heads, t, w) by its place in time, so attention sees only how far apart."""
    t, half = x.shape[2], x.shape[3] // 2
    speed = 1000.0 ** (-torch.arange(half, device=x.device) / half)
    angle = torch.arange(t, device=x.device)[:, None] * speed
    a, b = x[..., :half], x[..., half:]
    sin, cos = angle.sin().to(x.dtype), angle.cos().to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, causal: bool, turning: bool = False):
        super().__init__()
        self.heads, self.causal, self.turning = heads, causal, turning
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, w // self.heads).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.turning:
            q, k = turned(q), turned(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out(a.transpose(1, 2).reshape(b, t, w))


def feed(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class TimeBlock(nn.Module):
    def __init__(self, width: int, heads: int, turning: bool = False):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attend, self.mlp = Attention(width, heads, True, turning), feed(width)

    def forward(self, x):
        x = x + self.attend(self.n1(x))
        return x + self.mlp(self.n2(x))


class PaintBlock(nn.Module):
    """Attention among the patches, scaled and shifted by what the moment calls for."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(width, elementwise_affine=False)
        self.n2 = nn.LayerNorm(width, elementwise_affine=False)
        self.attend, self.mlp = Attention(width, heads, False), feed(width)
        self.turn = nn.Linear(width, 6 * width)

    def forward(self, x, told):
        s1, m1, g1, s2, m2, g2 = self.turn(told)[:, None].chunk(6, -1)
        x = x + g1 * self.attend(self.n1(x) * (1 + m1) + s1)
        return x + g2 * self.mlp(self.n2(x) * (1 + m2) + s2)


class DirectFace(nn.Module):
    def __init__(self, cfg: DirectConfig):
        super().__init__()
        self.cfg = cfg
        w, p = cfg.width, cfg.paint_width
        self.register_buffer("loud", torch.ones(()))  # the usual size of a number in a state
        self.see = nn.Sequential(nn.Linear(1024, w), nn.GELU(), nn.Linear(w, w))
        self.hear = nn.ModuleList(nn.Linear(cfg.states, w) for _ in range(WORDS))
        self.talk, self.who = nn.Embedding(3, w), nn.Embedding(3, w)
        if not cfg.turning:
            self.when = nn.Embedding(cfg.context, w)
        if cfg.clocks:
            self.clock = nn.Embedding(CLOCKS * (LONGEST + 2), w)
        if cfg.sounds:  # starts at nothing, so a trained face can be given it
            self.say = nn.Linear(cfg.sounds * SOUNDS, w, bias=False)
        if cfg.portrait:
            self.know = nn.Sequential(nn.Linear(1024, w), nn.GELU(), nn.Linear(w, w))
            self.model_patch = nn.Linear(PATCH**2, p)
            self.model_where = nn.Parameter(torch.randn(SIDE**2, p) * 0.02)
        self.trunk = nn.ModuleList(TimeBlock(w, cfg.heads, cfg.turning) for _ in range(cfg.layers))
        self.settle = nn.LayerNorm(w)
        self.brief = nn.Linear(w, p)
        self.patch = nn.Linear(2 * PATCH**2, p)  # the noisy patch beside the last face's
        self.where = nn.Parameter(torch.randn(SIDE**2, p) * 0.02)
        self.level = nn.Sequential(nn.Linear(p, p), nn.SiLU(), nn.Linear(p, p))
        self.far = nn.Embedding(cfg.ahead + 1, p)
        self.painter = nn.ModuleList(
            PaintBlock(p, cfg.paint_heads) for _ in range(cfg.paint_layers)
        )
        self.last = nn.LayerNorm(p, elementwise_affine=False)
        self.last_turn = nn.Linear(p, 2 * p)
        self.ink = nn.Linear(p, PATCH**2)
        if cfg.strides:  # how far the words move this moment, times how much more to follow them
            self.lean = nn.Sequential(nn.Linear(w, p), nn.SiLU(), nn.Linear(p, p))
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for m in [
            *(b.turn for b in self.painter), self.last_turn, self.ink,
            *([self.lean[2]] if cfg.strides else []), *([self.say] if cfg.sounds else []),
        ]:  # fmt: skip
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def read(
        self, past, words, who, talk, clocks=None, portrait=None, sounds=None
    ) -> torch.Tensor:  # fmt: skip
        """
        `past` (b, t, 32, 32) faces in -1 (white) .. 1 (black). For the frame after each:
        `words` (b, t, 3, states), all zero where there is no word or none is told, and
        `who` and `talk` (b, t), and `clocks` (b, t, 4), None if not told. `portrait` is
        (b, 32, 32), all zero for none. `sounds` (b, t, cfg.sounds, SOUNDS), 0 to 1, are those of
        that frame and the next few; None if not told. -> (b, t, width)
        """
        x = self.see(past.flatten(2)) + self.talk(talk) + self.who(who)
        for i, one in enumerate(self.hear):
            state = words[:, :, i]
            x = x + one(state / self.loud) * (state != 0).any(-1, keepdim=True)
        if not self.cfg.turning:
            x = x + self.when.weight[-x.shape[1] :]
        if self.cfg.clocks:
            if clocks is None:
                clocks = torch.full((*talk.shape, CLOCKS), LONGEST + 1, device=x.device)
            row = torch.arange(CLOCKS, device=x.device) * (LONGEST + 2)
            x = x + self.clock(clocks + row).sum(2)
        if self.cfg.sounds and sounds is not None:
            x = x + self.say(sounds.flatten(2))
        if self.cfg.portrait:
            if portrait is None:
                portrait = torch.zeros_like(past[:, 0])
            x = x + self.know(portrait.flatten(1))[:, None]
        for block in self.trunk:
            x = block(x)
        return self.settle(x)

    def paint(self, noisy, t, last, moment, ahead, lean=None, portrait=None) -> torch.Tensor:
        """
        (n, 32, 32) part face, part noise, with share `t` (n,) of face; the `last` face; the
        trunk's (n, width); how many frames `ahead` -> its guess at the clean face.
        A quick painter also takes `lean` (n, width), and aims for the end of its stride.
        """
        told = self.brief(moment) + self.level(waves(t * 100, self.cfg.paint_width, 100.0))
        told = told + self.far(ahead)
        if self.cfg.strides:
            told = told + self.lean(torch.zeros_like(moment) if lean is None else lean)
        told = F.silu(told)
        x = self.patch(torch.cat([cut(noisy), cut(last)], -1)) + self.where
        if self.cfg.portrait:  # its patches sit beside the drawing's, to be looked at
            shown = torch.zeros_like(last) if portrait is None else portrait
            x = torch.cat([x, self.model_patch(cut(shown)) + self.model_where], 1)
        for block in self.painter:
            x = block(x, told)
        x = x[:, : SIDE**2]
        shift, scale = self.last_turn(told)[:, None].chunk(2, -1)
        # What it draws is a change to the last face.
        return join(self.ink(self.last(x) * (1 + scale) + shift)) + last

    def loss(self, face, last, moment, ahead, generator=None, portrait=None) -> torch.Tensor:
        """(n,) errors, on the scale of the step from noise to face."""
        t = torch.sigmoid(torch.randn(len(face), device=face.device, generator=generator) - 0.8)
        mix = t[:, None, None]
        noise = self.cfg.noise * torch.randn(face.shape, device=face.device, generator=generator)
        noisy = mix * face + (1 - mix) * noise
        guess = self.paint(noisy, t, last, moment, ahead, None, portrait).float()
        return ((guess - face) ** 2).mean((1, 2)) / (1 - t).clamp(min=0.1) ** 2

    @torch.no_grad()
    def draw(
        self, last, moment, untold=None, guide=1.0, passes=8, bend=1.0, generator=None,
        portrait=None, stranger=None, hold=1.0,
    ):  # fmt: skip
        """(n, width) moments -> (n, 32, 32) of -1 and 1. `untold` is the moment without words. A
        `bend` above 1 spends more of the passes on the early ones, where the face is decided.
        `stranger` is the moment without the portrait; `hold` above 1 keeps closer to it.
        A quick painter follows `guide` within its one pass, and always draws in its strides.
        """
        lean, quick = None, self.cfg.strides
        if quick:
            passes, bend = quick, 1.0
            if untold is not None:
                lean, untold = (moment - untold) * (guide - 1), None
        n, dev = len(last), last.device
        ahead = torch.ones(n, dtype=torch.long, device=dev)
        x = self.cfg.noise * torch.randn(last.shape, device=dev, generator=generator)
        at = [(i / passes) ** bend for i in range(passes + 1)]
        for now, after in pairwise(at):
            t = torch.full((n,), now, device=dev)
            clean = self.paint(x, t, last, moment, ahead, lean, portrait).float()
            if untold is not None and guide != 1:
                plain = self.paint(x, t, last, untold, ahead, None, portrait).float()
                clean = plain + guide * (clean - plain)
            if stranger is not None and hold != 1:
                loose = self.paint(x, t, last, stranger, ahead, None, None).float()
                clean = clean + (hold - 1) * (clean - loose)
            x = x + (clean - x) * (after - now) / (1 - now)
        return torch.where(x > 0, 1.0, -1.0)

    @torch.no_grad()
    def roll(
        self, start, words, who, talk, guide=1.0, passes=8, bend=1.0, generator=None,
        clocks=None, portrait=None, hold=1.0, sounds=None,
    ):  # fmt: skip
        """
        Continue `start` (b, s, 32, 32) by n faces. `words` (b, s + n, 3, states), `who`
        and `talk` (b, s + n), `clocks` and `sounds`, are per displayed frame. -> (b, n, 32, 32) of -1 and 1.
        """
        self.eval()
        seq, s, c = start, start.shape[1], self.cfg.context
        for i in range(talk.shape[1] - s):
            a, b = max(0, s + i - c), s + i
            seen = seq[:, a:b]
            said, whose, speaks = (x[:, a + 1 : b + 1] for x in (words, who, talk))
            ticks, mouth = (None if x is None else x[:, a + 1 : b + 1] for x in (clocks, sounds))
            if guide == 1:
                moment = self.read(seen, said, whose, speaks, ticks, portrait, mouth)[:, -1]
                plain = None
            else:  # with the words and without, side by side
                seen, whose, speaks = (torch.cat([x, x]) for x in (seen, whose, speaks))
                said = torch.cat([said, torch.zeros_like(said)])
                ticks, shown, mouth = (
                    None if x is None else torch.cat([x, x]) for x in (ticks, portrait, mouth)
                )
                both = self.read(seen, said, whose, speaks, ticks, shown, mouth)[:, -1]
                moment, plain = both.chunk(2)
            stranger = None
            if hold != 1:
                now = (x[:, a + 1 : b + 1] for x in (words, who, talk))
                tick, mouth = (None if x is None else x[:, a + 1 : b + 1] for x in (clocks, sounds))
                stranger = self.read(seq[:, a:b], *now, tick, None, mouth)[:, -1]
            new = self.draw(
                seq[:, -1], moment, plain, guide, passes, bend, generator, portrait, stranger, hold
            )
            seq = torch.cat([seq, new[:, None]], 1)
        return seq[:, s:]

    @torch.no_grad()
    def whole(self, basis: dict) -> DirectFace:
        """The same face for whole states, if it learned from ones shortened to `basis`."""
        center, scale, turn = (
            torch.as_tensor(basis[k]).float() for k in ("center", "scale", "turn")
        )
        full = DirectFace(replace(self.cfg, states=len(center)))
        full.load_state_dict(
            {k: v for k, v in self.state_dict().items() if not k.startswith("hear.")}, strict=False
        )
        full.loud.fill_(1)
        for short, one in zip(self.hear, full.hear):
            one.weight.copy_((short.weight / self.loud) @ turn.T / scale)
            one.bias.copy_(short.bias - one.weight @ center)
        return full.eval()

    def save(self, path, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple[DirectFace, dict]:
        d = torch.load(path, map_location=device, weights_only=True)
        m = cls(DirectConfig(**d["config"])).to(device)
        m.load_state_dict(d["state"])
        return m.eval(), d
