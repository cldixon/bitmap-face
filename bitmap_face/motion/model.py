"""
Recent faces -> the next face, all written as codes.

Two small transformers. The first reads one vector per past frame (the sum of
that frame's code embeddings) and is causal in time. The second writes the next
frame's codes one after another, each seeing the ones before it, so the parts of
a face agree with each other: two eyes that were sampled apart would not blink
together.

`talk` says whether the person is speaking during the frame being predicted: 0
no, 1 yes, 2 not told. It is dropped at random in training, so the model also
works untold.

`mood` says how expressive the face should be around that frame, in seven numbers
(see `mood.py`). It is recorded in training and read from words later. Its layer
starts at zero, so a model given moods for the first time moves as it did before.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

QUIET, TALKING, UNTOLD = 0, 1, 2


@dataclass
class MotionConfig:
    slots: int = 15  # codes in a face
    codes: int = 256  # values each code can take
    context: int = 120  # frames of the past, eight seconds at 15 fps
    width: int = 320
    layers: int = 6
    heads: int = 5
    code_width: int = 192
    code_layers: int = 2
    code_heads: int = 4
    dropout: float = 0.1
    #: Slots that say who this is (head, wear, extra), not what they are doing. They are
    #: copied from the last face: a character never seen in training must not melt.
    held: tuple[int, ...] = (0, 1, 11, 12, 13, 14)
    moods: int = 0  # numbers in a mood; 0 for a model that takes none


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, w // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, w)))
        return x + self.drop(self.mlp(self.n2(x)))


class MotionModel(nn.Module):
    def __init__(self, cfg: MotionConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("offset", torch.arange(cfg.slots) * cfg.codes, persistent=False)
        self.frame_in = nn.Embedding(cfg.slots * cfg.codes, cfg.width)
        self.talk = nn.Embedding(3, cfg.width)
        self.when = nn.Embedding(cfg.context, cfg.width)
        self.time = nn.ModuleList(
            Block(cfg.width, cfg.heads, cfg.dropout) for _ in range(cfg.layers)
        )
        self.time_norm = nn.LayerNorm(cfg.width)
        self.to_code = nn.Linear(cfg.width, cfg.code_width)
        self.code_in = nn.Embedding(cfg.slots * cfg.codes, cfg.code_width)
        self.which = nn.Embedding(cfg.slots, cfg.code_width)
        self.within = nn.ModuleList(
            Block(cfg.code_width, cfg.code_heads, cfg.dropout) for _ in range(cfg.code_layers)
        )
        self.code_norm = nn.LayerNorm(cfg.code_width)
        self.heads = nn.Parameter(torch.zeros(cfg.slots, cfg.codes, cfg.code_width))
        self.bias = nn.Parameter(torch.zeros(cfg.slots, cfg.codes))
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)
        self.mood_in = None
        if cfg.moods:
            self.mood_in = nn.Linear(cfg.moods, cfg.width)
            nn.init.zeros_(self.mood_in.weight)
            nn.init.zeros_(self.mood_in.bias)

    def read(self, past, talk, mood=None) -> torch.Tensor:
        """(b, t, slots) codes and (b, t) talk-while-predicted -> (b, t, code_width).

        `mood` is (b, t, moods), a frame of NaN where it is not told.
        """
        t = past.shape[1]
        x = self.frame_in(past + self.offset).sum(2) + self.talk(talk)
        x = x + self.when.weight[:t]
        if mood is not None:
            told = ~mood.isnan().any(-1, keepdim=True)
            x = x + self.mood_in(mood.nan_to_num()) * told
        for block in self.time:
            x = block(x)
        return self.to_code(self.time_norm(x))

    def _codes(self, state: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """(n, w) state and the first j codes (n, j) -> logits for codes 0..j."""
        j = known.shape[1]
        x = state[:, None] + self.which.weight[: j + 1]
        if j:
            x = x + F.pad(self.code_in(known + self.offset[:j]), (0, 0, 1, 0))
        for block in self.within:
            x = block(x)
        x = self.code_norm(x)
        return torch.einsum("nsw,scw->nsc", x, self.heads[: j + 1]) + self.bias[: j + 1]

    @property
    def moving(self) -> list[int]:
        return [s for s in range(self.cfg.slots) if s not in self.cfg.held]

    def forward(self, past, talk, target, mood=None):
        """Logits (b*t, slots, codes) for `target` (b, t, slots), the frame after each past one."""
        state = self.read(past, talk, mood).flatten(0, 1)
        return self._codes(state, target.flatten(0, 1)[:, :-1])

    @torch.no_grad()
    def step(self, past, talk, temperature=1.0, generator=None, mood=None) -> torch.Tensor:
        """Sample the next frame's codes (b, slots)."""
        c = self.cfg.context
        mood = None if mood is None else mood[:, -c:]
        state = self.read(past[:, -c:], talk[:, -c:], mood)[:, -1]
        known = past[:, 0, :0]
        for slot in range(self.cfg.slots):
            if slot in self.cfg.held:
                known = torch.cat([known, past[:, -1:, slot]], 1)
                continue
            logits = self._codes(state, known)[:, -1].float()
            if temperature <= 0:
                pick = logits.argmax(-1, keepdim=True)
            else:
                pick = torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)
            known = torch.cat([known, pick], 1)
        return known

    @torch.no_grad()
    def roll(self, start, talk, temperature=1.0, generator=None, mood=None) -> torch.Tensor:
        """
        Continue `start` (b, s, slots). `talk` (b, s + n) and `mood`
        (b, s + n, moods) are per displayed frame; returns the n new frames.
        """
        self.eval()
        seq = start
        s = start.shape[1]
        for i in range(talk.shape[1] - s):
            ahead = talk[:, 1 : s + i + 1]
            feel = None if mood is None else mood[:, 1 : s + i + 1]
            new = self.step(seq, ahead, temperature, generator, feel)
            seq = torch.cat([seq, new[:, None]], 1)
        return seq[:, s:]

    def save(self, path, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple[MotionModel, dict]:
        d = torch.load(path, map_location=device, weights_only=True)
        m = cls(MotionConfig(**d["config"])).to(device)
        m.load_state_dict(d["state"])
        return m.eval(), d
