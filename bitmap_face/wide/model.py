"""
The face tokenizer: 32 x 32 bits <-> fifteen codes of 256.

    encoder  picture -> 60 numbers in -1..1
    codes    each run of four numbers is rounded to a 4 x 4 x 4 x 4 grid: one of 256
    decoder  60 numbers -> picture

Fifteen is measured, not chosen. In a short fit, squeezing `space`'s knobs through n codes and
drawing them back with the true renderer leaves about 176 wrong pixels with four
codes, 114 with eight and 26 with fifteen, before any decoder is involved.

The decoder does not paint the face in one go. It first unpacks each group's codes
into a longer description, then draws eleven layers, each on its own small sheet --
the head, one eye, the mouth, a symbol -- decides where on the canvas each sheet
goes, and lays them down in order. A plain network has to learn every mouth again at
every position a head can put it, and on this space it stays a blur: told the exact
knobs of a face, an MLP needed fifteen times as many examples to get as close. What
the sheets hold is learned; only their sizes, order, and which groups they listen to
are given.

The rounding is finite scalar quantization (Mentzer et al., 2023) rather than a
learned codebook. Both give a language model 256 choices per slot. The
difference is that these choices have neighbours: one step along a grid axis is
a small change to the face, and the space between two codes is real, so a player
can glide from one token's face to the next one's. A learned codebook is a list,
and there is nothing between two entries of a list.

Each code belongs to one group of `space.GROUPS`: three for the eyes and
two for each other group. A layer listens to its own group's codes
and to the head's and the pose's. The encoder is not told which code is which:
training asks for pictures with some codes taken from another face (`lesson_loss`),
and those only come out right if a mouth is kept in the mouth's codes.

The encoder works in two steps for the same reason. It first describes the picture --
how open the eyes are, which hat -- and a small `Reader` turns the description into
codes, group by group. Codes are packed tight, so a picture-to-codes network that
is nearly right in every number still names a different face; a description that is
nearly right settles on the right step.

Training goes in the order that lets each piece lean on a finished one. Reader and
unpacker agree on codes that keep a description, which takes no pictures at all; the
decoder learns to draw from them; the encoder learns to describe; then the decoder is
tuned on the encoder's own codes. Tuning the encoder through the codes as well does
harm: the gradient through all that rounding is a guess, and it undid the describing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bitmap_face.face32 import SIZE
from bitmap_face.wide.space import (
    CHOICE_GROUP,
    CHOICES,
    GROUPS,
    HIGH,
    KNOB_GROUP,
    KNOBS,
    LOW,
    STEPS,
)

LEVELS = 4
PAPER = -6.0  # what the canvas holds before anything is drawn: surely off
DIMS = 4  # numbers per code; LEVELS ** DIMS = 256 choices
CODES_PER_GROUP = {"head": 2, "pose": 2, "eyes": 3, "brows": 2, "mouth": 2, "wear": 2, "extra": 2}


@dataclass(frozen=True)
class Layer:
    name: str
    group: str  # whose codes it listens to, beside the head's and the pose's
    height: int
    width: int
    spill: int  # how far the sheet may hang over the edge of the canvas


#: Bottom to top, the order `space.render` draws in.
LAYERS = (
    Layer("head", "head", 32, 32, 4),
    Layer("hat", "wear", 32, 32, 8),
    Layer("nose", "head", 9, 9, 2),
    Layer("eye_l", "eyes", 14, 14, 4),
    Layer("eye_r", "eyes", 14, 14, 4),
    Layer("brow_l", "brows", 12, 14, 4),
    Layer("brow_r", "brows", 12, 14, 4),
    Layer("glasses", "wear", 14, 32, 4),
    Layer("mouth", "mouth", 18, 24, 4),
    Layer("marks", "extra", 20, 32, 4),
    Layer("symbol", "extra", 32, 32, 4),
)


@dataclass
class Config:
    slots: tuple[int, ...] = tuple(
        GROUPS.index(g) for g, n in CODES_PER_GROUP.items() for _ in range(n)
    )  # the group each code belongs to, in the order of GROUPS
    width: int = 160  # of each layer's network
    hidden: int = 192
    enc_width: int = 768
    enc_hidden: int = 1024

    @property
    def codes(self) -> int:
        return len(self.slots)

    @property
    def latent(self) -> int:
        return self.codes * DIMS


def quantize(z: torch.Tensor) -> torch.Tensor:
    """Snap to the nearest grid point; gradients pass straight through."""
    q = torch.round((z + 1) / 2 * (LEVELS - 1)) / (LEVELS - 1) * 2 - 1
    return z + (q - z).detach()


def to_ids(z: torch.Tensor) -> torch.Tensor:
    """(..., latent) numbers -> (..., codes) ids in 0..255."""
    d = torch.round((z + 1) / 2 * (LEVELS - 1)).long().unflatten(-1, (-1, DIMS))
    return (d * torch.tensor([LEVELS**i for i in range(DIMS)], device=d.device)).sum(-1)


def from_ids(ids: torch.Tensor) -> torch.Tensor:
    """(..., codes) ids -> (..., latent) numbers on the grid."""
    d = torch.stack([ids // LEVELS**i % LEVELS for i in range(DIMS)], -1).flatten(-2)
    return d.float() / (LEVELS - 1) * 2 - 1


class Residual(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.gelu(self.up(self.norm(x))))


def mlp(n_in: int, n_out: int, width: int, hidden: int, depth: int) -> nn.Sequential:
    blocks = [Residual(width, hidden) for _ in range(depth)]
    return nn.Sequential(
        nn.Linear(n_in, width), *blocks, nn.LayerNorm(width), nn.Linear(width, n_out)
    )


def describe(knobs: torch.Tensor, choices: torch.Tensor) -> torch.Tensor:
    """A face as drawn: its knobs, snapped and scaled to -1..1, then its choices, one-hot."""
    low, high = torch.from_numpy(LOW), torch.from_numpy(HIGH)
    steps = torch.from_numpy(STEPS) - 1
    knobs = torch.floor((knobs - low) / (high - low) * steps + 0.5) / steps * 2 - 1
    hot = [F.one_hot(choices[:, i].long(), len(c[2])) for i, c in enumerate(CHOICES)]
    return torch.cat([knobs, *hot], 1).float()


def settle(scores: torch.Tensor) -> torch.Tensor:
    """Knobs to their nearest step and choices to their best option; gradients pass through."""
    knobs, *choices = scores.split([len(KNOBS), *CHOICE_SIZES], 1)
    steps = torch.from_numpy(STEPS).to(scores.device) - 1
    sure = [torch.floor((knobs.clamp(-1, 1) + 1) / 2 * steps + 0.5) / steps * 2 - 1]
    soft = [knobs]
    for c in choices:
        soft.append(c.softmax(1))
        sure.append(F.one_hot(c.argmax(1), c.shape[1]).to(c.dtype))
    z = torch.cat(soft, 1)
    return z + (torch.cat(sure, 1) - z).detach()


def _described() -> torch.Tensor:
    """The group each number of a description is about."""
    groups = [KNOB_GROUP, *(np.full(len(c[2]), g) for c, g in zip(CHOICES, CHOICE_GROUP))]
    return torch.from_numpy(np.concatenate(groups))


DESCRIBED = _described()
CHOICE_SIZES = [len(c[2]) for c in CHOICES]


class Unpacker(nn.Module):
    """Codes -> a description, each group's part from that group's codes alone."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.nets = nn.ModuleList(
            mlp(cfg.slots.count(g) * DIMS, int((DESCRIBED == g).sum()), 256, 384, 2)
            for g in range(len(GROUPS))
        )
        self.sizes = [cfg.slots.count(g) * DIMS for g in range(len(GROUPS))]
        order = torch.cat(
            [torch.flatten(torch.nonzero(DESCRIBED == g)) for g in range(len(GROUPS))]
        )
        self.register_buffer("back", torch.argsort(order), persistent=False)

    def scores(self, z: torch.Tensor) -> torch.Tensor:
        """Knobs, then a score for every option of every choice, in `describe`'s order."""
        parts = [net(p) for net, p in zip(self.nets, z.split(self.sizes, 1))]
        return torch.cat(parts, 1)[:, self.back].float()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        knobs, *choices = self.scores(z).split([len(KNOBS), *CHOICE_SIZES], 1)
        return torch.cat([knobs, *(c.softmax(1) for c in choices)], 1)


class Decoder(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.unpack = Unpacker(cfg)
        self.sheets = nn.ModuleList()
        self.spots: list[tuple[int, int]] = []  # choices of row and column for each layer
        for i, layer in enumerate(LAYERS):
            groups = [GROUPS.index(g) for g in {layer.group, "head", "pose"}]
            heard = torch.flatten(torch.nonzero(torch.isin(DESCRIBED, torch.tensor(groups))))
            self.register_buffer(f"heard{i}", heard, persistent=False)
            area = layer.height * layer.width
            net = mlp(len(heard), 2 * area, cfg.width, cfg.hidden, 2)
            nn.init.normal_(net[-1].weight, std=0.02)
            nn.init.constant_(net[-1].bias[area:], -2.0)  # sheets start out mostly clear
            self.sheets.append(net)
            self.spots.append(
                (
                    SIZE - layer.height + 2 * layer.spill + 1,
                    SIZE - layer.width + 2 * layer.spill + 1,
                )
            )
            for axis, length in (("y", layer.height), ("x", layer.width)):
                # Canvas line c shows sheet line s when the sheet sits at spot c - s + spill.
                spot = torch.arange(SIZE)[:, None] - torch.arange(length)[None] + layer.spill
                n = SIZE - length + 2 * layer.spill + 1
                spot[(spot < 0) | (spot >= n)] = n  # nowhere: see the zero added in `_slide`
                self.register_buffer(f"{axis}{i}", spot, persistent=False)
        self.place = mlp(len(DESCRIBED), sum(a + b for a, b in self.spots), 256, 384, 2)
        nn.init.normal_(self.place[-1].weight, std=0.02)

    @staticmethod
    def _slide(scores: torch.Tensor, spot: torch.Tensor) -> torch.Tensor:
        """(B, spots) scores -> (B, canvas, sheet) weights that move a sheet along one axis."""
        return F.pad(scores.softmax(1), (0, 1))[:, spot]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        about = self.unpack(z)
        places = self.place(about).float()
        canvas = z.new_full((len(z), SIZE, SIZE), PAPER, dtype=torch.float32)
        at = 0
        for i, (layer, (rows, cols)) in enumerate(zip(LAYERS, self.spots)):
            sheet = self.sheets[i](about[:, getattr(self, f"heard{i}")]).float()
            ink, cover = sheet.view(-1, 2, layer.height, layer.width).unbind(1)
            cover = torch.sigmoid(cover)
            ys = self._slide(places[:, at : at + rows], getattr(self, f"y{i}"))
            xs = self._slide(places[:, at + rows : at + rows + cols], getattr(self, f"x{i}")).mT
            at += rows + cols
            canvas = canvas * (1 - ys @ cover @ xs) + ys @ (ink * cover) @ xs
        return canvas


class Reader(nn.Module):
    """A description -> codes, each group's codes from that group's part alone."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.told = [torch.flatten(torch.nonzero(DESCRIBED == g)) for g in range(len(GROUPS))]
        self.nets = nn.ModuleList(
            mlp(len(t), cfg.slots.count(g) * DIMS, 256, 384, 2) for g, t in enumerate(self.told)
        )
        # Keeps every number spread over its range. Without it the codes pile up at the
        # ends of the grid within a few hundred steps, and some slots only ever say one thing.
        self.spread = nn.BatchNorm1d(cfg.latent, affine=False)

    def forward(self, about: torch.Tensor) -> torch.Tensor:
        z = torch.cat([net(about[:, i]) for net, i in zip(self.nets, self.told)], 1)
        return torch.tanh(self.spread(z.float()))


class FaceTokenizer(nn.Module):
    def __init__(self, cfg: Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.enc = mlp(SIZE * SIZE, len(DESCRIBED), cfg.enc_width, cfg.enc_hidden, 3)
        self.dec = Decoder(cfg)
        self.reader = Reader(cfg)

    def look(self, bits: torch.Tensor) -> torch.Tensor:
        """(B, 32, 32) in {0, 1} -> knobs and a score for every option, in `describe`'s order."""
        return self.enc(bits.flatten(1).float() * 2 - 1).float()

    def encode(self, bits: torch.Tensor) -> torch.Tensor:
        """(B, 32, 32) in {0, 1} -> (B, latent) in -1..1, before rounding."""
        return self.reader(settle(self.look(bits)))

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        """(B, latent) -> (B, 32, 32); a pixel is on where its value is above 0."""
        return self.dec(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (self.decode_logits(z) > 0).to(torch.uint8)

    def tokenize(self, bits: torch.Tensor) -> torch.Tensor:
        return to_ids(self.encode(bits))

    def detokenize(self, ids: torch.Tensor) -> torch.Tensor:
        return self.decode(from_ids(ids))

    def take(self, a: torch.Tensor, b: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        """a's numbers, with the codes of the marked (B, 7) groups taken from b."""
        slots = torch.tensor(self.cfg.slots).repeat_interleave(DIMS)
        return torch.where(groups[:, slots], b, a)


def both_described(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([describe(batch[f"knobs_{x}"], batch[f"choices_{x}"]) for x in "ab"])


def description_loss(said: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    sizes = [len(KNOBS), *CHOICE_SIZES]
    knobs, *choices = said.split(sizes, 1)
    true_knobs, *true_choices = true.split(sizes, 1)
    loss = F.smooth_l1_loss(knobs, true_knobs, beta=0.1) * 2 * len(KNOBS)
    return loss + sum(F.cross_entropy(c, o.argmax(1)) for c, o in zip(choices, true_choices))


def naming_loss(model: FaceTokenizer, about: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    What a description loses on its way through the codes and back. No pictures involved.

    The second half asks the same of the numbers part way between two faces' codes. That
    is what makes near faces get near codes, so that gliding from one to the other passes
    through the faces between them and not through strangers.
    """
    q = quantize(model.reader(about))
    (qa, qb), (a, b), t = q.chunk(2), about.chunk(2), t[:, None]
    middle = a + (b - a) * t
    middle[:, len(KNOBS) :] = torch.where(t < 0.5, a, b)[:, len(KNOBS) :]
    said = model.dec.unpack.scores(torch.cat([q, qa + (qb - qa) * t]))
    return description_loss(said, torch.cat([about, middle]))


def lesson_loss(
    model: FaceTokenizer, batch: dict[str, torch.Tensor], quantized: bool = True, told: bool = False
) -> dict[str, torch.Tensor]:
    """
    Four pictures from two sets of codes, each with a known right answer.

        same     each face through its own codes
        mixed    a's codes with some groups' codes from b: the face with those parts swapped
        between  the numbers part way from a's codes to b's: the face part way between

    The codes come from the pictures, or from the reader if `told`.
    """
    a, b = batch["a"], batch["b"]
    if told:
        z = model.reader(both_described(batch))
    else:
        z = model.encode(torch.cat([a, b]))
    q = quantize(z) if quantized else z
    qa, qb = q.chunk(2)
    between = qa + (qb - qa) * batch["t"][:, None]
    logits = model.decode_logits(torch.cat([q, between, model.take(qa, qb, batch["groups"])]))
    each = F.binary_cross_entropy_with_logits(
        logits, torch.cat([a, b, batch["between"], batch["mixed"]]).float(), reduction="none"
    ).sum((1, 2))
    return {"loss": each.sum() / len(a), "z": z}


def looking_loss(model: FaceTokenizer, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """How well the encoder describes a face from its picture alone."""
    said = model.look(torch.cat([batch["a"], batch["b"]]))
    return description_loss(said, both_described(batch))


def save(model: FaceTokenizer, path, metrics: dict | None = None) -> None:
    torch.save(
        {"config": asdict(model.cfg), "state_dict": model.state_dict(), "metrics": metrics or {}},
        path,
    )


def load(path) -> FaceTokenizer:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = FaceTokenizer(Config(**{**cfg, "slots": tuple(cfg["slots"])}))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
