"""
The face head: a few hidden-state layers in, an expression out, one token at a time.

    states (L layers x H)  --standardise, rms norm, layer mix-->  H
                           --linear projection---------->  256
                           --2-layer GRU---------------->  256
                           --three linear heads-------->   label logits (23)
                                                           intensity (0..1)
                                                           cue logits (none + 3)

**Why a GRU and not a small causal transformer.** The host has already done the
reading: by the time a hidden state reaches the head, attention over the whole
context has been paid for. What is left is temporal -- hold a state across a
span, switch when the text turns, count a four-token wink, not flicker -- and
that is what a recurrent cell is. It is also what streaming wants: the state is
two vectors of 256 numbers however long the conversation runs, a step costs the
same at token 10 and token 10,000, and `step` is the same arithmetic as
`forward`, so "streaming equals batch" holds by construction rather than by a
key-value cache that has to be kept in step with a position scheme. A
transformer head would need its own context window beside a model that already
has one.

**The layer mix** is one learned weight per cached layer, softmaxed (the ELMo
scalar mix). Layers are scaled to unit RMS first: a late layer of a real LM can
be an order of magnitude larger than an early one, and without that the mix
would be decided by norm rather than by usefulness.

**Standardising.** A trained model's states are mostly not about the text: in
Qwen3.5-2B a third to a half of a state's energy is the same at every token, and
a few dimensions dwarf the rest. Fed that directly, the head learns to make one
face whatever it reads. So each dimension of each layer is centred and scaled by
its mean and spread over the training tokens (`set_scale`); the two are saved
with the head. A head that is not given them leaves states as they come.

**Budget.** With three layers of a 2,048-wide host the default head is 1.32 M
parameters; `MAX_PARAMS` is 2 M and the constructor refuses to build more. The
projection is where a wide host is paid for (H x 256), so it is on by default;
without it a GRU reading 2,048 numbers directly is over budget on its own.

Outputs become a face through code that already exists: `labels.knobs_from_mixture`
(probabilities, intensity, cue -> 26 knobs), `labels.smooth` (the same causal
slew limit the training tracks use) and the `face32` mapper (knobs -> the
16-number latent the browser decodes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from bitmap_face.express.labels import (
    CUE_NAMES,
    DEFAULT_MAX_STEP,
    LABELS,
    knobs_from_mixture,
    smooth,
)

MAX_PARAMS = 2_000_000
N_LABELS = len(LABELS)
N_CUES = len(CUE_NAMES) + 1  # index 0 is "no cue"

#: The GRU's hidden state, (depth, batch, width). None means "start of text".
State = torch.Tensor | None


@dataclass(frozen=True)
class HeadConfig:
    hidden_size: int  # width of each incoming layer
    n_layers_in: int  # how many layers arrive per token
    proj: int | None = 256  # None: feed the mixed layer straight to the GRU
    width: int = 256
    depth: int = 2
    dropout: float = 0.1
    n_labels: int = N_LABELS
    n_cues: int = N_CUES


@dataclass(frozen=True)
class HeadOutput:
    """Per-token outputs. Leading shape is whatever went in: (B, T), (B,) or ()."""

    label_logits: torch.Tensor  # (..., n_labels)
    intensity: torch.Tensor  # (...,) in 0..1
    cue_logits: torch.Tensor  # (..., n_cues)

    @property
    def mixture(self) -> torch.Tensor:
        return self.label_logits.softmax(-1)

    @property
    def cue(self) -> torch.Tensor:
        return self.cue_logits.softmax(-1)


class FaceHead(nn.Module):
    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mix = nn.Parameter(torch.zeros(cfg.n_layers_in))
        # Measured, not learned: buffers, so they travel in the checkpoint.
        self.center: torch.Tensor
        self.scale: torch.Tensor
        self.register_buffer("center", torch.zeros(cfg.n_layers_in, cfg.hidden_size))
        self.register_buffer("scale", torch.ones(cfg.n_layers_in, cfg.hidden_size))
        d = cfg.hidden_size
        self.proj: nn.Module = nn.Identity()
        if cfg.proj is not None:
            self.proj = nn.Linear(d, cfg.proj)
            d = cfg.proj
        self.drop = nn.Dropout(cfg.dropout)
        self.gru = nn.GRU(
            d,
            cfg.width,
            cfg.depth,
            batch_first=True,
            dropout=cfg.dropout if cfg.depth > 1 else 0.0,
        )
        self.label = nn.Linear(cfg.width, cfg.n_labels)
        self.intensity = nn.Linear(cfg.width, 1)
        self.cue = nn.Linear(cfg.width, cfg.n_cues)
        if self.n_params > MAX_PARAMS:
            raise ValueError(
                f"this head has {self.n_params:,} parameters; the budget is {MAX_PARAMS:,}. "
                "Use a projection or a narrower GRU."
            )

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def layer_weights(self) -> torch.Tensor:
        """The learned mix over incoming layers; sums to 1."""
        return self.mix.detach().softmax(0)

    @torch.no_grad()
    def set_scale(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Standardise incoming states by these (L, H) statistics from now on."""
        self.center.copy_(mean)
        # A dimension that never moves carries nothing; do not divide by its zero.
        self.scale.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    def _mixed(self, states: torch.Tensor) -> torch.Tensor:
        """(..., L, H) -> (..., d): standardised unit-RMS layers, softmax mix, projection."""
        if states.shape[-2:] != (self.cfg.n_layers_in, self.cfg.hidden_size):
            raise ValueError(
                f"expected (..., {self.cfg.n_layers_in}, {self.cfg.hidden_size}) states, "
                f"got {tuple(states.shape)}"
            )
        x = (states.float() - self.center) / self.scale
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        x = (x * self.mix.softmax(0)[:, None]).sum(-2)
        return self.drop(self.proj(x))

    def _heads(self, y: torch.Tensor) -> HeadOutput:
        return HeadOutput(self.label(y), torch.sigmoid(self.intensity(y)).squeeze(-1), self.cue(y))

    def forward(self, states: torch.Tensor, state: State = None) -> tuple[HeadOutput, torch.Tensor]:
        """
        (B, T, L, H) states -> outputs of leading shape (B, T), and the state after T.

        Row t depends on rows <= t only. Right padding is harmless for the same
        reason; mask the padded rows out of whatever is computed from the result.
        """
        y, state = self.gru(self._mixed(states), state)
        return self._heads(y), state

    def step(self, states: torch.Tensor, state: State = None) -> tuple[HeadOutput, torch.Tensor]:
        """
        One token: (B, L, H) or (L, H) states and the state from the previous call.

        Start a text with `state=None`. The outputs equal the matching row of
        `forward` over the whole text (to float rounding).
        """
        single = states.dim() == 2
        x = states[None] if single else states
        if single and state is not None and state.dim() == 2:
            state = state[:, None]
        out, state = self.forward(x[:, None], state)
        out = HeadOutput(out.label_logits[:, 0], out.intensity[:, 0], out.cue_logits[:, 0])
        if single:
            out = HeadOutput(out.label_logits[0], out.intensity[0], out.cue_logits[0])
        return out, state


# -- outputs -> a face ----------------------------------------------------------


@dataclass(frozen=True)
class FaceTrack:
    """A head's outputs for one text as faces, one row per token."""

    mixture: np.ndarray  # (T, n_labels) probabilities over LABELS
    intensity: np.ndarray  # (T,) 0..1
    cue: np.ndarray  # (T,) index into (None,) + CUE_NAMES
    knobs: np.ndarray  # (T, 26) in knob ranges, slew-limited if asked
    latent: np.ndarray  # (T, 16) the wire format


def _numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def raw_knobs(mixture: np.ndarray, intensity: float, cue: int) -> np.ndarray:
    """One token's 26 knobs. The cue is a class: the likeliest one, applied whole."""
    cue_weights = np.zeros(N_CUES)
    cue_weights[cue] = 1.0
    return knobs_from_mixture(
        mixture.tolist(), float(np.clip(intensity, 0.0, 1.0)), cue_weights.tolist()
    )


def latents(knobs: np.ndarray, mapper: Any = None) -> np.ndarray:
    """(T, 26) knobs -> (T, 16) latents through the committed face32 mapper."""
    from bitmap_face.face32 import targets

    mapper = mapper or _mapper()
    with torch.no_grad():
        return mapper(torch.from_numpy(targets.normalise(knobs))).numpy()


_MAPPER: Any = None


def _mapper() -> Any:
    global _MAPPER
    if _MAPPER is None:
        from bitmap_face.face32 import targets

        _MAPPER = targets.load_mapper()
    return _MAPPER


def to_knobs(
    out: HeadOutput, *, max_step: float | None = DEFAULT_MAX_STEP
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One text's outputs as (mixture, intensity, cue index, knobs); no mapper needed."""
    if out.label_logits.dim() != 2:
        raise ValueError("one text at a time: label_logits of shape (T, n_labels)")
    mixture = _numpy(out.mixture).astype(np.float64)
    intensity = _numpy(out.intensity).astype(np.float64)
    cue = _numpy(out.cue_logits).argmax(-1)
    knobs = np.zeros((len(mixture), 26), dtype=np.float32)
    for t in range(len(mixture)):
        knobs[t] = raw_knobs(mixture[t], intensity[t], int(cue[t]))
    if max_step is not None:
        knobs = smooth(knobs, max_step)
    return mixture.astype(np.float32), intensity.astype(np.float32), cue.astype(np.int64), knobs


def to_face(
    out: HeadOutput, *, max_step: float | None = DEFAULT_MAX_STEP, mapper: Any = None
) -> FaceTrack:
    """
    One text's outputs, leading shape (T,), as knobs and latents.

    `max_step` applies `labels.smooth`, the slew limit the training tracks are
    built with, so a face that changes its mind does so over a few tokens
    instead of in one. None turns it off: each row is then exactly what the
    head said.
    """
    mixture, intensity, cue, knobs = to_knobs(out, max_step=max_step)
    return FaceTrack(mixture, intensity, cue, knobs, latents(knobs, mapper))


class FaceStream:
    """
    The head as it runs beside a generating model: push one token's hidden
    states, get that token's face back.

        stream = FaceStream(head)
        for each new token:
            knobs, latent = stream.push(states_for_that_token)   # (L, H)

    It carries the GRU state and the previous knobs (for the slew limit), and
    its rows equal `to_face(head(...))` over the same text.
    """

    def __init__(
        self, head: FaceHead, *, max_step: float | None = DEFAULT_MAX_STEP, mapper: Any = None
    ) -> None:
        self.head = head.eval()
        self.max_step = max_step
        self.mapper = mapper
        self.reset()

    def reset(self) -> None:
        self._state: State = None
        self._knobs: np.ndarray | None = None
        self.output: HeadOutput | None = None  # the last token's raw outputs

    @torch.no_grad()
    def push(self, states: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        out, self._state = self.head.step(states, self._state)
        self.output = out
        knobs = raw_knobs(
            _numpy(out.mixture).astype(np.float64),
            float(out.intensity),
            int(out.cue_logits.argmax()),
        )
        if self.max_step is not None and self._knobs is not None:
            knobs = smooth(np.stack([self._knobs, knobs]), self.max_step)[1]
        self._knobs = knobs
        return knobs, latents(knobs[None], self.mapper)[0]


# -- checkpoints ------------------------------------------------------------------


def save_head(head: FaceHead, path: Path, meta: dict | None = None) -> None:
    """Weights, config, and `meta`: which host and layers the head was trained to read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(head.cfg), "state_dict": head.state_dict(), "meta": meta or {}}, path
    )


def load_head(path: Path) -> tuple[FaceHead, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head = FaceHead(HeadConfig(**ckpt["config"]))
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head, ckpt["meta"]
