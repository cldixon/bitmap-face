"""
Words -> mood -> face.

What someone says hardly predicts their next frame; the last frame does that. It
predicts something slower: how much they smile, or knit their brows, over a few
seconds. So the two are learned apart. A mood is a face's expressive knobs
smoothed over about a second and measured in standard deviations from everyone's
average. The motion model is trained to act out the mood that was recorded, and
the `Reader` here learns to guess that mood from a language model's states for
the words around it. Between them sit seven numbers that can be read, scaled or
set by hand.

A guess from words alone is timid, because most of a mood is not in the words. It
is scaled up before it is acted: see `louder`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from bitmap_face.motion.knobs import FPS, MOVING

MOOD = ("curve", "raise_l", "tilt_l", "lid_bottom", "open_l", "width", "open")
SIGMA = 1.0  # seconds
STRIDE = 5  # the reader runs at 3 steps a second


def smoothed(x: np.ndarray, sigma: float = SIGMA * FPS) -> np.ndarray:
    """Gaussian smoothing down the first axis of (frames, k), edges held."""
    r = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(c, kernel, "valid") for c in padded.T], 1)


def moods(knobs: np.ndarray, start: np.ndarray, length: np.ndarray, fit: np.ndarray):
    """
    (frames, 15) moving knobs, cut in segments -> (frames, 7) moods, and the mean and
    spread they were measured in, taken from the segments where `fit`.
    """
    raw = knobs[:, [MOVING.index(n) for n in MOOD]].astype(np.float32)
    out = np.zeros_like(raw)
    use = np.zeros(len(raw), bool)
    for a, n, f in zip(start, length, fit):
        out[a : a + n] = smoothed(raw[a : a + n])
        use[a : a + n] = f
    center, scale = out[use].mean(0), out[use].std(0)
    return (out - center) / scale, center, scale


@dataclass
class ReaderConfig:
    words: int = 2048  # width of a word's state
    squeeze: int = 64
    width: int = 96
    dropout: float = 0.5
    moods: int = len(MOOD)
    ahead: float = 0.0  # seconds further ahead than `words.LEAD` that `soon` looks


class Reader(nn.Module):
    """States of the words around each moment -> mood. Causal but for `soon`, so it can stream."""

    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        self.cfg = cfg
        # A language model's states are mostly the same at every token: standardise them.
        self.register_buffer("center", torch.zeros(cfg.words))
        self.register_buffer("scale", torch.ones(cfg.words))
        self.squeeze = nn.Linear(cfg.words, cfg.squeeze)
        self.drop = nn.Dropout(cfg.dropout)
        self.rnn = nn.GRU(2 * cfg.squeeze + 5, cfg.width, batch_first=True)
        self.out = nn.Linear(cfg.width, cfg.moods)

    def forward(self, now, soon, who, talk) -> torch.Tensor:
        """(b, t, words) states, zero for no word; (b, t) who and talk -> (b, t, moods)."""

        def one(state):
            there = (state != 0).any(-1, keepdim=True)
            x = (state.float() - self.center) / self.scale
            return self.drop(torch.tanh(self.squeeze(self.drop(x)))) * there

        cues = nn.functional.one_hot(who, 3).float(), nn.functional.one_hot(talk, 2).float()
        h, _ = self.rnn(torch.cat([one(now), one(soon), *cues], -1))
        return self.out(self.drop(h))

    @torch.no_grad()
    def whole(self, basis: dict) -> Reader:
        """The same reader for whole states, if it learned from ones shortened to `basis`."""
        center, scale, turn = (
            torch.as_tensor(basis[k]).float() for k in ("center", "scale", "turn")
        )
        full = Reader(ReaderConfig(**{**asdict(self.cfg), "words": len(center)}))
        rest = {k: v for k, v in self.state_dict().items() if k.split(".")[0] in ("rnn", "out")}
        full.load_state_dict(rest, strict=False)
        full.center.copy_(center)
        full.scale.copy_(scale)
        weight = self.squeeze.weight / self.scale
        full.squeeze.weight.copy_(weight @ turn.T)
        full.squeeze.bias.copy_(self.squeeze.bias - weight @ self.center)
        return full.eval()

    def save(self, path, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple[Reader, dict]:
        d = torch.load(path, map_location=device, weights_only=True)
        m = cls(ReaderConfig(**d["config"])).to(device)
        m.load_state_dict(d["state"])
        return m.eval(), d


def sooner(soon: np.ndarray, ahead: float, start=(0,), length=None) -> np.ndarray:
    """
    The `soon` track of `words.heard`, looking `ahead` seconds further, within each segment.
    A written reply is known before it is spoken, so a face can smile from its first word.
    """
    out = soon.copy()
    for a, n in zip(start, [len(soon)] if length is None else length):
        out[a : a + n] = soon[a + np.minimum(np.arange(n) + round(ahead * FPS), n - 1)]
    return out


def score(guess: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Correlation per mood over all steps of (steps, moods)."""
    g, t = guess - guess.mean(0), true - true.mean(0)
    return (g * t).sum(0) / np.maximum(np.sqrt((g**2).sum(0) * (t**2).sum(0)), 1e-9)


def louder(guess: np.ndarray, spread: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """
    Guesses (..., moods) stretched so that, at gain 1, they vary as much as real moods
    do. `spread` is the standard deviation of the reader's guesses on held-out people.
    """
    return np.clip(gain * guess / spread, -3.5, 3.5)


def frames(steps: np.ndarray, n: int) -> np.ndarray:
    """
    (t, moods) at the reader's pace -> (n, moods), one per face. Smoothed a little, or
    guesses turn faster than recorded moods do and the face flickers after them.
    """
    at = np.arange(n) / STRIDE
    full = np.stack([np.interp(at, np.arange(len(steps)), c) for c in steps.T], 1)
    return smoothed(full, SIGMA / 2 * FPS)


def fit_reader(
    tracks: dict[str, np.ndarray],
    states: torch.Tensor,
    out,
    *,
    hear: str = "own",
    minutes: float = 4.0,
    steps: int = 6000,
    batch: int = 64,
    span: int = 90,
    lr: float = 1e-3,
    seed: int = 0,
    config: ReaderConfig | None = None,
    shares: dict[str, float] | None = None,
) -> dict:
    """
    Learn mood from words. `tracks` has `now`, `soon`, `who`, `talk`, `mood` per frame and
    `start`, `length`, `held` per segment. `hear` is "own", "other" (words borrowed from
    elsewhere at the same times) or "none" (only who is talking when).

    Segments may come with a `kind`, the collection they belong to: held-out people are
    then scored per kind as well. `shares` says how much of the training each kind gets;
    kinds it leaves out, and everything without it, get as much as they have of time.
    """
    import json
    import time

    began = time.time()
    torch.manual_seed(seed)
    dev = states.device
    config = config or ReaderConfig(words=states.shape[1])
    if config.ahead:
        far = sooner(tracks["soon"], config.ahead, tracks["start"], tracks["length"])
        tracks = {**tracks, "soon": far}
    pick = np.random.default_rng(seed)
    cut = {}
    for held in (False, True):  # every segment, thinned to the reader's pace and padded
        which = np.flatnonzero((tracks["held"] == held) & (tracks["length"] >= 20 * STRIDE))
        cut[held] = [
            np.arange(tracks["start"][j], tracks["start"][j] + tracks["length"][j], STRIDE)
            for j in which
        ]
    track = {k: torch.as_tensor(tracks[k], device=dev) for k in ("now", "soon", "who", "talk")}
    true = torch.as_tensor(tracks["mood"].astype(np.float32), device=dev)
    rows = {
        h: torch.as_tensor(
            np.unique(np.r_[0, tracks["now"][np.concatenate(cut[h])]])[1:], device=dev
        )
        for h in cut
    }

    def heard(at, held, g):
        now, soon = track["now"][at].long(), track["soon"][at].long()
        who, talk = track["who"][at].long(), track["talk"][at].long()
        if hear == "none":
            now, soon = now * 0, soon * 0
        if hear == "other":
            r = rows[held]
            near = min(3000, len(r) // 4)
            far = torch.as_tensor(g.integers(near, len(r) - near, len(at)), device=dev)[:, None]

            def moved(x):
                i = torch.searchsorted(r, x).clamp(max=len(r) - 1)
                return torch.where(x > 0, r[(i + far) % len(r)].long(), x)

            now, soon = moved(now), moved(soon)
        return states[now], states[soon], who, talk

    model = Reader(config).to(dev)
    some = states[rows[False][:: max(1, len(rows[False]) // 50000)].long()].float()
    model.center.copy_(some.mean(0))
    model.scale.copy_(some.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    weight = np.array([max(len(c) - span, 1) for c in cut[False]], float)
    weight /= weight.sum()
    kinds = {}
    if "kind" in tracks:
        long = tracks["length"] >= 20 * STRIDE
        kinds = {h: tracks["kind"][(tracks["held"] == h) & long].astype(str) for h in cut}
    if shares:
        fixed = np.isin(kinds[False], list(shares))
        for kind, share in shares.items():
            weight[kinds[False] == kind] *= share / weight[kinds[False] == kind].sum()
        weight[~fixed] *= (1 - sum(shares.values())) / max(weight[~fixed].sum(), 1e-9)
        weight /= weight.sum()

    def guesses():
        model.eval()
        g, t, w = [], [], []
        far = np.random.default_rng(9)
        with torch.no_grad():
            for c in cut[True]:
                at = torch.as_tensor(c, device=dev)[None]
                g.append(model(*heard(at, True, far))[0].cpu().numpy())
                t.append(true[at[0]].cpu().numpy())
                w.append(track["talk"][at[0]].cpu().numpy())
        model.train()
        return np.concatenate(g), np.concatenate(t), np.concatenate(w).astype(bool)

    log, best = [], -1.0
    for step in range(1, steps + 1):
        late = max(step / steps, (time.time() - began) / 60 / minutes)
        for group in opt.param_groups:
            group["lr"] = lr * min(1, step / 200) * max(0.02, 1 - late)
        js = pick.choice(len(weight), batch, p=weight)
        at = np.zeros((batch, span), np.int64)
        real = np.zeros((batch, span), bool)
        for b, j in enumerate(js):
            c = cut[False][j]
            a = pick.integers(0, max(len(c) - span, 0) + 1)
            piece = c[a : a + span]
            at[b] = np.pad(piece, (0, span - len(piece)), mode="edge")
            real[b, : len(piece)] = True
        at, real = torch.as_tensor(at, device=dev), torch.as_tensor(real, device=dev)
        loss = ((model(*heard(at, False, pick)) - true[at]) ** 2).mean(-1)[real].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(steps // 15, 1) == 0 or late >= 1:
            g, t, w = guesses()
            r, talking = score(g, t), score(g[w], t[w])
            of = np.repeat(kinds[True], [len(c) for c in cut[True]]) if kinds else np.array([])
            by_kind = {str(k): score(g[of == k], t[of == k]) for k in np.unique(of)}
            log.append(
                {
                    "step": step,
                    "loss": loss.item(),
                    "mean_r": float(r.mean()),
                    "r": dict(zip(MOOD, r.round(4).tolist())),
                    "r_talking": dict(zip(MOOD, talking.round(4).tolist())),
                    "r_kind": {k: v.round(3).tolist() for k, v in by_kind.items()},
                    "minutes": (time.time() - began) / 60,
                }
            )
            print(hear, json.dumps(log[-1]), flush=True)
            if r.mean() > best:
                best = float(r.mean())
                model.save(out, log=log[-1], spread=g.std(0).tolist(), mean=g.mean(0).tolist())
            if late >= 1:
                break
    return {"best": max(log, key=lambda v: v["mean_r"]), "log": log}


# -- strong feelings, from the emotion head --------------------------------------

#: The recordings are friendly conversations: people in them grin through a complaint.
#: So anger and sadness are set by hand-drawn poses when the emotion head is sure of them.
STRONG = {"anger": ("anger", "disgust"), "sadness": ("sadness", "pained")}
#: The head's probability at which a pose begins to show, and at which it has taken over.
SURE = (0.4, 0.65)
#: How much of a feeling is left a sentence later, if that sentence says nothing either way.
LINGER = 0.7
#: The knobs a feeling sets. The mouth's opening stays with the speech.
POSED = [i for i, n in enumerate(MOOD) if n != "open"]


def pose(label: str, center: np.ndarray, scale: np.ndarray, strength: float = 0.7) -> np.ndarray:
    """
    A teaching label's face as a mood, within what `louder` allows. At full strength it
    is further out than recorded moods go, and the face freezes and flickers.
    """
    from bitmap_face.express.labels import KNOB_NAMES, knobs

    face = dict(zip(KNOB_NAMES, knobs(label, 1.0)))
    names = {"curve": "mouth_curve", "raise_l": "brow_raise_l", "tilt_l": "brow_tilt"}
    names |= {"open_l": "eye_open_l", "width": "mouth_width", "open": "mouth_open"}
    raw = np.array([face[names.get(n, n)] for n in MOOD])
    z = np.clip((raw - center) / scale, -3.5, 3.5)
    eyes = MOOD.index("open_l")
    z[eyes] = max(z[eyes], -1.2)  # any lower for seconds on end and the eyes are drawn shut
    return strength * z


def strong(mixtures: list[np.ndarray]) -> np.ndarray:
    """
    Sentences of one reply, each (tokens, labels) from the emotion head reading it alone
    -> (sentences, 2): how far each gives in to anger and to sadness, 0 to 1.
    """
    from bitmap_face.express.labels import LABELS

    out = np.zeros((len(mixtures), len(STRONG)))
    for i, m in enumerate(mixtures):
        p = np.array([sum(m[-1][LABELS.index(n)] for n in names) for names in STRONG.values()])
        out[i] = np.clip((p - SURE[0]) / (SURE[1] - SURE[0]), 0, 1)
        if i and not out[i].any():
            out[i] = LINGER * out[i - 1]
    return out / np.maximum(out.sum(1, keepdims=True), 1)


def felt(
    mood: np.ndarray, starts: np.ndarray, weights: np.ndarray, poses: np.ndarray, lead: float = 0.4
) -> np.ndarray:
    """
    (frames, moods) from the reader, with the strong feelings laid over it. Sentence i
    begins at `starts[i]` seconds and gives in by `weights[i]` to `poses` (2, moods).
    """
    k = np.searchsorted(starts, np.arange(len(mood)) / FPS + lead, side="right")
    w = smoothed(np.concatenate([np.zeros((1, weights.shape[1])), weights])[k], 0.3 * FPS)
    out = mood.copy()
    out[:, POSED] = (mood * (1 - w.sum(1, keepdims=True)) + w @ poses)[:, POSED]
    return out
