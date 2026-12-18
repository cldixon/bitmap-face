"""
Targets: from "what the face should express" to the 16 numbers that draw it.

A face head on a language model will not predict latents directly. It will
predict an expression *mixture* and an intensity -- "mostly thinking, a little
worried, at 0.6" -- because that is something text can be labelled with. The
mixing has to happen somewhere, and the latent is the wrong place for it: on the
committed checkpoint the latent midpoint between neutral and an anchor decodes
to a face about 23 pixels from the true half-intensity one. Knob space is the
right place, since that is where intensity was defined as a straight line.

So the path is

    weights, intensity  --knobs_for-->  FaceParams (26 knobs)
                        --mapper---->   latent (16 numbers, the wire format)
                        --decoder--->   32 x 32 bits

`latent_for` is the slow, exact way to get a latent (render the knobs, encode
the picture). The mapper is a small MLP that gets there without drawing
anything, so it can run per token on the server or per frame in a browser. It
is not a linear map because the renderer is not: a linear fit of latent on
knobs has R^2 0.76, mostly from the knobs that switch a feature on at 0.5.

The picture changes in steps as a knob moves -- a stroke snaps to the next
pixel row, teeth appear at 0.5 -- so the function being learned is full of
small cliffs. The mapper's input is therefore each knob plus a few sines and
cosines of it (the usual Fourier-feature trick), which lets a small network
place those cliffs; without them the same network is about a pixel worse.

Training has two phases. First the mapper is taught to land where the encoder
lands (distillation proper: cheap, no decoder in the loop). Then it is tuned
through the frozen decoder to draw the right picture, which is what is actually
wanted and lets it choose, among latents that draw the same face, ones it can
reach smoothly.

    python -m bitmap_face.face32.targets            # train, a few minutes on 4 cores
    python -m bitmap_face.face32.targets --eval     # re-measure the checkpoint
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bitmap_face.face32 import LATENT
from bitmap_face.face32.autoencoder import FaceVAE, load
from bitmap_face.face32.emotions import BY_NAME, EMOTIONS
from bitmap_face.face32.parts import NAMES as PARAM_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED, FaceParams, clip, render
from bitmap_face.face32.vocab import ROOT

DATA = ROOT / "data" / "face32"
AUTOENCODER_PATH = DATA / "autoencoder.pt"
MAPPER_PATH = DATA / "mapper.pt"
MAPPER_METRICS_PATH = DATA / "mapper_metrics.json"

#: Everything a mixture can name: neutral, then the emotions in declaration order.
EXPRESSIONS: tuple[str, ...] = ("neutral",) + tuple(e.name for e in EMOTIONS)

N_KNOBS = len(PARAM_NAMES)
_SIGNED = np.array([n in SIGNED for n in PARAM_NAMES])


# -- knob space ---------------------------------------------------------------


def anchor(name: str) -> FaceParams:
    """The knobs of a named expression at full intensity. Neutral is its own anchor."""
    if name == "neutral":
        return NEUTRAL
    try:
        return BY_NAME[name].anchor
    except KeyError:
        raise KeyError(f"unknown expression {name!r}; known: {', '.join(EXPRESSIONS)}") from None


def _exact(p: FaceParams) -> np.ndarray:
    """A knob vector at full precision (`FaceParams.vector` is float32, for the model)."""
    return np.array([getattr(p, n) for n in PARAM_NAMES], dtype=np.float64)


def knobs_for(
    weights: Mapping[str, float],
    intensity: float = 1.0,
    gaze: tuple[float, float] | None = None,
) -> FaceParams:
    """
    Blend named expressions in knob space.

    `weights` is a mixture: only the proportions matter, so {"happy": 2, "sad": 1}
    and {"happy": 0.5, "sad": 0.25} are the same face. The blend is the weighted
    mean of the anchors; `intensity` is then how far along the line from neutral
    to that blend the face sits (0 is neutral, 1 is the blend, slightly more is
    allowed and clipped knob by knob). An empty or all-zero mixture is neutral.

    `gaze` is (x, y) in -1..1 and overrides wherever the expression was looking,
    because where a face looks is usually about the conversation, not the mood.
    """
    total = 0.0
    blend = np.zeros(N_KNOBS, dtype=np.float64)
    for name, w in weights.items():
        w = float(w)
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"weight for {name!r} must be a finite number >= 0, got {w}")
        if w == 0:
            continue
        blend += w * _exact(anchor(name))
        total += w
    base = _exact(NEUTRAL)
    target = blend / total if total > 0 else base
    p = FaceParams.from_vector(base + (target - base) * float(intensity))
    if gaze is not None:
        p = p.with_(gaze_x=float(gaze[0]), gaze_y=float(gaze[1]))
    return clip(p)


def normalise(v: np.ndarray) -> np.ndarray:
    """Knob vectors (..., 26) in their natural ranges -> 0..1, the mapper's input."""
    v = np.asarray(v, dtype=np.float32)
    return np.where(_SIGNED, (v + 1) / 2, v).astype(np.float32)


# -- the exact path: render, then encode ---------------------------------------


@lru_cache(maxsize=2)
def autoencoder(path: Path = AUTOENCODER_PATH) -> FaceVAE:
    return load(path)


@torch.no_grad()
def encode_bits(bits: np.ndarray, model: FaceVAE | None = None) -> np.ndarray:
    """(N, 32, 32) bits -> (N, 16) latents (the encoder's mean)."""
    model = model or autoencoder()
    mu, _ = model.encode(torch.from_numpy(np.asarray(bits, dtype=np.uint8)))
    return mu.numpy()


def latent_for(params: FaceParams, model: FaceVAE | None = None) -> np.ndarray:
    """The latent of a face, the slow way: draw it, then encode the drawing."""
    return encode_bits(render(params)[None], model)[0]


# -- the fast path: a small MLP -------------------------------------------------


class Mapper(nn.Module):
    """
    26 knobs (scaled to 0..1) -> 16-number latent.

    The input is widened before the first layer to

        [x,  x >= 0.5,  sin(pi x), cos(pi x), sin(2 pi x), cos(2 pi x), ...]

    with one sin/cos pair per octave. The second block is there because eight of
    the knobs are switches that flip at exactly 0.5 (teeth, tears, a two-pixel
    brow...), and half intensity of an anchor at 1.0 lands exactly on that line:
    a smooth network cannot know which side of a cliff a point on its edge
    belongs to, so it is told. web/face32/decoder.js builds the same vector in
    the same order.
    """

    def __init__(
        self, hidden: int = 256, depth: int = 3, octaves: int = 3, steps: bool = True
    ) -> None:
        super().__init__()
        self.hidden, self.depth, self.octaves, self.steps = hidden, depth, octaves, steps
        layers: list[nn.Module] = []
        d = N_KNOBS * (1 + int(steps) + 2 * octaves)
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, LATENT))
        self.net = nn.Sequential(*layers)

    def features(self, knobs01: torch.Tensor) -> torch.Tensor:
        parts = [knobs01]
        if self.steps:
            parts.append((knobs01 >= 0.5).to(knobs01.dtype))
        for k in range(self.octaves):
            a = knobs01 * (math.pi * 2**k)
            parts += [torch.sin(a), torch.cos(a)]
        return torch.cat(parts, dim=-1)

    def forward(self, knobs01: torch.Tensor) -> torch.Tensor:
        return self.net(self.features(knobs01))

    @torch.no_grad()
    def latent(self, params: FaceParams) -> np.ndarray:
        """One face's latent, without drawing it."""
        x = torch.from_numpy(normalise(clip(params).vector()))[None]
        return self(x)[0].numpy()


def save_mapper(model: Mapper, path: Path = MAPPER_PATH, metrics: dict | None = None) -> None:
    torch.save(
        {
            "config": {
                "hidden": model.hidden,
                "depth": model.depth,
                "octaves": model.octaves,
                "steps": model.steps,
            },
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        path,
    )


def load_mapper(path: Path = MAPPER_PATH) -> Mapper:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Mapper(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# -- what the mapper is trained and measured on ---------------------------------


def sample_knobs(rng: np.random.Generator) -> FaceParams:
    """
    One random face the runtime could be asked for.

    Mostly mixtures -- one to three expressions, any proportions, any intensity
    -- because that is what a face head will emit. On top of that, the things a
    player does to a face on its own: glances, blinks, and small wobbles of every
    knob.

    Knobs drawn uniformly at random, with no expression behind them, are left
    out on purpose. The autoencoder never saw such faces and cannot draw them
    from any latent (about 52 wrong pixels even through its own encoder), so
    there is nothing there for a mapper to learn. `uniform_knobs` exists to keep
    that number measurable.
    """
    k = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
    names = rng.choice(len(EXPRESSIONS), size=k, replace=False)
    w = rng.dirichlet(np.ones(k))
    weights = {EXPRESSIONS[i]: float(x) for i, x in zip(names, w)}
    gaze = None
    if rng.random() < 0.35:
        gaze = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)))
    p = knobs_for(weights, float(rng.uniform(0.0, 1.1)), gaze)
    if rng.random() < 0.5:
        v = p.vector() + rng.normal(0, 0.05, size=N_KNOBS).astype(np.float32)
        p = FaceParams.from_vector(v)
    if rng.random() < 0.1:  # mid-blink, anywhere from half shut to shut
        shut = float(rng.uniform(0, 0.4))
        p = p.with_(
            eye_open_l=min(p.eye_open_l, shut),
            eye_open_r=min(p.eye_open_r, shut),
            closed_curve=float(rng.choice([p.closed_curve, -0.2])),
        )
    return clip(p)


def uniform_knobs(rng: np.random.Generator) -> FaceParams:
    """Every knob uniform over its range: far outside what the autoencoder was trained on."""
    return clip(FaceParams.from_vector(rng.uniform(np.where(_SIGNED, -1.0, 0.0), 1.0)))


def knob_set(n: int, seed: int, sampler=sample_knobs) -> dict[str, np.ndarray]:
    """n sampled faces: knobs scaled to 0..1 (n, 26) and their true bitmaps (n, 32, 32)."""
    rng = np.random.default_rng(seed)
    faces = [sampler(rng) for _ in range(n)]
    return {
        "knobs": np.stack([normalise(p.vector()) for p in faces]),
        "bits": np.stack([render(p) for p in faces]).astype(np.uint8),
    }


#: Seeds are disjoint by construction: training uses SEED, the held-out set SEED + 1000.
HELD_OUT_SEED_OFFSET = 1000
HELD_OUT_N = 2000


def held_out(seed: int = 0, n: int = HELD_OUT_N) -> dict[str, np.ndarray]:
    return knob_set(n, seed + HELD_OUT_SEED_OFFSET)


@torch.no_grad()
def evaluate(mapper: Mapper, data: dict[str, np.ndarray], vae: FaceVAE | None = None) -> dict:
    """
    Wrong pixels per face for knobs -> mapper -> decoder against the true render,
    beside the same number for render -> encoder -> decoder. The second is the
    floor the autoencoder sets: the mapper cannot be blamed for pixels the
    decoder cannot draw from any latent the encoder would give it.
    """
    vae = vae or autoencoder()
    mapper.eval()
    x = torch.from_numpy(data["bits"])
    z = mapper(torch.from_numpy(data["knobs"]))
    mu, _ = vae.encode(x)
    errs = (vae.decode(z) != x).sum((1, 2)).float()
    floor = (vae.decode(mu) != x).sum((1, 2)).float()
    return {
        "n": len(x),
        "pixel_errors": errs.mean().item(),
        "median": errs.median().item(),
        "p95": errs.quantile(0.95).item(),
        "exact": (errs == 0).float().mean().item(),
        "encoder_pixel_errors": floor.mean().item(),
        "latent_rmse": (z - mu).pow(2).mean().sqrt().item(),
    }


def _say(line: str) -> None:
    print(line, flush=True)  # progress should show up when the output is a file, too


def train(
    n: int = 80_000,
    distill_epochs: int = 60,
    tune_epochs: int = 3,
    batch: int = 256,
    lr: float = 2e-3,
    tune_lr: float = 5e-4,
    hidden: int = 256,
    depth: int = 3,
    octaves: int = 3,
    anchor_weight: float = 20.0,
    seed: int = 0,
    threads: int | None = None,
    log=_say,
) -> tuple[Mapper, dict]:
    """
    Distil render + encode into the mapper, in two phases.

    distill   loss = |mapper(knobs) - encoder(bits)|^2
    tune      loss = BCE(decoder(mapper(knobs)), bits) + anchor_weight * the distill loss

    The autoencoder is frozen throughout; only the mapper learns. The second
    phase is where the minutes go (every step runs the decoder forward and back),
    so it is kept short; the anchor term stops it wandering off into latents the
    decoder happens to draw correctly but that sit far from the encoder's.
    """
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    t0 = time.time()
    vae = autoencoder()
    for p in vae.parameters():
        p.requires_grad_(False)
    data = knob_set(n, seed)
    held = held_out(seed)
    knobs = torch.from_numpy(data["knobs"])
    bits = torch.from_numpy(data["bits"])
    with torch.no_grad():
        target = torch.cat([vae.encode(bits[i : i + 4096])[0] for i in range(0, n, 4096)])
    log(f"rendered and encoded {n:,} faces in {time.time() - t0:.1f}s")

    mapper = Mapper(hidden, depth, octaves)
    steps = math.ceil(n / batch)
    history = []

    def phase(name: str, epochs: int, max_lr: float, through_decoder: bool) -> None:
        if epochs <= 0:
            return
        opt = torch.optim.AdamW(mapper.parameters(), lr=max_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps * epochs)
        for epoch in range(epochs):
            mapper.train()
            perm = torch.randperm(n)
            agg = {"recon": 0.0, "distill": 0.0}
            for k in range(steps):
                idx = perm[k * batch : (k + 1) * batch]
                z = mapper(knobs[idx])
                dist = F.mse_loss(z, target[idx], reduction="none").sum(1).mean()
                loss = dist
                if through_decoder:
                    recon = F.binary_cross_entropy_with_logits(
                        vae.decode_logits(z), bits[idx].float(), reduction="none"
                    )
                    recon = recon.sum((1, 2)).mean()
                    loss = recon + anchor_weight * dist
                    agg["recon"] += recon.item() / steps
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                agg["distill"] += dist.item() / steps
            if not through_decoder and (epoch + 1) % 10 and epoch + 1 != epochs:
                continue  # evaluating every cheap epoch would cost more than the epochs
            ev = evaluate(mapper, held, vae)
            history.append(
                {
                    "phase": name,
                    "epoch": epoch + 1,
                    **{k: round(v, 3) for k, v in agg.items() if v},
                    "held_pixel_errors": round(ev["pixel_errors"], 3),
                }
            )
            log(
                f"{name:8s} epoch {epoch + 1:3d}  distill {agg['distill']:.4f}  "
                + (f"recon {agg['recon']:6.2f}  " if through_decoder else "")
                + f"held {ev['pixel_errors']:.2f}px (encoder {ev['encoder_pixel_errors']:.2f}px)  "
                f"[{time.time() - t0:.0f}s]"
            )

    phase("distill", distill_epochs, lr, through_decoder=False)
    phase("tune", tune_epochs, tune_lr, through_decoder=True)

    mapper.eval()
    outside = knob_set(500, seed + HELD_OUT_SEED_OFFSET + 1, sampler=uniform_knobs)
    metrics = {
        "train_faces": n,
        "parameters": sum(p.numel() for p in mapper.parameters()),
        "seconds": round(time.time() - t0, 1),
        "held_out": evaluate(mapper, held, vae),
        "keyframes": evaluate(mapper, keyframe_set(), vae),
        "uniform_knobs": evaluate(mapper, outside, vae),
        "args": {
            "n": n,
            "distill_epochs": distill_epochs,
            "tune_epochs": tune_epochs,
            "batch": batch,
            "lr": lr,
            "tune_lr": tune_lr,
            "hidden": hidden,
            "depth": depth,
            "octaves": octaves,
            "anchor_weight": anchor_weight,
            "seed": seed,
        },
        "history": history,
    }
    return mapper, metrics


def keyframe_set() -> dict[str, np.ndarray]:
    """The 93 vocabulary keyframes in the same form as `knob_set`."""
    from bitmap_face.face32.vocab import keyframes

    faces = keyframes()
    return {
        "knobs": np.stack([normalise(f.params.vector()) for f in faces]),
        "bits": np.stack([f.bits for f in faces]).astype(np.uint8),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=80_000, help="training faces")
    ap.add_argument("--distill-epochs", type=int, default=60)
    ap.add_argument("--tune-epochs", type=int, default=3, help="epochs through the decoder")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tune-lr", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--octaves", type=int, default=3, help="sin/cos pairs per knob")
    ap.add_argument("--anchor-weight", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None, help="torch threads (default: torch's)")
    ap.add_argument("--eval", action="store_true", help="measure the saved mapper, train nothing")
    args = ap.parse_args()

    if args.eval:
        mapper = load_mapper()
        print(
            json.dumps(
                {
                    "held_out": evaluate(mapper, held_out(args.seed)),
                    "keyframes": evaluate(mapper, keyframe_set()),
                },
                indent=2,
            )
        )
        return
    kw = {k: v for k, v in vars(args).items() if k != "eval"}
    mapper, metrics = train(**kw)
    save_mapper(mapper, metrics={k: v for k, v in metrics.items() if k != "history"})
    MAPPER_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("history", "args")}, indent=2))


if __name__ == "__main__":
    main()
