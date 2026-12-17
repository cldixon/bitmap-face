"""
A static page of what the autoencoder learned.

    python -m bitmap_face.face32.preview              # -> data/face32/preview.html

Everything on the page is decoded by the trained model in Python and embedded
as hex rows, so the page needs no model, no server and no network: open the
file. Sections:

    playback       a scripted performance through the latent, with blinks,
                   beside the 16 numbers that drive it -- what a face head on a
                   language model would emit, token by token
    interpolation  straight lines in latent space between named expressions
    vocabulary     every keyframe, original or decoded, wrong pixels marked
    axes           each latent dimension swept on its own from neutral
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bitmap_face.bitmap import hex_from_bits
from bitmap_face.face32 import LATENT
from bitmap_face.face32.autoencoder import FaceVAE, load
from bitmap_face.face32.emotions import BY_NAME, EMOTIONS, INTENSITIES
from bitmap_face.face32.parts import NEUTRAL, render
from bitmap_face.face32.vocab import ROOT, keyframes

DATA = ROOT / "data" / "face32"
TEMPLATE = Path(__file__).with_name("preview.html")

PAIRS = [
    ("neutral", "happy"),
    ("happy", "laughing"),
    ("sad", "crying"),
    ("surprised", "afraid"),
    ("angry", "sad"),
    ("thinking", "happy"),
    ("sleepy", "excited"),
    ("skeptical", "smug"),
    ("worried", "content"),
]

#: (expression, intensity, frames held). Transitions take TWEEN frames.
SCRIPT = [
    ("neutral", 0.0, 14),
    ("thinking", 0.8, 16),
    ("confused", 0.7, 12),
    ("surprised", 1.0, 10),
    ("happy", 1.0, 14),
    ("laughing", 1.0, 12),
    ("content", 0.8, 12),
    ("neutral", 0.0, 8),
    ("skeptical", 0.8, 12),
    ("smug", 1.0, 12),
    ("worried", 0.8, 12),
    ("sad", 1.0, 14),
    ("crying", 0.9, 14),
    ("pained", 0.6, 8),
    ("angry", 0.8, 12),
    ("furious", 1.0, 10),
    ("determined", 0.8, 12),
    ("bored", 0.9, 14),
    ("sleepy", 1.0, 14),
    ("excited", 1.0, 12),
    ("wink", 1.0, 10),
    ("embarrassed", 1.0, 12),
    ("adoring", 1.0, 12),
    ("neutral", 0.0, 8),
]
TWEEN = 6
FPS = 12


def hexrows(bits) -> list[str]:
    return hex_from_bits(np.asarray(bits).tolist())


def params_for(name: str, intensity: float):
    return NEUTRAL if name == "neutral" else BY_NAME[name].at(intensity)


@torch.no_grad()
def latent_of(model: FaceVAE, faces: list[np.ndarray]) -> torch.Tensor:
    mu, _ = model.encode(torch.from_numpy(np.stack(faces)))
    return mu


@torch.no_grad()
def decode(model: FaceVAE, z: torch.Tensor) -> list[list[str]]:
    return [hexrows(b) for b in model.decode(z).numpy()]


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


@torch.no_grad()
def playback(model: FaceVAE) -> list[dict]:
    """The script as frames: eased latent transitions, a blink part way through each hold."""
    anchors, blinks = [], []
    for name, k, _ in SCRIPT:
        p = params_for(name, k)
        anchors.append(render(p))
        # A blink only where the eyes are open to begin with.
        blinks.append(render(p.with_(eye_open_l=0.0, eye_open_r=0.0, closed_curve=-0.2)))
    za, zb = latent_of(model, anchors), latent_of(model, blinks)
    frames: list[tuple[torch.Tensor, str]] = []
    for i, (name, k, hold) in enumerate(SCRIPT):
        if i:
            for s in range(1, TWEEN + 1):
                t = ease(s / TWEEN)
                frames.append((za[i - 1] + (za[i] - za[i - 1]) * t, name))
        eyes_open = min(params_for(name, k).eye_open_l, params_for(name, k).eye_open_r) > 0.3
        for h in range(hold):
            z = za[i]
            if eyes_open and hold >= 10 and h in (hold // 2, hold // 2 + 1):
                z = zb[i] if h == hold // 2 else za[i] + (zb[i] - za[i]) * 0.5
            frames.append((z, name))
    zs = torch.stack([z for z, _ in frames])
    faces = decode(model, zs)
    return [
        {"hex": f, "z": [round(float(v), 2) for v in z], "label": label}
        for f, (z, label) in zip(faces, frames)
    ]


@torch.no_grad()
def build(model_path: Path = DATA / "autoencoder.pt") -> dict:
    model = load(model_path)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    keys = keyframes()
    mus = latent_of(model, [f.bits for f in keys])
    decoded = decode(model, mus)

    vocab = []
    for f, d in zip(keys, decoded):
        vocab.append({"label": f.label, "k": f.intensity, "orig": hexrows(f.bits), "dec": d})

    index = {(f.label, f.intensity): i for i, f in enumerate(keys)}
    interps = []
    for a, b in PAIRS:
        za = mus[index[(a, 0.0 if a == "neutral" else 1.0)]]
        zb = mus[index[(b, 1.0)]]
        ts = torch.linspace(0, 1, 9).unsqueeze(1)
        interps.append({"a": a, "b": b, "frames": decode(model, za + (zb - za) * ts)})

    spread = mus.std(0)
    z0 = mus[0]
    axes = []
    for d in range(LATENT):
        steps = torch.linspace(-2.5, 2.5, 7)
        zs = z0.repeat(7, 1)
        zs[:, d] = z0[d] + steps * spread[d]
        axes.append({"dim": d, "spread": round(float(spread[d]), 3), "frames": decode(model, zs)})

    return {
        "metrics": ckpt["metrics"],
        "emotions": [{"name": e.name, "family": e.family, "desc": e.description} for e in EMOTIONS],
        "intensities": list(INTENSITIES),
        "vocab": vocab,
        "interps": interps,
        "axes": axes,
        "play": playback(model),
        "fps": FPS,
    }


def write(out: Path = DATA / "preview.html") -> Path:
    data = build()
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    out.write_text(html)
    return out


if __name__ == "__main__":
    path = write()
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")
