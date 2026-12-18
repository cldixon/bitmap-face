"""
Everything a browser needs to draw the face, as two files.

    python -m bitmap_face.face32.export_web

    data/face32/decoder.bin    the decoder's weights, float16, little-endian
    data/face32/decoder.json   where each tensor sits in the .bin, the mapper,
                               the latent->knobs readout, and every named
                               expression as a knob vector and a latent
    data/face32/decoder_fixture.json
                               latents and the bitmaps Python decodes them to,
                               so the JS decoder can be held to the same pixels

Only the decoder half of the autoencoder is exported: the encoder never runs in
the browser. The tensors are re-laid-out here, once, so the JS side can stay a
handful of flat loops:

    linear   weights as [in][out]            (PyTorch stores [out][in])
    convT    weights as [ky][kx][in][out]    (PyTorch stores [in][out][ky][kx])
    conv     weights as [ky][kx][in]         (one output channel)

and activations are height x width x channel throughout, so the second linear
layer's outputs are permuted to land in that order directly. With the output
channel last, the inner loop of every layer is "add one input times a contiguous
row of weights to a contiguous row of outputs", which is the shape SIMD wants.

Float16 halves the download (1.4 MB) and costs nothing visible: the weights
are widened back to float32 on load, and the rounding moves logits by about
0.02 where a pixel only flips at 0.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch

from bitmap_face.bitmap import hex_from_bits
from bitmap_face.face32 import LATENT, SIZE
from bitmap_face.face32.autoencoder import FaceVAE
from bitmap_face.face32.emotions import BY_NAME, EMOTIONS
from bitmap_face.face32.parts import NAMES as PARAM_NAMES
from bitmap_face.face32.parts import NEUTRAL, SIGNED
from bitmap_face.face32.targets import (
    DATA,
    EXPRESSIONS,
    Mapper,
    anchor,
    autoencoder,
    encode_bits,
    knobs_for,
    latent_for,
    load_mapper,
    normalise,
    sample_knobs,
)
from bitmap_face.face32.vocab import ROOT, keyframes

BIN_PATH = DATA / "decoder.bin"
JSON_PATH = DATA / "decoder.json"
FIXTURE_PATH = DATA / "decoder_fixture.json"

FORMAT_VERSION = 1
N_RANDOM = 200
FIXTURE_SEED = 7


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f2").tobytes()).decode("ascii")


def decoder_tensors(model: FaceVAE) -> list[tuple[str, str, np.ndarray]]:
    """(name, layout, array) for every decoder tensor, in the order the .bin stores them."""
    w = model.cfg.width
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    out: list[tuple[str, str, np.ndarray]] = []

    out.append(("fc1.w", "[in][out]", sd["dec_fc.0.weight"].T))
    out.append(("fc1.b", "[out]", sd["dec_fc.0.bias"]))

    # (4w*16,) is viewed as (C, 4, 4) by the model; store it as (4, 4, C).
    c = 4 * w
    w2 = sd["dec_fc.2.weight"].reshape(c, 4, 4, -1).transpose(1, 2, 0, 3).reshape(c * 16, -1)
    b2 = sd["dec_fc.2.bias"].reshape(c, 4, 4).transpose(1, 2, 0).reshape(-1)
    out.append(("fc2.w", "[in][out], out as y,x,c", w2.T))
    out.append(("fc2.b", "[out], as y,x,c", b2))

    for i, k in enumerate((0, 2, 4), start=1):
        out.append((f"up{i}.w", "[ky][kx][in][out]", sd[f"dec.{k}.weight"].transpose(2, 3, 0, 1)))
        out.append((f"up{i}.b", "[out]", sd[f"dec.{k}.bias"]))

    out.append(("out.w", "[ky][kx][in]", sd["dec.6.weight"][0].transpose(1, 2, 0)))
    out.append(("out.b", "[1]", sd["dec.6.bias"]))
    return out


def _mapper_json(mapper: Mapper) -> dict:
    layers = []
    for m in mapper.net:
        if isinstance(m, torch.nn.Linear):
            layers.append(
                {
                    "in": m.in_features,
                    "out": m.out_features,
                    "w": _b64(m.weight.detach().numpy().T),  # [in][out], like the decoder
                    "b": _b64(m.bias.detach().numpy()),
                }
            )
    return {
        "input": "x = knobs scaled to 0..1 (signed knobs as (v + 1) / 2), widened to "
        "[x, x >= 0.5 (if steps), sin(pi x), cos(pi x), sin(2 pi x), cos(2 pi x), ...]: "
        "one sin/cos pair per octave",
        "steps": mapper.steps,
        "octaves": mapper.octaves,
        "activation": "gelu between layers, none after the last",
        "encoding": "base64 of little-endian float16; weights as [in][out]",
        "layers": layers,
    }


def _hex(bits: np.ndarray) -> list[str]:
    return hex_from_bits(np.asarray(bits).tolist())


@torch.no_grad()
def fixture(model: FaceVAE, mapper: Mapper) -> dict:
    """What the JS side is tested against. Everything here comes from the float32 checkpoint."""
    keys = keyframes()
    mu = encode_bits(np.stack([f.bits for f in keys]), model)
    rng = np.random.default_rng(FIXTURE_SEED)
    # Random latents with the keyframes' own spread, so they land where faces live.
    z = (mu.mean(0) + mu.std(0) * rng.standard_normal((N_RANDOM, LATENT))).astype(np.float32)

    def decoded(lat: np.ndarray) -> list[list[str]]:
        return [_hex(b) for b in model.decode(torch.from_numpy(lat)).numpy()]

    # Sampled faces, plus every expression at exactly half intensity: that is where
    # anchors at 1.0 sit on the renderer's 0.5 switches, so the two mappers must
    # agree about which side of the line "on the line" is.
    faces = [sample_knobs(rng) for _ in range(40)] + [e.at(0.5) for e in EMOTIONS]
    knobs = np.stack([p.vector() for p in faces])
    mixes = [
        ({"happy": 1.0}, 1.0, None),
        ({"happy": 1.0}, 0.5, None),
        ({"happy": 2.0, "sad": 1.0}, 0.8, None),
        ({"thinking": 0.6, "worried": 0.4}, 0.7, (-0.5, 0.25)),
        ({"neutral": 1.0, "furious": 1.0}, 1.0, None),
        ({"surprised": 0.2, "afraid": 0.3, "crying": 0.5}, 1.1, None),
        ({}, 1.0, None),
        ({"smug": 0.0}, 1.0, (1.0, -1.0)),
    ]
    return {
        "note": "written by bitmap_face.face32.export_web; do not edit",
        "keyframes": [
            {"label": f.label, "intensity": f.intensity, "z": [float(v) for v in m], "hex": h}
            for f, m, h in zip(keys, mu, decoded(mu))
        ],
        "random": [{"z": [float(v) for v in m], "hex": h} for m, h in zip(z, decoded(z))],
        "mapper": [
            {"knobs": [float(v) for v in k], "z": [float(v) for v in lat]}
            for k, lat in zip(knobs, mapper(torch.from_numpy(normalise(knobs))).numpy())
        ],
        "readout": [
            {"z": [float(v) for v in m], "knobs01": [float(v) for v in k]}
            for m, k in zip(mu[:20], torch.sigmoid(model.aux(torch.from_numpy(mu[:20]))).numpy())
        ],
        "mixtures": [
            {
                "weights": w,
                "intensity": k,
                "gaze": list(g) if g else None,
                "knobs": [float(v) for v in knobs_for(w, k, g).vector()],
            }
            for w, k, g in mixes
        ],
    }


def export(out: Path = DATA) -> dict:
    model = autoencoder()
    mapper = load_mapper()
    out.mkdir(parents=True, exist_ok=True)

    layout, blobs, offset = [], [], 0
    for name, order, a in decoder_tensors(model):
        a = np.ascontiguousarray(a, dtype="<f2")
        layout.append(
            {
                "name": name,
                "shape": list(a.shape),
                "layout": order,
                "offset": offset,
                "length": a.size,
            }
        )
        blobs.append(a.tobytes())
        offset += a.size
    (out / "decoder.bin").write_bytes(b"".join(blobs))

    w = model.cfg.width
    expressions = {}
    for name in EXPRESSIONS:
        p = anchor(name)
        expressions[name] = {
            "family": "neutral" if name == "neutral" else BY_NAME[name].family,
            "description": "at rest" if name == "neutral" else BY_NAME[name].description,
            "knobs": [round(float(v), 4) for v in p.vector()],
            "latent": [round(float(v), 5) for v in latent_for(p, model)],
        }

    meta = {
        "version": FORMAT_VERSION,
        "size": SIZE,
        "latent": LATENT,
        "decoder": {
            "file": "decoder.bin",
            "dtype": "float16",
            "byte_order": "little",
            "offsets": "in elements (2 bytes each)",
            "activations": "y, x, channel",
            "gelu": "exact (erf), after every layer but the last",
            "threshold": "pixel is on where the output is > 0",
            "width": w,
            "hidden": model.cfg.hidden,
            "tensors": layout,
            "layers": [
                {"op": "linear", "w": "fc1.w", "b": "fc1.b", "in": LATENT, "out": model.cfg.hidden},
                {"op": "linear", "w": "fc2.w", "b": "fc2.b", "in": model.cfg.hidden, "out": 64 * w},
                {"op": "up", "w": "up1.w", "b": "up1.b", "size": 4, "in": 4 * w, "out": 2 * w},
                {"op": "up", "w": "up2.w", "b": "up2.b", "size": 8, "in": 2 * w, "out": w},
                {"op": "up", "w": "up3.w", "b": "up3.b", "size": 16, "in": w, "out": w},
                {"op": "conv3", "w": "out.w", "b": "out.b", "size": 32, "in": w, "out": 1},
            ],
        },
        "knobs": {
            "names": list(PARAM_NAMES),
            "signed": [n in SIGNED for n in PARAM_NAMES],
            "neutral": [round(float(v), 4) for v in NEUTRAL.vector()],
        },
        "mapper": _mapper_json(mapper),
        "readout": {
            "note": "sigmoid(z @ w + b) -> knobs scaled to 0..1; approximate, for overlays only",
            "encoding": "base64 of little-endian float16; weights as [in][out]",
            "in": LATENT,
            "out": len(PARAM_NAMES),
            "w": _b64(model.aux.weight.detach().numpy().T),
            "b": _b64(model.aux.bias.detach().numpy()),
        },
        "expressions": expressions,
    }
    (out / "decoder.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    (out / "decoder_fixture.json").write_text(
        json.dumps(fixture(model, mapper), separators=(",", ":")) + "\n"
    )
    return meta


def main() -> None:
    export()
    for p in (BIN_PATH, JSON_PATH, FIXTURE_PATH):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
