"""
Build the page a person judges the tokenizer on.

    python -m bitmap_face.wide.review --out DIR     # index.html, decoder.json, review.json

The stage runs the real decoder in the browser. Everything that needs the true
face beside the rebuilt one is drawn here, because the browser has no renderer
to compare with.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np
import torch

from bitmap_face.bitmap import hex_from_bits
from bitmap_face.directed.drawings import DRAWINGS
from bitmap_face.face32.vocab import ROOT
from bitmap_face.wide.evaluate import GLIDE_EVERY, SEED, glide, pictures, wrong
from bitmap_face.wide.export_web import export
from bitmap_face.wide.model import FaceTokenizer, load, quantize
from bitmap_face.wide.motion import CLIPS, change
from bitmap_face.wide.sample import face, withheld_faces
from bitmap_face.wide.space import BASE, Face
from bitmap_face.wide.train import OUT

TEMPLATE = Path(__file__).with_name("review.html")
WEB = ROOT / "web"

#: Expressive faces to perform the clips; heads, hats and symbols come from anywhere.
ACTORS: tuple[Face, ...] = (
    BASE,
    BASE.with_(eye_style="outlined", eye_size=0.7, open_l=1, open_r=1, brow_style="thick"),
    BASE.with_(eye_style="shiny", eye_size=1.0, open_l=1, open_r=1, curve=0.7, brow_style="none"),
    BASE.with_(eye_style="star", eye_size=0.8, curve=1.0, open=0.5, mouth_style="teeth"),
    BASE.with_(eye_style="lashes", eye_size=0.7, open_l=1, open_r=1, curve=0.4, width=0.33),
    BASE.with_(eye_style="heart", eye_size=0.8, curve=0.7, brow_style="short"),
    BASE.with_(eye_style="outlined", eye_size=0.7, open_l=0.85, open_r=0.85, mouth_style="moustache"),
    BASE.with_(eye_style="dot", eye_size=1.0, mouth_style="fangs", curve=0.7, brow_style="thick"),
)  # fmt: skip


def hexes(bits: torch.Tensor) -> list[str]:
    return ["".join(hex_from_bits(b)) for b in bits.tolist()]


@torch.no_grad()
def data(model: FaceTokenizer) -> dict:
    rng = np.random.default_rng(SEED + 5)

    def pairs(x: torch.Tensor, names: list[str] | None = None) -> list[dict]:
        y = model.decode(quantize(model.encode(x)))
        off = wrong(x, y).int().tolist()
        rows = zip(hexes(x), hexes(y), off, names or [""] * len(x))
        return [{"true": a, "ours": b, "wrong": n, "name": s} for a, b, n, s in rows]

    clips = {}
    for name, fn in CLIPS.items():
        takes = []
        for actor in ACTORS:
            takes.append(model.tokenize(pictures(fn(actor)[::GLIDE_EVERY])).tolist())
        clips[name] = takes

    cast = [face(rng) for _ in range(12)]
    films = {}
    for i, (name, fn) in enumerate([*CLIPS.items(), ("change", None)]):
        frames = fn(cast[i]) if fn else change(cast[i], cast[0])
        x = pictures(frames)
        z = model.encode(x)
        films[name] = {
            "true": hexes(x),
            "each": hexes(model.decode(quantize(z))),
            "glide": hexes(model.decode(glide(z))),
        }

    a, b = pictures([face(rng) for _ in range(5)]), pictures([face(rng) for _ in range(5)])
    qa, qb = quantize(model.encode(a)), quantize(model.encode(b))
    swaps = []
    for i in range(5):
        row = []
        for g in range(7):
            mark = torch.zeros(1, 7, dtype=torch.bool)
            mark[0, g] = True
            row += hexes(model.decode(model.take(qa[i : i + 1], qb[i : i + 1], mark)))
        swaps.append({
            "a": hexes(model.decode(qa[i : i + 1]))[0], "b": hexes(model.decode(qb[i : i + 1]))[0],
            "one": row, "ids": [model.tokenize(a)[i].tolist(), model.tokenize(b)[i].tolist()],
        })  # fmt: skip

    metrics = json.loads(OUT.with_name("metrics.json").read_text())
    metrics.pop("training", None)
    return {
        "every": GLIDE_EVERY,
        "bank": model.tokenize(pictures([face(rng) for _ in range(300)])).tolist(),
        "clips": clips,
        "films": films,
        "swaps": swaps,
        "withheld": pairs(pictures(withheld_faces(20, SEED + 1))),
        "drawings": pairs(
            torch.from_numpy(np.stack([d.bits for d in DRAWINGS])), [d.name for d in DRAWINGS]
        ),
        "metrics": metrics,
    }


def script() -> str:
    """The browser decoder and what it imports, as one script with no modules."""
    parts = [WEB / "face32" / "kernel.wasm.js", WEB / "wide" / "decoder.js"]
    erf = re.search(
        r"export function erf\(.*?\n}\n", (WEB / "face32" / "decoder.js").read_text(), re.DOTALL
    )
    text = erf[0] + "".join(p.read_text() for p in parts)
    text = re.sub(r"^import .*?;\n", "", text, flags=re.MULTILINE)
    return re.sub(r"^export ", "", text, flags=re.MULTILINE)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the page for judging the face tokenizer.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = load(OUT)
    meta, blob = export(model)
    weights = {"meta": meta, "bin": base64.b64encode(blob).decode()}
    (args.out / "decoder.json").write_text(json.dumps(weights, separators=(",", ":")))
    (args.out / "review.json").write_text(json.dumps(data(model), separators=(",", ":")))
    (args.out / "index.html").write_text(TEMPLATE.read_text().replace("/*DECODER*/", script()))


if __name__ == "__main__":
    main()
