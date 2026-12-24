"""
The tokenizer's decoder as files a browser can run.

    python -m bitmap_face.wide.export_web

    data/wide/decoder.bin    weights, one byte each
    data/wide/decoder.json   the networks, the sheets, and what each code is for
    data/wide/decoder_fixture.json   ids, places between ids, and the faces Python draws

`web/wide/decoder.js` runs them. A weight matrix is stored as [in][out], the order
its inner loop reads, with one float32 scale per output; norms, biases and scales
are float32. Rounding weights to 255 levels moves a face by about a
pixel (`decoder.test.ts` prints how far) and halves the download against float16.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bitmap_face.bitmap import hex_from_bits
from bitmap_face.face32 import SIZE
from bitmap_face.wide.model import (
    CHOICE_SIZES,
    DIMS,
    LAYERS,
    LEVELS,
    PAPER,
    FaceTokenizer,
    Residual,
    from_ids,
    load,
)
from bitmap_face.wide.sample import face
from bitmap_face.wide.space import GROUPS, KNOBS, render
from bitmap_face.wide.train import OUT


class Writer:
    def __init__(self) -> None:
        self.blob = bytearray()

    def floats(self, a: np.ndarray) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        at = len(self.blob)
        self.blob += np.ascontiguousarray(a, "<f4").tobytes()
        return at

    def linear(self, m: nn.Linear) -> dict:
        w = m.weight.detach().numpy()
        scale = np.maximum(np.abs(w).max(1), 1e-12) / 127
        q = np.round(w / scale[:, None]).astype(np.int8)
        spec = {"op": "linear", "in": m.in_features, "out": m.out_features, "w": len(self.blob)}
        self.blob += q.T.tobytes()
        return spec | {"scale": self.floats(scale), "b": self.floats(m.bias.detach().numpy())}

    def norm(self, m: nn.LayerNorm) -> dict:
        w, b = (p.detach().numpy() for p in (m.weight, m.bias))
        return {"op": "norm", "size": len(w), "w": self.floats(w), "b": self.floats(b)}

    def net(self, net: nn.Sequential) -> list[dict]:
        out = []
        for m in net:
            if isinstance(m, Residual):
                out.append(
                    {
                        "op": "residual",
                        "norm": self.norm(m.norm),
                        "up": self.linear(m.up),
                        "down": self.linear(m.down),
                    }
                )
            else:
                out.append(self.linear(m) if isinstance(m, nn.Linear) else self.norm(m))
        return out


def export(model: FaceTokenizer) -> tuple[dict, bytes]:
    w, dec = Writer(), model.dec
    meta = {
        "size": SIZE,
        "paper": PAPER,
        "levels": LEVELS,
        "dims": DIMS,
        "groups": [GROUPS[s] for s in model.cfg.slots],
        "knobs": len(KNOBS),
        "choices": CHOICE_SIZES,
        "unpack": {
            "nets": [w.net(n) for n in dec.unpack.nets],
            "back": dec.unpack.back.tolist(),
        },
        "place": w.net(dec.place),
        "layers": [
            {
                "name": layer.name,
                "height": layer.height,
                "width": layer.width,
                "spill": layer.spill,
                "rows": rows,
                "cols": cols,
                "heard": getattr(dec, f"heard{i}").tolist(),
                "net": w.net(sheet),
            }
            for i, (layer, (rows, cols), sheet) in enumerate(zip(LAYERS, dec.spots, dec.sheets))
        ],
    }
    return meta, bytes(w.blob)


@torch.no_grad()
def fixture(model: FaceTokenizer, n: int = 40) -> dict:
    """What the browser's decoder is tested against: half the rows sit between two faces' codes."""
    rng = np.random.default_rng(7)
    faces = torch.from_numpy(np.stack([render(face(rng)) for _ in range(n + 1)]))
    ids = model.tokenize(faces)
    z = from_ids(ids)
    z = torch.cat([z[:n], (z[:n] * 2 + z[1:]) / 3])
    drawn = model.decode(z).tolist()
    return {
        "ids": ids[:n].tolist(),
        "z": [[round(v, 6) for v in row] for row in z.tolist()],
        "hex": ["".join(hex_from_bits(b)) for b in drawn],
    }


def main(out: Path = OUT.parent) -> None:
    model = load(OUT)
    meta, blob = export(model)
    (out / "decoder.bin").write_bytes(blob)
    (out / "decoder.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    (out / "decoder_fixture.json").write_text(json.dumps(fixture(model)) + "\n")
    print(f"wrote {out / 'decoder.bin'} ({len(blob) / 1e6:.1f} MB) and decoder.json")


if __name__ == "__main__":
    main()
