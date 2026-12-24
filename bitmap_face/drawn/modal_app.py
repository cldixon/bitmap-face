"""
Study material and training on Modal.

    modal run bitmap_face/drawn/modal_app.py::compare --minutes 2
    modal run bitmap_face/drawn/modal_app.py::full --minutes 20 --codes 32 --out data/drawn/tokenizer.pt

Pictures are rendered on many small CPU containers and handed straight to one GPU;
nothing is stored on a volume. The GPU function has a hard time limit, one container
at most and no retries, and prints how long it was up, so that its cost is known.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

app = modal.App("bitmap-face-drawn")
_base = modal.Image.debian_slim(python_version="3.12")
cpu_image = _base.uv_pip_install("numpy", "pillow").add_local_python_source("bitmap_face")
gpu_image = _base.uv_pip_install("torch==2.12.0", "numpy", "pillow").add_local_python_source(
    "bitmap_face"
)
GPU = "A100-40GB"
CHUNK = 12_000


@app.function(
    image=cpu_image, cpu=1.0, timeout=240, max_containers=60, scaledown_window=5, retries=0
)
def render(seed: int) -> bytes:
    from bitmap_face.drawn.mixture import pairs

    return pairs(CHUNK, seed).tobytes()


@app.function(
    image=gpu_image,
    gpu=GPU,
    cpu=2.0,
    timeout=45 * 60,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def study(chunks: list[bytes], tests: bytes, configs: list[dict], minutes: float) -> list[tuple]:
    import numpy as np

    from bitmap_face.drawn import learn, net

    up = time.time()
    data = np.concatenate([np.frombuffer(c, np.uint8).reshape(-1, 2, 128) for c in chunks])
    held = dict(np.load(io.BytesIO(tests)))
    out = []
    for c in configs:
        c = dict(c)
        calm, batch, lr = c.pop("calm", 0.05), c.pop("batch", 1024), c.pop("lr", 1.2e-3)
        cfg = net.Config(**{**c, "levels": tuple(c.get("levels", net.Config.levels))})
        model, log = learn.train(
            cfg, data, minutes=minutes, tests=held, calm=calm, batch=batch, lr=lr,
            say=lambda r: print(json.dumps(r), flush=True),
        )  # fmt: skip
        f = io.BytesIO()
        net.save(model.cpu(), f, log=json.dumps(log))
        print(json.dumps({"config": c, "calm": calm, "bits": cfg.bits, **log[-1]}), flush=True)
        out.append((c, log, f.getvalue()))
    print(f"GPU up for {(time.time() - up) / 60:.1f} minutes", flush=True)
    return out


def _material(n: int, seed: int) -> tuple[list[bytes], bytes]:
    import numpy as np

    from bitmap_face.drawn.mixture import test_sets

    t = time.time()
    f = io.BytesIO()
    np.savez_compressed(f, **test_sets())
    chunks = list(render.map(range(seed, seed + -(-n // CHUNK)), order_outputs=False))
    print(f"{len(chunks) * CHUNK:,} pairs in {time.time() - t:.0f} s")
    return chunks, f.getvalue()


@app.local_entrypoint()
def compare(
    configs: str, minutes: float = 2.0, pairs: int = 480_000, out: str = "/tmp/compare"
) -> None:
    """Several small runs in a row on the same pictures. `configs` is a JSON list."""
    chunks, tests = _material(pairs, 1000)
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, (c, log, blob) in enumerate(study.remote(chunks, tests, json.loads(configs), minutes)):
        Path(out, f"{i}.pt").write_bytes(blob)
        print(c, log[-1])


@app.local_entrypoint()
def full(
    config: str = "{}",
    minutes: float = 20.0,
    pairs: int = 1_500_000,
    out: str = "/tmp/tokenizer.pt",
) -> None:
    chunks, tests = _material(pairs, 5000)
    ((_, log, blob),) = study.remote(chunks, tests, [json.loads(config)], minutes)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(blob)
    print(log[-1])
