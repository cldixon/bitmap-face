"""
Run a job from `lab.py` on a Modal GPU.

    BITMAP_FACE_MINUTES=5 modal run --detach bitmap_face/motion/lab_app.py \\
        --job diagnose --name first --args '{"name": "clean"}'

Reads the training data from the volume of `modal_app.py` and writes only to its own,
`bitmap-face-lab`, under NAME/. The container is killed at BITMAP_FACE_MINUTES, whatever
it is doing, and nothing is retried.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
MINUTES = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
app = modal.App("bitmap-face-lab")
shared = modal.Volume.from_name("bitmap-face-motion")
own = modal.Volume.from_name("bitmap-face-lab", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy")
    .add_local_python_source("bitmap_face")
)


@app.function(
    image=image,
    gpu=os.environ.get("BITMAP_FACE_GPU", "A10G"),
    cpu=2,
    memory=16384,
    volumes={"/shared": shared.read_only(), "/lab": own},
    timeout=int(MINUTES * 60),
    scaledown_window=2,
    max_containers=1,
    retries=0,
)
def work(job: str, name: str, args: dict) -> dict:
    from bitmap_face.motion import lab

    out = Path("/lab") / name
    out.mkdir(parents=True, exist_ok=True)
    result = lab.run(
        job, Path("/shared/coded_x4.npz"), Path("/lab/meaning.npz"), Path("/shared/runs"), out, args
    )
    own.commit()
    print(json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main(job: str, name: str, args: str = "{}", wait: bool = False):
    call = work.spawn(job, name, json.loads(args))
    print(f"started {call.object_id}; result in volume bitmap-face-lab, {name}/{job}.json")
    if wait:
        call.get()
