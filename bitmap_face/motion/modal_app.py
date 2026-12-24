"""
Train the motion model on a Modal GPU.

    modal run --detach bitmap_face/motion/modal_app.py --data coded.npz --name tiny --minutes 2
    BITMAP_FACE_MINUTES=60 modal run --detach bitmap_face/motion/modal_app.py \\
        --data coded.npz --name full --minutes 60 --start tiny

`--start` takes the weights of an earlier run.

The data goes to a private volume, never into the image. The container is killed
MARGIN_MINUTES after the training limit whatever it is doing, there is never more
than one, and failures are not retried, so a run costs at most
(minutes + MARGIN_MINUTES) of one GPU.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
MOUNT = "/vol"
MARGIN_MINUTES = 6
GPU = os.environ.get("BITMAP_FACE_GPU", "A10G")

app = modal.App("bitmap-face-motion")
volume = modal.Volume.from_name("bitmap-face-motion", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy")
    .add_local_python_source("bitmap_face")
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=8192,
    volumes={MOUNT: volume},
    timeout=int((float(os.environ.get("BITMAP_FACE_MINUTES", "5")) + MARGIN_MINUTES) * 60),
    scaledown_window=2,
    max_containers=1,
    retries=0,
)
def fit(data: str, name: str, model: dict, options: dict, start: str = "") -> dict:
    import numpy as np
    import torch

    from bitmap_face.motion.model import MotionConfig
    from bitmap_face.motion.train import TrainConfig, train

    began = time.time()
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(f"{MOUNT}/{data}") as z:
        arrays = {k: z[k] for k in z.files}
    out = Path(MOUNT) / "runs" / name
    begin = Path(MOUNT) / "runs" / start / "motion.pt" if start else None
    log = train(
        arrays,
        MotionConfig(**model),
        TrainConfig(**options),
        out,
        on_save=volume.commit,
        begin=begin,
    )
    volume.commit()
    return {"log": log, "seconds": time.time() - began}


@app.local_entrypoint()
def main(
    data: str,
    name: str,
    minutes: float = 2.0,
    model: str = "{}",
    options: str = "{}",
    start: str = "",
):
    limit = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
    if minutes > limit:
        raise SystemExit(f"set BITMAP_FACE_MINUTES to at least {minutes}: it is the hard stop")
    path = Path(data)
    if path.exists():  # else it names a file already on the volume
        with volume.batch_upload(force=True) as up:
            up.put_file(path, path.name)
    # Spawned, not awaited: with --detach the run outlives this process.
    call = fit.spawn(
        path.name, name, json.loads(model), {"minutes": minutes, **json.loads(options)}, start
    )
    print(f"started {call.object_id}")
    print(f"when done: modal volume get {volume.name} runs/{name}/motion.pt")
