"""
Train the motion model on a Modal GPU.

    modal run --detach bitmap_face/motion/modal_app.py --data coded.npz --name tiny --minutes 2
    BITMAP_FACE_MINUTES=60 modal run --detach bitmap_face/motion/modal_app.py \\
        --data coded.npz --name full --minutes 60 --start tiny

`--start` takes the weights of an earlier run.

For a face that means what it says, run the transcripts through the language model
once (`words.npz`: ids, index and tokens, from `words.py`), learn to read moods out
of its states (`mood.npz`: the now/soon/who tracks, `mood` and the segment tables),
and train the motion model to act a mood out:

    modal run bitmap_face/motion/modal_app.py::read_words --words words.npz
    modal run bitmap_face/motion/modal_app.py::learn_moods --mood mood.npz --words words.npz
    BITMAP_FACE_MINUTES=15 modal run --detach bitmap_face/motion/modal_app.py::main \\
        --data coded.npz --mood mood.npz --name moody --minutes 15 --start clean

The data goes to a private volume, never into the image. The container is killed
MARGIN_MINUTES after the training limit whatever it is doing, there is never more
than two, and failures are not retried, so a run costs at most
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

hub = modal.Volume.from_name("bitmap-face-states")  # where the chat keeps Qwen's weights
HOST = "Qwen/Qwen3.5-2B"
LAYER = 16  # of 24: with layer 8, the one the emotion head leans on
host_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "numpy", "jinja2", "scikit-learn")
    .env({"HF_HOME": "/hub/huggingface"})
    .add_local_python_source("bitmap_face")
)


def uploaded(name: str) -> str:
    """Put a local file on the volume; a name that is no local file is there already."""
    path = Path(name)
    if path.exists():
        with volume.batch_upload(force=True) as up:
            up.put_file(path, path.name)
    return path.name


def states_of(
    host, ids: list, rows: list, layer: int, budget: int = 24000, basis: dict | None = None
):
    """
    Token ids per text and the tokens wanted from each -> float16 (total wanted, width),
    texts in order. Batches hold at most `budget` tokens, padding included. `basis`
    (center, scale, turn) shortens each state to the directions states mostly vary in.
    """
    import numpy as np

    first = np.cumsum([0] + [len(r) for r in rows])
    width = basis["turn"].shape[1] if basis else host.hidden_size
    out = np.zeros((first[-1], width), np.float16)
    order, batch = sorted(range(len(ids)), key=lambda i: -len(ids[i])), []
    for n, i in enumerate(order):
        batch.append(i)
        full = n + 1 == len(order) or (len(batch) + 1) * len(ids[batch[0]]) > budget
        if full:
            states, _ = host.forward([ids[j].tolist() for j in batch], [layer])
            for j, s in zip(batch, states[:, :, 0].float().numpy()):
                got = s[rows[j]]
                if basis:
                    got = ((got - basis["center"]) / basis["scale"]) @ basis["turn"]
                out[first[j] : first[j + 1]] = got
            batch = []
    return out


@app.function(
    image=host_image,
    gpu=GPU,
    cpu=4,
    memory=24576,
    volumes={MOUNT: volume, "/hub": hub.read_only()},
    timeout=25 * 60,
    scaledown_window=2,
    max_containers=4,
    retries=0,
)
def host_words(words: str, basis: str = "", part: int = 0, parts: int = 1) -> dict:
    """
    Write STEM_states_PART.npy: one state per word of that part of the texts. The first
    part begins with a row of zeros, so that row 0 is no word.
    """
    import numpy as np

    from bitmap_face.express.host import HFHost

    began = time.time()
    with np.load(f"{MOUNT}/{words}") as z:
        flat, index, tokens = z["ids"], z["index"], z["tokens"]
    # A text's words are together, own words first, so count them text by text.
    owner = np.searchsorted(index, tokens, side="right") - 1
    edge = np.searchsorted(owner, np.arange(len(index)))
    bounds = np.searchsorted(index, np.linspace(0, index[-1], parts + 1))  # equal in tokens
    texts = range(bounds[part], bounds[part + 1])
    ids = [flat[index[i] : index[i + 1]] for i in texts]
    rows = [tokens[edge[i] : edge[i + 1]] - index[i] for i in texts]
    host = HFHost(HOST, dtype="bfloat16")
    loaded = time.time()
    short = None
    if basis:
        with np.load(f"{MOUNT}/{basis}") as z:
            short = {k: z[k] for k in z.files}
    states = states_of(host, ids, rows, LAYER, basis=short)
    read = time.time()
    if part == 0:
        states = np.concatenate([np.zeros((1, states.shape[1]), np.float16), states])
    np.save(f"{MOUNT}/{Path(words).stem}_states_{part:02}.npy", states)
    volume.commit()
    return {
        "part": part,
        "texts": len(ids),
        "tokens": int(sum(map(len, ids))),
        "shape": states.shape,
        "finite": bool(np.isfinite(states).all()),
        "load_seconds": loaded - began,
        "read_seconds": read - loaded,
        "seconds": time.time() - began,
    }


@app.local_entrypoint()
def read_words(words: str, basis: str = "", parts: int = 1, only: str = ""):
    """`parts` run side by side and are kept as they finish; `only` "3,5" does those again."""
    words, basis = uploaded(words), uploaded(basis) if basis else ""
    todo = [int(i) for i in only.split(",")] if only else range(parts)
    for done in host_words.starmap([(words, basis, i, parts) for i in todo]):
        print(done, flush=True)


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=16384,
    volumes={MOUNT: volume},
    timeout=20 * 60,
    scaledown_window=2,
    max_containers=1,
    retries=0,
)
def fit_moods(mood: str, words: str, hears: list[str], options: dict) -> dict:
    """One reader for each of `hears` ("own", "other", "none"), as runs/reader-*.pt."""
    import numpy as np
    import torch

    from bitmap_face.motion.mood import ReaderConfig, fit_reader

    with np.load(f"{MOUNT}/{mood}") as z:
        tracks = {k: z[k] for k in z.files}
    # Several collections, "a.npz,b.npz", follow one another, each from its own row of zeros.
    stems = [Path(w).stem for w in words.split(",")]
    parts = [p for s in stems for p in sorted(Path(MOUNT).glob(f"{s}_states*.npy"))]
    disks = [np.load(p, mmap_mode="r") for p in parts]
    states = torch.zeros(sum(map(len, disks)), disks[0].shape[1], dtype=torch.float16).cuda()
    at = 0
    for disk in disks:
        for i in range(0, len(disk), 100000):
            piece = torch.from_numpy(disk[i : i + 100000].copy())
            states[at : at + len(piece)] = piece.cuda()
            at += len(piece)
    out = {}
    options = dict(options)
    config = ReaderConfig(words=states.shape[1], **options.pop("config", {}))
    tag = options.pop("tag", "")
    for hear in hears:
        path = f"{MOUNT}/runs/reader{tag}-{hear}.pt"
        out[hear] = fit_reader(tracks, states, path, hear=hear, config=config, **options)
        volume.commit()
    return out


@app.local_entrypoint()
def learn_moods(mood: str, words: str, hears: str = "own,other,none", options: str = "{}"):
    out = fit_moods.remote(uploaded(mood), words, hears.split(","), json.loads(options))
    for hear, v in out.items():
        print(hear, json.dumps(v["best"]))


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=12288,
    volumes={MOUNT: volume},
    timeout=int((float(os.environ.get("BITMAP_FACE_MINUTES", "5")) + MARGIN_MINUTES) * 60),
    scaledown_window=2,
    max_containers=2,
    retries=0,
)
def fit(data: str, name: str, model: dict, options: dict, start: str = "", mood: str = "") -> dict:
    import numpy as np
    import torch

    from bitmap_face.motion.model import MotionConfig
    from bitmap_face.motion.train import TrainConfig, train

    began = time.time()
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(f"{MOUNT}/{data}") as z:
        arrays = {k: z[k] for k in z.files}
    if mood:
        with np.load(f"{MOUNT}/{mood}") as z:
            arrays["mood"] = z["mood"]
        model = {"moods": arrays["mood"].shape[1], **model}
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


@app.function(
    image=host_image,
    gpu=GPU,
    cpu=2,
    memory=12288,
    volumes={MOUNT: volume, "/hub": hub.read_only()},
    timeout=6 * 60,
    scaledown_window=2,
    max_containers=1,
    retries=0,
)
def read_texts(ids: list, rows: list):
    """A few texts through the language model: one state per wanted token, texts in order."""
    from bitmap_face.express.host import HFHost

    return states_of(HFHost(HOST, dtype="bfloat16"), ids, rows, LAYER)


@app.function(
    image=host_image,
    gpu=GPU,
    cpu=2,
    memory=12288,
    volumes={"/hub": hub.read_only()},
    timeout=8 * 60,
    scaledown_window=2,
    max_containers=1,
    retries=0,
)
def feel(texts: list[str], head: str = "live") -> list:
    """What the emotion head (`express`) reads in each text: (label mixture, intensity) per token."""
    import torch

    from bitmap_face.express.head import load_head
    from bitmap_face.express.host import HFHost

    net, meta = load_head(Path(f"/hub/heads/{head}.pt"))
    if meta.get("reduce"):
        raise ValueError("this head wants reduced states")
    net = net.eval().cuda()
    host = HFHost(HOST, dtype="bfloat16")
    ids = [list(host.tokenize(t).ids) for t in texts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out: list = [None] * len(ids)
    for a in range(0, len(order), 64):
        some = order[a : a + 64]
        states, _ = host.forward([ids[i] for i in some], meta["layers"])
        with torch.no_grad():
            read, _ = net(states.float().cuda())
        mixture, strength = read.mixture.cpu().numpy(), read.intensity.cpu().numpy()
        for row, i in enumerate(some):
            out[i] = mixture[row, : len(ids[i])], strength[row, : len(ids[i])]
    return out


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=12288,
    volumes={MOUNT: volume},
    timeout=10 * 60,
    scaledown_window=2,
    max_containers=2,
    retries=0,
)
def perform(name: str, takes: list[dict]) -> list:
    """
    Let run `name` act out some takes. A take holds `start` (b, s, slots), `talk`
    (b, s + n), `mood` (b, s + n, moods) or None, `temperature` and `seed`.
    """
    import numpy as np
    import torch

    from bitmap_face.motion.model import MotionModel

    model, _ = MotionModel.load(f"{MOUNT}/runs/{name}/motion.pt", "cuda")
    out = []
    for t in takes:
        mood = t["mood"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            codes = model.roll(
                torch.as_tensor(t["start"].astype(np.int64)).cuda(),
                torch.as_tensor(t["talk"].astype(np.int64)).cuda(),
                t["temperature"],
                torch.Generator("cuda").manual_seed(t["seed"]),
                None if mood is None else torch.as_tensor(mood, dtype=torch.float32).cuda(),
            )
        out.append(codes.cpu().numpy().astype(np.uint8))
    return out


@app.local_entrypoint()
def main(
    data: str,
    name: str,
    minutes: float = 2.0,
    model: str = "{}",
    options: str = "{}",
    start: str = "",
    mood: str = "",
):
    limit = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
    if minutes > limit:
        raise SystemExit(f"set BITMAP_FACE_MINUTES to at least {minutes}: it is the hard stop")
    data, mood = uploaded(data), uploaded(mood) if mood else ""
    # Spawned, not awaited: with --detach the run outlives this process.
    call = fit.spawn(
        data,
        name,
        json.loads(model),
        {"minutes": minutes, **json.loads(options)},
        start,
        mood,
    )
    print(f"started {call.object_id}")
    print(f"when done: modal volume get {volume.name} runs/{name}/motion.pt")
