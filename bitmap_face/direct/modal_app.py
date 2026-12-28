"""
Train the direct face on a Modal GPU.

    modal run bitmap_face/direct/modal_app.py::prepare --data direct.npz
    BITMAP_FACE_MINUTES=15 modal run --detach bitmap_face/direct/modal_app.py --name trial --minutes 15

`prepare` draws every recorded face once with the picture decoder and keeps the bits on the
volume. A container is killed MARGIN_MINUTES after the training limit whatever it is doing,
and failures are not retried.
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

app = modal.App("bitmap-face-direct")
volume = modal.Volume.from_name("bitmap-face-motion")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy")
    .add_local_python_source("bitmap_face")
)
common = dict(
    image=image, gpu=GPU, cpu=2, memory=int(os.environ.get("BITMAP_FACE_MEMORY", "16384")), volumes={MOUNT: volume},
    scaledown_window=2, max_containers=1, retries=0,
)  # fmt: skip


@app.function(timeout=12 * 60, **common)
def draw_all(data: str, tokenizer: str) -> dict:
    import numpy as np
    import torch

    from bitmap_face.wide import model as wide

    began = time.time()
    with np.load(f"{MOUNT}/{data}") as z:
        codes = torch.as_tensor(z["codes"]).cuda()
    dec = wide.load(f"{MOUNT}/{tokenizer}").dec.cuda()
    place = 2 ** torch.arange(7, -1, -1, device="cuda")
    fours = 4 ** torch.arange(4, device="cuda")
    out = np.empty((len(codes), 128), np.uint8)
    with torch.no_grad():
        for i in range(0, len(codes), 16384):
            z = (codes[i : i + 16384].long()[..., None] // fours % 4).flatten(1) / 3 * 2 - 1
            on = (dec(z) > 0).flatten(1).unflatten(1, (128, 8))
            out[i : i + 16384] = (on * place).sum(-1).to(torch.uint8).cpu().numpy()
    np.save(f"{MOUNT}/direct_bits.npy", out)
    volume.commit()
    some = np.linspace(0, len(out) - 1, 64).astype(int)
    return {
        "faces": len(out),
        "seconds": time.time() - began,
        "codes": codes[some].cpu().numpy(),
        "bits": out[some],
    }


@app.local_entrypoint()
def prepare(data: str, tokenizer: str):
    """Upload both files, draw every face, and check 64 of them against the CPU's drawing."""
    import numpy as np
    import torch

    from bitmap_face.wide import model as wide

    with volume.batch_upload(force=True) as up:
        up.put_file(data, "direct.npz")
        up.put_file(tokenizer, "direct_tokenizer.pt")
    r = draw_all.remote("direct.npz", "direct_tokenizer.pt")
    here = wide.load(tokenizer).detokenize(torch.as_tensor(r["codes"].astype(np.int64)))
    there = np.unpackbits(r["bits"], axis=1).reshape(-1, 32, 32)
    print(
        r["faces"], "faces", round(r["seconds"]), "s; wrong pixels", (here.numpy() != there).sum()
    )


PARTS = 40


@app.function(
    image=image, cpu=1, memory=3072, volumes={MOUNT: volume}, timeout=60 * 60,
    max_containers=PARTS, scaledown_window=2,
)  # fmt: skip
def draw_part(part: int, folder: str) -> tuple[int, float]:
    """
    Every PARTS-th recording of `folder`/tracks.npz, drawn twice: as an ordinary person and as
    one of the cast. Recordings of held-out people get the drawings nobody trains on.
    """
    import numpy as np

    from bitmap_face.direct.cast import cast, member, ordinary

    began, where = time.time(), Path(MOUNT) / folder
    with np.load(where / "tracks.npz") as z:
        steps, low, size = z["knobs"], z["low"], z["size"]
        start, length, held = z["start"], z["length"], z["held"]
    mine = np.arange(part, len(start), PARTS)
    bits = np.empty((2, length[mine].sum(), 128), np.uint8)
    portraits, at = np.empty((2, len(mine), 128), np.uint8), 0
    for i, j in enumerate(mine):
        rng = np.random.default_rng([7, j])
        moving = low + steps[start[j] : start[j] + length[j]] * size
        some = cast(bool(held[j]))
        for take, who in enumerate((ordinary(rng), member(some[rng.integers(len(some))], rng))):
            drawn = who.act(moving.astype(np.float32)).reshape(length[j], -1)
            bits[take, at : at + length[j]] = np.packbits(drawn, axis=1)
            portraits[take, i] = np.packbits(who.portrait())
        at += length[j]
    np.savez(where / f"drawn_{part:02}.npz", bits=bits, portraits=portraits)
    volume.commit()
    return at, time.time() - began


@app.local_entrypoint()
def draw_cast(folder: str, tracks: str = ""):
    if tracks:
        with volume.batch_upload(force=True) as up:
            up.put_file(tracks, f"{folder}/tracks.npz")
    done = list(draw_part.map(range(PARTS), kwargs={"folder": folder}))
    print(sum(n for n, _ in done), "faces twice,", round(sum(t for _, t in done) / 3600, 2), "h")


def load_drawn(folder: str) -> dict:
    """The tracks of `folder` with every take of its pictures."""
    import numpy as np

    where = Path(MOUNT) / folder
    with np.load(where / "tracks.npz") as z:
        data = {k: z[k] for k in z.files if k != "knobs"}
    long, n = len(data["now"]), len(data["start"])
    data["bits"] = np.empty((2 * long, 128), np.uint8)
    data["portraits"] = np.empty((2, n, 128), np.uint8)
    for part in range(PARTS):
        with np.load(where / f"drawn_{part:02}.npz") as z:
            bits, portraits = z["bits"], z["portraits"]
        mine, at = np.arange(part, n, PARTS), 0
        data["portraits"][:, mine] = portraits
        for j in mine:
            a, m = data["start"][j], data["length"][j]
            for take in (0, 1):
                data["bits"][take * long + a :][:m] = bits[take, at : at + m]
            at += m
    return data


def load_data(folder: str) -> dict:
    """What `train` takes: Dot 1's pictures, or those that `draw_cast` made in `folder`."""
    import numpy as np

    if folder:
        return load_drawn(folder)
    with np.load(f"{MOUNT}/direct.npz") as z:
        data = {k: z[k] for k in z.files if k != "codes"}
    data["bits"] = np.load(f"{MOUNT}/direct_bits.npy")
    return data


def load_states(folder: str = ""):
    """One row a word. `folder`'s recordings also use the rows read for the later role-plays."""
    import numpy as np
    import torch

    names = ["words_all_states_*.npy", *(["words_mix3_states_*.npy"] if folder else [])]
    disks = [np.load(p, mmap_mode="r") for n in names for p in sorted(Path(MOUNT).glob(n))]
    states = torch.zeros(sum(map(len, disks)), disks[0].shape[1], dtype=torch.float16).cuda()
    at = 0
    for disk in disks:
        for i in range(0, len(disk), 200000):
            piece = torch.from_numpy(disk[i : i + 200000].copy())
            states[at : at + len(piece)] = piece.cuda()
            at += len(piece)
    return states


@app.function(
    timeout=int((float(os.environ.get("BITMAP_FACE_MINUTES", "5")) + MARGIN_MINUTES) * 60),
    **(common | {"max_containers": 2}),
)
def fit(name: str, model: dict, options: dict, folder: str = "", after: str = "") -> dict:

    from dataclasses import replace

    from bitmap_face.direct.model import DirectConfig, DirectFace
    from bitmap_face.direct.train import TrainConfig, train

    began, before = time.time(), None
    if after:
        before, _ = DirectFace.load(f"{MOUNT}/runs/direct-{after}/direct.pt")
    data = load_data(folder)
    states = load_states(folder)
    print("ready after", round(time.time() - began), "s", tuple(states.shape), flush=True)
    log = train(
        data, states, replace(before.cfg, **model) if after else DirectConfig(**model), TrainConfig(**options),
        Path(MOUNT) / "runs" / f"direct-{name}", on_save=volume.commit, after=before,
    )  # fmt: skip
    volume.commit()
    return {"log": log, "seconds": time.time() - began}


@app.function(
    timeout=int((float(os.environ.get("BITMAP_FACE_MINUTES", "5")) + MARGIN_MINUTES) * 60),
    **common,
)
def hurry(teacher: str, name: str, options: dict, folder: str = "") -> dict:
    """Teach a copy of the run `teacher` to draw in fewer passes."""

    from bitmap_face.direct.model import DirectFace
    from bitmap_face.direct.quick import QuickConfig, quicken

    began = time.time()
    data = load_data(folder)
    model, _ = DirectFace.load(f"{MOUNT}/runs/direct-{teacher}/direct.pt", "cuda")
    states = load_states(folder)
    print("ready after", round(time.time() - began), "s", flush=True)
    log = quicken(
        model, data, states, QuickConfig(**options),
        Path(MOUNT) / "runs" / f"direct-{name}", on_save=volume.commit,
    )  # fmt: skip
    volume.commit()
    return {"log": log, "seconds": time.time() - began}


@app.local_entrypoint()
def quick(teacher: str, name: str, minutes: float = 2.0, options: str = "{}", folder: str = ""):
    limit = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
    if minutes > limit:
        raise SystemExit(f"set BITMAP_FACE_MINUTES to at least {minutes}: it is the hard stop")
    call = hurry.spawn(teacher, name, {"minutes": minutes, **json.loads(options)}, folder)
    print(f"started {call.object_id}")


@app.function(
    timeout=int((float(os.environ.get("BITMAP_FACE_MINUTES", "5")) + MARGIN_MINUTES) * 60),
    **common,
)
def settle(quick: str, name: str, options: dict, folder: str, seed: int, batch: int) -> dict:
    """`direct/smooth.py` on `folder`'s smooth.npz, and the takes in tidy.npz drawn from `seed`."""
    import numpy as np

    from bitmap_face.direct.model import DirectFace
    from bitmap_face.direct.smooth import Scenes, SmoothConfig, noises, smooth

    model, _ = DirectFace.load(f"{MOUNT}/runs/direct-{quick}/direct.pt", "cuda")
    with np.load(f"{MOUNT}/{folder}/smooth.npz") as z:
        scenes = {k: z[k] for k in z.files}
    with np.load(f"{MOUNT}/{folder}/tidy.npz") as z:
        takes, tidy = z["takes"], z["tidy"]
    noise = noises(model.cfg, seed, len(takes), batch, takes.shape[1], "cuda")
    scenes = Scenes(scenes, takes, tidy, noise, load_states(folder), model.cfg.context)
    out = Path(MOUNT) / "runs" / f"direct-{name}"
    log = smooth(model, scenes, SmoothConfig(**options), out, on_save=volume.commit)
    volume.commit()
    return {"log": log}


@app.local_entrypoint()
def tidy_up(
    quick: str, name: str, minutes: float, options: str = "{}", folder: str = "dot2",
    seed: int = 1000, batch: int = 256,
):  # fmt: skip
    limit = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
    if minutes > limit:
        raise SystemExit(f"set BITMAP_FACE_MINUTES to at least {minutes}: it is the hard stop")
    call = settle.spawn(
        quick, name, {"minutes": minutes, **json.loads(options)}, folder, seed, batch
    )
    print(f"started {call.object_id}")


@app.function(timeout=10 * 60, **common)
def perform(name: str, takes: list[dict], folder: str = "") -> list:
    """
    Act takes out: `start` bits (b, s, 128), `who`, `talk`, `guide`, `passes`, `bend`, `seed`, and
    `words` (b, s + n, 3, states), or `rows` (b, s + n, 3) of the recordings' states.
    Dot 2 also takes `clocks` (b, s + n, 4) and `portrait` bits (b, 128).
    """
    import numpy as np
    import torch

    from bitmap_face.direct.model import DirectFace
    from bitmap_face.direct.train import unpack

    model, _ = DirectFace.load(f"{MOUNT}/runs/direct-{name}/direct.pt", "cuda")
    states = load_states(folder) if any("rows" in t for t in takes) else None
    out = []
    for t in takes:
        put = {k: torch.as_tensor(np.asarray(t[k])).cuda() for k in ("start", "who", "talk")}
        rows = torch.as_tensor(t["rows"]).long().cuda() if "rows" in t else None
        put["words"] = states[rows] if rows is not None else torch.as_tensor(t["words"]).cuda()
        ticks = torch.as_tensor(t["clocks"]).cuda().long() if "clocks" in t else None
        shown = unpack(torch.as_tensor(t["portrait"]).cuda()) if "portrait" in t else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            faces = model.roll(
                unpack(put["start"]), put["words"].float(), put["who"].long(), put["talk"].long(),
                t["guide"], t["passes"], t.get("bend", 1.0), torch.Generator("cuda").manual_seed(t["seed"]),
                ticks, shown, t.get("hold", 1.0),
            )  # fmt: skip
        out.append(np.packbits((faces > 0).flatten(2).cpu().numpy(), axis=-1))
    return out


@app.local_entrypoint()
def main(
    name: str, minutes: float = 2.0, model: str = "{}", options: str = "{}", folder: str = "",
    after: str = "",
):  # fmt: skip
    limit = float(os.environ.get("BITMAP_FACE_MINUTES", "5"))
    if minutes > limit:
        raise SystemExit(f"set BITMAP_FACE_MINUTES to at least {minutes}: it is the hard stop")
    call = fit.spawn(
        name, json.loads(model), {"minutes": minutes, **json.loads(options)}, folder, after
    )
    print(f"started {call.object_id}")


@app.function(timeout=10 * 60, **common)
def compare_words(name: str, windows: int = 6144, folder: str = "") -> dict:
    """
    Errors (windows, horizons) of a trained run on held-out people, given their own words,
    words borrowed from elsewhere at the same times, and none. The noise is the same for all.
    """
    import numpy as np
    import torch

    from bitmap_face.direct.model import DirectFace
    from bitmap_face.direct.train import HORIZONS, LATER, Windows
    from bitmap_face.motion.mood import sooner

    data = load_data(folder)
    data["later"] = sooner(data["soon"], LATER, data["start"], data["length"])
    model, _ = DirectFace.load(f"{MOUNT}/runs/direct-{name}/direct.pt", "cuda")
    states, c, batch = load_states(folder), model.cfg.context, 128
    noise, out = torch.Generator("cuda"), {}
    for hear in ("own", "other", "none"):
        held = Windows(data, states, True, model.cfg, "other" if hear == "other" else "own")
        rows = []
        for b in range(windows // batch):
            s = held.draw(batch, np.random.default_rng(b))
            faces, words = s.faces, s.words * (hear != "none")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                told = (words, s.who, s.talk, s.clocks, s.portrait, s.sounds)
                moment = model.read(faces[:, :c], *told)[:, -1]
                errors = []
                for h in HORIZONS:
                    noise.manual_seed(100 * b + h)
                    ahead = torch.full((batch,), h, device="cuda")
                    now = faces[:, c - 1 + h]
                    draws = [
                        model.loss(now, faces[:, c - 1], moment, ahead, noise, s.portrait)
                        for _ in range(6)
                    ]
                    errors.append(torch.stack(draws).mean(0))
            rows.append(torch.stack(errors, 1).float().cpu().numpy())
        out[hear] = np.concatenate(rows)
    return out
