"""
The real experiment, on Modal: cache a Hugging Face host over GoEmotions, train the head.

    modal run bitmap_face/express/modal_app.py --model Qwen/Qwen3.5-2B \\
        --limit 64 --dev-limit 64 --epochs 1 --message "..."     # the smoke run: cents
    modal run bitmap_face/express/modal_app.py --model Qwen/Qwen3.5-2B --reduce 256

Run it from the repository root. Install the client with `uv tool install modal`; it reads MODAL_TOKEN_ID and
MODAL_TOKEN_SECRET, or `modal token new`. Behind an HTTPS proxy it needs
`modal[api-proxy-support]`.

Three functions, one volume between them:

    cache_states   GPU. Loads the model in float16, writes train and dev caches
                   to the volume. Roughly 4 GB per cached layer per million
                   tokens at width 2,048 -- GoEmotions train is about a million
                   -- so three layers is ~12 GB; `--reduce 256` makes it ~1.5.
    train_head     CPU (the head is 1.3 M parameters and the states are already
                   computed). Writes the result JSON and the head checkpoint to
                   the volume and returns both.
    chat           GPU, only with --message. The model answers, the new head
                   reads it, and a track for web/face32/track.html comes back.

The model's weights are kept on the volume too, so they are downloaded once.

**Cost.** A container is billed while it is up, so nothing here is left up: each
function is stopped after TIMEOUT_MINUTES whatever it is doing, a container goes
two seconds after its call returns, there is never more than one of each, and
failures are not retried. The full run needs a longer limit than the default:
`BITMAP_FACE_TIMEOUT_MINUTES=40 modal run ...`; it took about 25 minutes and $0.16.

`modal` is imported only if it is installed, so importing this module -- and
the rest of the package -- never needs it. `plan` and the `_run_*` functions are
plain Python and are what the tests exercise.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

APP_NAME = "bitmap-face-head"
VOLUME_NAME = "bitmap-face-states"
MOUNT = "/vol"
#: Installed in the image: the versions uv.lock had when this was last run.
PACKAGES = ("torch==2.15.0", "transformers==5.27.1", "numpy", "jinja2", "scikit-learn")
TIMEOUT_MINUTES = int(os.environ.get("BITMAP_FACE_TIMEOUT_MINUTES", "15"))
GPU = "T4"  # 16 GB: a 2B model in float16 is ~4 GB


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def parse_layers(text: str | None) -> list[int] | None:
    """`"9,19,28"` -> [9, 19, 28]; empty means `host.default_layers`."""
    return [int(x) for x in text.split(",") if x.strip()] if text else None


def plan(
    model: str,
    *,
    layers: str | None = None,
    reduce: int = 0,
    limit: int = 0,
    dev_limit: int = 0,
    root: str = MOUNT,
) -> dict[str, Any]:
    """Where everything for one (model, layers, reduction) goes on the volume."""
    name = slug(model) + ("-L" + slug(layers) if layers else "")
    name += f"-r{reduce}" if reduce else ""
    base = Path(root)

    def size(n: int) -> str:
        return f"-{n}" if n else ""

    return {
        "name": name,
        "goemotions": str(base / "datasets"),
        "train": str(base / "states" / name / ("train" + size(limit))),
        "dev": str(base / "states" / name / ("dev" + size(dev_limit))),
        "run": str(base / "runs" / (name + size(limit))),
    }


def _run_cache(
    host_spec: str,
    where: dict[str, Any],
    *,
    layers: str | None,
    reduce: int,
    limit: int,
    dev_limit: int = 0,
    dtype: str = "float16",
    batch_size: int = 32,
) -> dict:
    """Build both caches if they are missing. Returns their meta, by split."""
    os.environ["BITMAP_FACE_CACHE"] = where["goemotions"]
    from bitmap_face.express import cache
    from bitmap_face.express.host import make_host

    kwargs = {"dtype": dtype} if host_spec.startswith("hf:") else {}
    host = None
    metas = {}
    for split, n in (("train", limit or None), ("dev", dev_limit or None)):
        out = Path(where[split])
        if not (out / "meta.json").exists():
            host = host or make_host(host_spec, **kwargs)
            # Built on local disk and copied: texts are cached longest first, so
            # the writes are scattered, which a network volume is slow at.
            with tempfile.TemporaryDirectory() as scratch:
                built = Path(scratch)
                cache.build(
                    host,
                    cache.goemotions_items(split, n),
                    built,
                    layers=parse_layers(layers),
                    reduce=(reduce, 0) if reduce else None,
                    batch_size=batch_size,
                    source=f"goemotions-{split}",
                    progress=lambda line: print(line, flush=True),
                )
                out.mkdir(parents=True, exist_ok=True)
                # meta.json last: it is what says the cache is whole.
                for name in ("states.npy", "index.npy", "examples.jsonl", "meta.json"):
                    shutil.copyfile(built / name, out / name)
        metas[split] = cache.StateCache(out).meta
    return metas


def _run_train(where: dict[str, Any], *, epochs: int, device: str = "auto", **overrides) -> dict:
    """Train on the cached states and write result.json and head.pt under the run directory."""
    from bitmap_face.express import train

    cfg = train.TrainConfig(epochs=epochs, device=device, **overrides)
    run = Path(where["run"])
    _, result = train.run_cached(
        Path(where["train"]), Path(where["dev"]), cfg, save=run / "head.pt"
    )
    run.mkdir(parents=True, exist_ok=True)
    (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(train.summary(result), flush=True)
    return result


def _run_chat(where: dict[str, Any], message: str, *, dtype: str = "float16", **options) -> dict:
    """One reply from the host and the face the run's head gives it, as a track."""
    from bitmap_face.express.chat import Chat

    return Chat.load(Path(where["run"]) / "head.pt", dtype=dtype).track(message, **options)


try:  # pragma: no cover - only with modal installed
    import modal  # ty: ignore[unresolved-import]
except ImportError:  # the package, and the tests, must import without it
    modal = None

if modal is not None:  # pragma: no cover - needs a Modal account
    # An older workspace defaults to an image builder this client refuses to use.
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    _MAPPER = "data/face32/mapper.pt"  # knobs -> latent, which chat needs
    _VERSIONS = "bitmap_face/express/versions.json"

    def with_package(base: modal.Image) -> modal.Image:
        """An image plus this repository's code; mounted, so it goes on last."""
        # The package looks for data/ beside itself, and it is mounted at /root.
        # Relative to the repository, where `modal run` is run from: inside a
        # container this file is /root/modal_app.py and has no repository above it.
        # Only .py files come with the source.
        image = base.add_local_python_source("bitmap_face")
        for path in (_MAPPER, _VERSIONS):
            image = image.add_local_file(path, f"/root/{path}")
        return image

    base_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*PACKAGES)
        .env({"HF_HOME": f"{MOUNT}/huggingface"})
    )
    image = with_package(base_image)
    limits = {
        "image": image,
        "volumes": {MOUNT: volume},
        "timeout": TIMEOUT_MINUTES * 60,
        "scaledown_window": 2,
        "max_containers": 1,
        "retries": 0,
    }

    @app.function(gpu=GPU, memory=8192, **limits)
    def cache_states(where: dict, model: str, layers: str, reduce: int, sizes: dict) -> dict:
        # A gated model would also need secrets=[modal.Secret.from_name(...)]
        # carrying HF_TOKEN on the decorator above; public models do not.
        metas = _run_cache(f"hf:{model}", where, layers=layers or None, reduce=reduce, **sizes)
        volume.commit()
        return metas

    # The states are read into memory (~11 GB for the full set at three layers):
    # batches are drawn at random, and random reads from a volume are slow.
    @app.function(cpu=4, memory=16384, **limits)
    def train_head(where: dict, epochs: int, options: dict) -> tuple[dict, bytes]:
        volume.reload()
        result = _run_train(where, epochs=epochs, **options)
        volume.commit()
        return result, (Path(where["run"]) / "head.pt").read_bytes()

    @app.function(gpu=GPU, memory=8192, **limits)
    def chat(where: dict, message: str, note: str) -> dict:
        volume.reload()
        return _run_chat(where, message, note=note)

    @app.local_entrypoint()
    def main(
        model: str,
        layers: str = "",
        reduce: int = 0,
        limit: int = 0,
        dev_limit: int = 0,
        epochs: int = 6,
        dropout: float = 0.1,
        class_balance: float = 0.0,
        message: str = "",
        note: str = "",
        out: str = "data/express/cache/modal",
    ):
        sizes = {"limit": limit, "dev_limit": dev_limit}
        where = plan(model, layers=layers or None, reduce=reduce, **sizes)
        metas = cache_states.remote(where, model, layers, reduce, sizes)
        for split, meta in metas.items():
            print(
                f"{split}: {meta['n_tokens']} tokens, layers {meta['layers']} x {meta['width']}, "
                f"{meta['bytes'] / 1e9:.2f} GB, {meta['seconds']}s"
            )
        result, head = train_head.remote(
            where, epochs, {"dropout": dropout, "class_balance": class_balance}
        )
        scores = result.get("dev_comments", {})
        print(f"macro-F1 {scores.get('macro_f1')}  micro-F1 {scores.get('micro_f1')}")

        here = Path(out) / Path(where["run"]).name
        here.mkdir(parents=True, exist_ok=True)
        (here / "head.pt").write_bytes(head)
        (here / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if message:
            track = chat.remote(where, message, note)
            (here / "track.json").write_text(json.dumps(track, separators=(",", ":")) + "\n")
            print(f"> {message}\n{track['text']}")
        print(f"wrote {here}; also on volume {VOLUME_NAME} at {where['run']}")
