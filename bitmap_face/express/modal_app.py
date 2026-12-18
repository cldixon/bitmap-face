"""
The real experiment, on Modal: cache a Hugging Face host over GoEmotions, train the head.

**This file has never been run.** There was no Modal token and no route to the
Hugging Face hub where it was written. It is deliberately thin -- everything it
calls (`HFHost`, `cache.build`, `train.run_cached`) is ordinary code that is
tested on a CPU with a tiny host -- but the Modal calls themselves are written
from the documented API and nothing more. Expect to fix something on first
contact; the likeliest places are marked.

The model is a parameter with no default. The target is a ~2B Qwen, but its hub
id could not be checked from here, and a guessed id in a default would look
like knowledge:

    modal run bitmap_face/express/modal_app.py --model <hub-repo-id>
    modal run bitmap_face/express/modal_app.py --model <hub-repo-id> --layers 9,19,28 --reduce 256

Two steps, two functions, one volume between them:

    cache_states   GPU. Loads the model in float16, writes train and dev caches
                   to the volume. Roughly 4 GB per cached layer per million
                   tokens at width 2,048 -- GoEmotions train is about a million
                   -- so three layers is ~12 GB; `--reduce 256` makes it ~1.5.
    train_head     CPU by default (the head is 1.3 M parameters and the states
                   are already computed). Writes the result JSON and the head
                   checkpoint to the volume and returns the result.

Fetch results with `modal volume get bitmap-face-states runs/<name>/result.json`.

`modal` is imported only if it is installed, so importing this module -- and
the rest of the package -- never needs it. `plan` and the two `_run_*`
functions are plain Python and are what the tests exercise.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

APP_NAME = "bitmap-face-head"
VOLUME_NAME = "bitmap-face-states"
MOUNT = "/vol"
#: Installed in the image. Unpinned on purpose: nothing here was run against
#: any particular version, so a pin would claim a compatibility nobody checked.
PACKAGES = ("torch", "transformers", "numpy", "jinja2")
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
    root: str = MOUNT,
) -> dict[str, Any]:
    """Where everything for one (model, layers, reduction) goes on the volume."""
    name = slug(model) + ("-L" + slug(layers) if layers else "")
    name += f"-r{reduce}" if reduce else ""
    base = Path(root)
    return {
        "name": name,
        "goemotions": str(base / "datasets"),
        "train": str(base / "states" / name / ("train" + (f"-{limit}" if limit else ""))),
        "dev": str(base / "states" / name / "dev"),
        "run": str(base / "runs" / name),
    }


def _run_cache(
    host_spec: str,
    where: dict[str, Any],
    *,
    layers: str | None,
    reduce: int,
    limit: int,
    dtype: str = "float16",
    batch_size: int = 32,
) -> dict:
    """Build both caches if they are missing. Returns their meta, by split."""
    import os

    os.environ["BITMAP_FACE_CACHE"] = where["goemotions"]
    from bitmap_face.express import cache
    from bitmap_face.express.host import make_host

    kwargs = {"dtype": dtype} if host_spec.startswith("hf:") else {}
    host = None
    metas = {}
    for split, n in (("train", limit or None), ("dev", None)):
        out = Path(where[split])
        if not (out / "meta.json").exists():
            host = host or make_host(host_spec, **kwargs)
            cache.build(
                host,
                cache.goemotions_items(split, n),
                out,
                layers=parse_layers(layers),
                reduce=(reduce, 0) if reduce else None,
                batch_size=batch_size,
                source=f"goemotions-{split}",
                progress=lambda line: print(line, flush=True),
            )
        metas[split] = cache.StateCache(out).meta
    return metas


def _run_train(where: dict[str, Any], *, epochs: int, device: str = "auto", **overrides) -> dict:
    """Train on the cached states and write result.json and head.pt under the run directory."""
    import json

    from bitmap_face.express import train

    cfg = train.TrainConfig(epochs=epochs, device=device, **overrides)
    run = Path(where["run"])
    _, result = train.run_cached(
        Path(where["train"]), Path(where["dev"]), cfg, save=run / "head.pt", in_memory=False
    )
    run.mkdir(parents=True, exist_ok=True)
    (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(train.summary(result), flush=True)
    return result


try:  # pragma: no cover - only with modal installed
    import modal  # ty: ignore[unresolved-import]
except ImportError:  # the package, and the tests, must import without it
    modal = None

if modal is not None:  # pragma: no cover - never run; see the module docstring
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*PACKAGES)
        # UNVERIFIED: ships this repository's package into the image. Older
        # Modal clients spell it `modal.Mount.from_local_python_packages`.
        .add_local_python_source("bitmap_face")
    )

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=3 * 60 * 60)
    def cache_states(model: str, layers: str = "", reduce: int = 0, limit: int = 0) -> dict:
        # A gated model would also need secrets=[modal.Secret.from_name(...)]
        # carrying HF_TOKEN on the decorator above; public models do not.
        where = plan(model, layers=layers or None, reduce=reduce, limit=limit)
        metas = _run_cache(f"hf:{model}", where, layers=layers or None, reduce=reduce, limit=limit)
        volume.commit()
        return metas

    @app.function(image=image, volumes={MOUNT: volume}, cpu=8, memory=32768, timeout=3 * 60 * 60)
    def train_head(
        model: str, layers: str = "", reduce: int = 0, limit: int = 0, epochs: int = 6
    ) -> dict:
        where = plan(model, layers=layers or None, reduce=reduce, limit=limit)
        result = _run_train(where, epochs=epochs)
        volume.commit()
        return result

    @app.local_entrypoint()
    def main(model: str, layers: str = "", reduce: int = 0, limit: int = 0, epochs: int = 6):
        metas = cache_states.remote(model, layers, reduce, limit)
        for split, meta in metas.items():
            print(
                f"{split}: {meta['n_tokens']} tokens, layers {meta['layers']} x {meta['width']}, "
                f"{meta['bytes'] / 1e9:.2f} GB"
            )
        result = train_head.remote(model, layers, reduce, limit, epochs)
        scores = result.get("dev_comments", {})
        print(f"macro-F1 {scores.get('macro_f1')}  micro-F1 {scores.get('micro_f1')}")
        print(f"volume {VOLUME_NAME}: {plan(model, layers=layers or None, reduce=reduce)['run']}")
