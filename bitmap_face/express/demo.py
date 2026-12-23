"""
Export a face track for a text, as JSON the browser can play.

`web/face32/track.html` plays these: it reveals the text a token at a time and
hands each token's knobs to the existing `FacePlayer`, so what is on screen is
text driving the face through the same decoder as everything else.

A track is per-token: the head's mixture summarised (top label, its
probability, intensity, cue), the 26 knobs after the slew limit, and the
16-number latent the mapper makes of them. Two sources:

    --head PATH      a trained head reads the host named in its checkpoint
    --planted        a planted text and a head trained on planted texts, on the
                     spot (a few seconds): the markers are visible in the text
                     and the face turns on them, `lookahead` tokens before the
                     span they announce

The second is a picture of the mechanism, not of understanding: the "text" is
filler words and markers. The first is only as good as its host.

    python -m bitmap_face.express.demo --head HEAD.pt --text "..." --out web/face32/tracks/NAME.json
    python -m bitmap_face.express.demo --planted --out web/face32/tracks/planted.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from bitmap_face.express import cache, planted, train
from bitmap_face.express.head import FaceHead, FaceStream, latents, load_head
from bitmap_face.express.host import Host, make_host
from bitmap_face.express.labels import CUE_NAMES, DEFAULT_MAX_STEP, LABELS, Span, track

TRACKS = cache.data.ROOT / "web" / "face32" / "tracks"
VERSION = 1


def _frame(knobs: np.ndarray, **extra) -> dict:
    """
    One token's frame. The latent is the mapper's for the knobs *as written*:
    eight knobs are switches at 0.5, and a knob that rounds across that line in
    the JSON would otherwise sit beside a latent drawn from its other side.
    """
    written = np.round(knobs.astype(np.float64), 4).astype(np.float32)
    return {
        **extra,
        "knobs": [round(float(v), 4) for v in written],
        "latent": [round(float(v), 4) for v in latents(written[None])[0]],
    }


def utf16_offsets(text: str, offsets: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Character offsets as a browser counts them.

    JavaScript slices strings in UTF-16 units, where an emoji is two, so one
    emoji would shift every later token of a track by a character.
    """
    at = [0]
    for c in text:
        at.append(at[-1] + (2 if ord(c) > 0xFFFF else 1))
    return [(at[a], at[b]) for a, b in offsets]


def next_frame(stream: FaceStream, states: torch.Tensor) -> tuple[dict, np.ndarray]:
    """Push one token's (layers, width) states; its frame, and its knobs unrounded."""
    knobs, _ = stream.push(states)
    out = stream.output
    assert out is not None
    mixture = out.mixture.numpy()
    top = int(mixture.argmax())
    frame = _frame(
        knobs,
        label=LABELS[top],
        p=round(float(mixture[top]), 3),
        intensity=round(float(out.intensity), 3),
        cue=(None, *CUE_NAMES)[int(out.cue_logits.argmax())],
    )
    return frame, knobs


def head_track(
    head: FaceHead,
    host: Host,
    text: str,
    *,
    layers: Sequence[int],
    reduce: tuple[int, int] | None = None,
    lookahead: int | None = None,
    spans: Sequence[Span] | None = None,
    max_step: float | None = DEFAULT_MAX_STEP,
    ms_per_token: int = 220,
    note: str = "",
) -> dict:
    """
    Run host and head over `text` one token at a time -- through `FaceStream`,
    the same path a live model would use -- and return the track as a dict.

    `spans` (over the host's tokens) are optional ground truth: they are
    written into the track so the page can show where the labelled spans are,
    and the knob error against `labels.track` is recorded.
    """
    tokens = host.tokenize(text)
    if len(tokens) == 0:
        raise ValueError("the text has no tokens")
    states, _ = cache.host_states(host, [tokens.ids], layers, reduce)
    stream = FaceStream(head, max_step=max_step)
    frames, drawn = [], []
    for t in range(len(tokens)):
        frame, knobs = next_frame(stream, states[0, t])
        drawn.append(knobs)
        frames.append(frame)
    result = {
        "version": VERSION,
        "kind": "face32-track",
        "source": "head",
        "note": note,
        "text": text,
        "host": host.name,
        "layers": list(layers),
        "lookahead": lookahead,
        "ms_per_token": ms_per_token,
        "tokens": [{"start": a, "end": b} for a, b in utf16_offsets(text, tokens.offsets)],
        "frames": frames,
    }
    if spans is not None:
        result["spans"] = [s.as_dict() for s in spans]
        if lookahead is not None:
            wanted = track(spans, len(tokens), lookahead)
            result["knob_mae_vs_track"] = round(float(np.abs(np.stack(drawn) - wanted).mean()), 4)
    return result


def from_checkpoint(path: Path, text: str, **kwargs) -> dict:
    head, meta = load_head(path)
    host = make_host(meta["host"])
    reduce = tuple(meta["reduce"]) if meta.get("reduce") else None
    return head_track(
        head,
        host,
        text,
        layers=meta["layers"],
        reduce=reduce,
        lookahead=meta.get("lookahead"),
        **kwargs,
    )


def planted_track(lookahead: int = 4, seed: int = 0, **kwargs) -> dict:
    """Train a head on planted texts (seconds) and export one it has not seen."""
    cfg = train.TrainConfig(lookahead=lookahead, epochs=10, batch_size=16, lr=3e-3, seed=seed)
    host_spec = "tiny:64x2"
    head, result = train.run_planted(cfg, host=host_spec, say=None)
    host = make_host(host_spec)
    item = planted.items(1, lookahead=lookahead, seed=seed + 777, words=(40, 40))[0]
    assert item.spans is not None
    accuracy = result["dev_tokens"]["label_accuracy"]
    return head_track(
        head,
        host,
        item.text,
        layers=result["layers"],
        lookahead=lookahead,
        spans=item.spans,  # one word is one token for planted texts
        note=(
            f"Planted text: zz-words announce a span {lookahead} tokens before it starts and "
            f"zzend announces its end. Head trained on 720 such texts behind a random "
            f"TinyHost; {accuracy:.1%} token accuracy on held-out texts."
        ),
        **kwargs,
    )


def write(result: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    index = out.parent / "index.json"
    names = sorted(p.stem for p in out.parent.glob("*.json") if p.name != "index.json")
    index.write_text(json.dumps(names) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export a per-token face track for web/face32.")
    ap.add_argument("--head", type=Path, help="a checkpoint written by train.py --save")
    ap.add_argument("--text", help="the text to read (with --head)")
    ap.add_argument("--planted", action="store_true", help="planted text, head trained on the spot")
    ap.add_argument("--lookahead", type=int, default=4, help="for --planted")
    ap.add_argument("--note", default="")
    ap.add_argument("--ms-per-token", type=int, default=220)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(4)
    if args.planted:
        result = planted_track(args.lookahead, ms_per_token=args.ms_per_token)
    elif args.head and args.text:
        result = from_checkpoint(
            args.head, args.text, note=args.note, ms_per_token=args.ms_per_token
        )
    else:
        ap.error("give --planted, or --head and --text")
    write(result, args.out)
    said = " ".join(f"{f['label']}:{f['intensity']}" for f in result["frames"][:12])
    print(f"{len(result['frames'])} tokens -> {args.out}\n  {said} ...")


if __name__ == "__main__":
    main()
