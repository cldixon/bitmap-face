"""
Put performances in front of a person, and fetch what they thought of them.

    export FACE_CHAT_URL=https://...  ANNOTATIONS_KEY=...
    python -m bitmap_face.annotations push lines.jsonl
    python -m bitmap_face.annotations pull answers.jsonl              # safe to learn from
    python -m bitmap_face.annotations pull test.jsonl --set test      # only for comparing models

A row of `lines.jsonl` is one exchange and its performances; `row` makes one. The app
(app/server/annotations.ts) refuses to change a line or clip it already has, so pushing a
file again only adds what is new.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

BATCH_BYTES = 8 * 1024 * 1024  # the app takes 16 MB at a time


def row(
    id: str,
    set: str,
    source: str,
    user: str,
    reply: str,
    said: Sequence[float],
    fps: float,
    clips: Iterable[dict],
    feeling: str | None = None,
) -> dict:
    """
    One line. `said` is when each word of the reply starts, in seconds from the first frame.
    A clip is {"id", "made_by", "frames"} and anything else worth getting back later;
    `frames` are bytes, 128 a frame, as np.packbits gives for (n, 1024) booleans, true = ink.
    """
    if len(said) != len(reply.split(" ")):
        raise ValueError(f"{id}: {len(reply.split(' '))} words but {len(said)} times")
    packed = [{**c, "frames": base64.b64encode(c["frames"]).decode()} for c in clips]
    out = {"id": id, "set": set, "source": source, "user": user, "reply": reply}
    out |= {"said": list(said), "fps": fps}
    return out | ({"feeling": feeling} if feeling else {}) | {"clips": packed}


def batches(rows: Iterable[str], size: int = BATCH_BYTES) -> Iterator[bytes]:
    """JSON lines -> JSON arrays of at most `size` bytes, unless one row is longer."""
    held: list[bytes] = []
    for r in rows:
        if not (line := r.strip().encode()):
            continue
        if held and sum(map(len, held)) + len(held) + len(line) + 2 > size:
            yield b"[" + b",".join(held) + b"]"
            held = []
        held.append(line)
    if held:
        yield b"[" + b",".join(held) + b"]"


def call(path: str, body: bytes | None = None) -> bytes:
    request = urllib.request.Request(
        os.environ["FACE_CHAT_URL"].rstrip("/") + "/api/annotate/" + path,
        data=body,
        headers={
            "authorization": "Bearer " + os.environ["ANNOTATIONS_KEY"],
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{e.code}: {e.read().decode(errors='replace')}") from None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    push = sub.add_parser("push")
    push.add_argument("file", type=Path)
    pull = sub.add_parser("pull")
    pull.add_argument("file", type=Path)
    pull.add_argument("--set", choices=("train", "test"), default="train")
    a = p.parse_args()
    if a.do == "push":
        total = {"lines": 0, "clips": 0}
        with a.file.open() as f:
            for batch in batches(f):
                for k, n in json.loads(call("lines", batch)).items():
                    total[k] += n
        print(f"added {total['lines']} lines and {total['clips']} clips")
    else:
        found = call(f"export?set={a.set}")
        a.file.write_bytes(found)
        print(f"{found.count(b'\n')} answers")


if __name__ == "__main__":
    main()
