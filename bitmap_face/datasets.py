"""
Send examples to the chat app's Datasets page.

    export FACE_CHAT_URL=https://...  ANNOTATIONS_KEY=...
    python -m bitmap_face.datasets examples.json

The file is {dataset id: [example, ...]}, with the ids and the parts of an example that
app/src/lib/datasets.ts lists. What is sent replaces that dataset's old examples, and
datasets that are not in the file keep theirs.

Sending makes them public at once: anyone can read /api/datasets/ and an id without the
password, also for an id that no page shows. The examples show parts of recordings and lines
that are other people's, with credit on the page, so the file stays out of this repository.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def request(id: str, examples: list[dict]) -> urllib.request.Request:
    return urllib.request.Request(
        os.environ["FACE_CHAT_URL"].rstrip("/") + "/api/datasets/" + id,
        data=json.dumps(examples, separators=(",", ":")).encode(),
        headers={
            "authorization": "Bearer " + os.environ["ANNOTATIONS_KEY"],
            "content-type": "application/json",
        },
        method="PUT",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("file", type=Path)
    for id, examples in json.loads(p.parse_args().file.read_text()).items():
        try:
            with urllib.request.urlopen(request(id, examples), timeout=120):
                print(f"{id}: {len(examples)} examples")
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{id}: {e.code}: {e.read().decode(errors='replace')}") from None


if __name__ == "__main__":
    main()
