"""
Build the page a person watches a sample on: one HTML file, no server.

    python -m bitmap_face.directed.review --out review.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bitmap_face.directed.drawings import DRAWINGS
from bitmap_face.directed.score import DATA, library, read_scores

TEMPLATE = Path(__file__).with_name("review.html")


def build(scores_path: Path = DATA / "sample.txt") -> str:
    scores = read_scores(scores_path)
    used = {f for s in scores for f in s.faces()} | {d.name for d in DRAWINGS}
    data = {
        "faces": {n: "".join(f["hex"]) for n, f in library().items() if n in used},
        "drawings": [{"name": d.name, "description": d.description} for d in DRAWINGS],
        "scores": [s.record() for s in scores],
    }
    # "<" is escaped so that no reply can close the script tag it sits in.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace("__DATA__", payload)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the page for reviewing directed faces.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(build())


if __name__ == "__main__":
    main()
