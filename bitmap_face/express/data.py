"""
GoEmotions: 58k Reddit comments, 27 emotions plus neutral, Apache 2.0.

Demszky et al., "GoEmotions: A Dataset of Fine-Grained Emotions" (ACL 2020).
The official copy is the `goemotions/` folder of the google-research GitHub
repository; the train/dev/test split the paper reports on is three TSVs under
`data/`, 43,410 / 5,426 / 5,427 comments, each line

    text <TAB> comma-separated label ids <TAB> comment id

with ids indexing `emotions.txt`. (The larger rater-level CSVs live on
storage.googleapis.com; nothing here needs them.)

The files are fetched once into a cache directory that git ignores and are
never committed. They are somebody else's text from the internet, so they are
handled as data and nothing else: each download is size-capped and checked
against a pinned SHA-256, and the parser splits on tabs and converts integers
-- no csv dialects, no pickles, nothing evaluated.

    python -m bitmap_face.express.data        # fetch, verify, print a summary
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from bitmap_face.express.labels import GOEMOTIONS

ROOT = Path(__file__).resolve().parents[2]

BASE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
)
LICENSE = "Apache-2.0"

#: name -> (sha256, lines). Pinned from the official files as fetched on
#: 2026-12-17; they have not changed since the paper. A mismatch means the
#: upstream moved or the download was tampered with, and either way the
#: baseline numbers would no longer be about the same data.
FILES: dict[str, tuple[str, int]] = {
    "train.tsv": ("1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5", 43410),
    "dev.tsv": ("575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62", 5426),
    "test.tsv": ("0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4", 5427),
    "emotions.txt": ("45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89", 28),
}
SPLITS = ("train", "dev", "test")
MAX_BYTES = 16 * 1024 * 1024  # the largest file is 3.5 MB


class DataError(RuntimeError):
    """The dataset is missing, altered, or not in the format described above."""


@dataclass(frozen=True)
class Example:
    text: str
    labels: tuple[int, ...]  # indices into labels.GOEMOTIONS
    id: str


def cache_dir() -> Path:
    """Where downloads go. `BITMAP_FACE_CACHE` moves it; the default is gitignored."""
    override = os.environ.get("BITMAP_FACE_CACHE")
    base = Path(override) if override else ROOT / "data" / "express" / "cache"
    return base / "goemotions"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            total = 0
            while block := response.read(1 << 16):
                total += len(block)
                if total > MAX_BYTES:
                    raise DataError(f"{url} is larger than {MAX_BYTES} bytes; refusing it")
                out.write(block)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def fetch(directory: Path | None = None, *, download: bool = True) -> Path:
    """
    Make sure every file is in the cache and matches its pinned hash.

    Returns the directory. With `download=False` nothing touches the network
    and a missing file is an error -- which is what tests want.
    """
    directory = directory or cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    for name, (digest, _) in FILES.items():
        path = directory / name
        if not path.exists():
            if not download:
                raise DataError(
                    f"{path} is not cached; run `python -m bitmap_face.express.data` to fetch it"
                )
            _download(f"{BASE_URL}/{name}", path)
        found = _sha256(path)
        if found != digest:
            raise DataError(
                f"{path} has SHA-256 {found}, expected {digest}. Delete it to fetch again; "
                "if it still differs, the upstream file has changed."
            )
    return directory


def parse_tsv(path: Path, n_labels: int = len(GOEMOTIONS)) -> list[Example]:
    """
    One Example per line: text, label ids, comment id, separated by tabs.

    Strict on purpose. A line that is not exactly three fields, or carries a
    label id that is not an integer in range, stops the parse with its line
    number rather than being skipped: a silently shorter training set is worse
    than no training set.
    """
    out: list[Example] = []
    with path.open(encoding="utf-8", newline="") as f:
        for number, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 3:
                raise DataError(f"{path.name}:{number}: expected 3 fields, found {len(fields)}")
            text, ids, comment_id = fields
            try:
                labels = tuple(sorted({int(x) for x in ids.split(",")}))
            except ValueError:
                raise DataError(f"{path.name}:{number}: label ids are not integers") from None
            if not labels or labels[0] < 0 or labels[-1] >= n_labels:
                raise DataError(f"{path.name}:{number}: label ids outside 0..{n_labels - 1}")
            if not text.strip():
                raise DataError(f"{path.name}:{number}: empty text")
            out.append(Example(text, labels, comment_id))
    return out


def read_label_names(path: Path) -> tuple[str, ...]:
    return tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line)


def load(split: str, directory: Path | None = None, *, download: bool = True) -> list[Example]:
    """The official `train`, `dev` or `test` split, fetching it first if need be."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    directory = fetch(directory, download=download)
    names = read_label_names(directory / "emotions.txt")
    if names != GOEMOTIONS:
        raise DataError("emotions.txt does not match labels.GOEMOTIONS; label ids would be wrong")
    examples = parse_tsv(directory / f"{split}.tsv")
    expected = FILES[f"{split}.tsv"][1]
    if len(examples) != expected:
        raise DataError(f"{split}: parsed {len(examples)} examples, expected {expected}")
    return examples


def main() -> None:
    directory = fetch()
    print(f"GoEmotions ({LICENSE}) cached in {directory}")
    for split in SPLITS:
        examples = load(split, directory, download=False)
        counts = Counter(i for e in examples for i in e.labels)
        multi = sum(len(e.labels) > 1 for e in examples)
        top = ", ".join(f"{GOEMOTIONS[i]} {n}" for i, n in counts.most_common(4))
        print(f"  {split:<5} {len(examples):>6} comments, {multi:>5} multi-label; {top}")


if __name__ == "__main__":
    main()
