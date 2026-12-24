"""
Scores: a reply with the face written into it.

    {worried:50} Let me check... {idea} oh, {happy:75} found it.

A mark in braces puts a face up, and it stays up until the next mark. The mark
goes on the word where the face should *change*, not the word it is about, so
anticipation is something the director writes rather than a constant shift
applied afterwards. The first mark is the face already showing before any text:
the reaction to what the person said.

A face is one of the keyframes, `name:intensity` with intensity 25, 50, 75 or
100, or `neutral`; or a drawing from `drawings.py` by its bare name. Marking the
text in place, rather than listing spans over numbered words, leaves nothing to
count and so nothing to miscount.

    python -m bitmap_face.directed.score      # data/directed/*.txt -> sample.jsonl, faces.jsonl
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from bitmap_face.bitmap import draw, hex_from_bits
from bitmap_face.directed.drawings import DRAWINGS
from bitmap_face.face32.vocab import ROOT, keyframes

DATA = ROOT / "data" / "directed"

MARK = re.compile(r"\{([^{}]*)\}\s*")


class ScoreError(ValueError):
    """A score that cannot be used, with every reason found."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Beat:
    at: int  # character in the text where this face goes up
    face: str


@dataclass(frozen=True)
class Score:
    id: str
    prompt: str
    text: str
    opening: str  # the face before the first token
    beats: tuple[Beat, ...]
    author: str  # who wrote the text; the direction is always the teacher's

    def face_at(self, char: int) -> str:
        face = self.opening
        for b in self.beats:
            if b.at > char:
                break
            face = b.face
        return face

    def faces(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys([self.opening, *(b.face for b in self.beats)]))

    def for_tokens(self, offsets: Sequence[tuple[int, int]]) -> list[str]:
        """
        The face for each token, from a tokenizer's (start, end) character offsets.

        A token takes the face at its first non-space character, so " sorry"
        goes with its word. A token with no characters of its own keeps the
        face of the one before.
        """
        out: list[str] = []
        for a, b in offsets:
            if not 0 <= a <= b <= len(self.text):
                raise ValueError(f"offsets ({a}, {b}) are outside the text")
            at = next((c for c in range(a, b) if not self.text[c].isspace()), None)
            out.append(self.face_at(at) if at is not None else out[-1] if out else self.opening)
        return out

    def record(self) -> dict:
        return {
            "id": self.id,
            "author": self.author,
            "prompt": self.prompt,
            "text": self.text,
            "opening": self.opening,
            "beats": [{"at": b.at, "face": b.face} for b in self.beats],
        }


@cache
def library() -> dict[str, dict]:
    """Every face a score may use, by the name a score uses for it."""
    out: dict[str, dict] = {}
    for f in keyframes():
        name = f.label if f.label == "neutral" else f"{f.label}:{round(f.intensity * 100)}"
        out[name] = {"face": name, "kind": "keyframe", "hex": hex_from_bits(f.bits.tolist())}
    for d in DRAWINGS:
        rows = d.bits.tolist()
        out[d.name] = {
            "face": d.name,
            "kind": "drawing",
            "description": d.description,
            "hex": hex_from_bits(rows),
            "grid": draw(rows),
        }
    return out


def parse(marked: str, *, id: str, prompt: str, author: str) -> Score:
    """A marked-up reply -> a Score. Raises ScoreError listing every problem; repairs nothing."""
    problems: list[str] = []
    marks: list[Beat] = []
    text = ""
    last = 0
    marked = marked.strip()
    for m in MARK.finditer(marked):
        text += marked[last : m.start()]
        last = m.end()
        name = m.group(1).strip()
        if name not in library():
            problems.append(f"unknown face {name!r}")
        if text and not text[-1].isspace():
            problems.append(f"mark {{{name}}} is inside a word")
        if len(marks) > 1 and marks[-1].at == len(text):
            problems.append(f"two marks on one word at {{{name}}}")
        if marks and marks[-1].face == name:
            problems.append(f"{{{name}}} is already up")
        marks.append(Beat(len(text), name))
    text += marked[last:]
    if "{" in text or "}" in text:
        problems.append("unbalanced brace")
    if not text.strip():
        problems.append("no text")
    if not marks or marks[0].at != 0:
        problems.append("the first mark must come before the text")
    if marks and marks[-1].at >= len(text):
        problems.append("the last mark has no text after it")
    if problems:
        raise ScoreError(problems)
    return Score(id, prompt, text, marks[0].face, tuple(marks[1:]), author)


def read_scores(path: Path) -> list[Score]:
    """
    Scores from a text file. Each is a block:

        # id
        by: who wrote the reply
        > the prompt
        the marked-up reply
    """
    out: list[Score] = []
    problems: list[str] = []
    for block in re.split(r"^# ", path.read_text(), flags=re.MULTILINE)[1:]:
        m = re.fullmatch(r"(\S+)\nby: (.+)\n> (.+)\n(.+)", block.strip(), flags=re.DOTALL)
        if not m or "\n" in m[2] or "\n" in m[3]:
            problems.append(f"malformed block: {block[:40]!r}")
            continue
        try:
            out.append(parse(m[4], id=m[1], author=m[2], prompt=m[3]))
        except ScoreError as e:
            problems += [f"{m[1]}: {p}" for p in e.problems]
    ids = [s.id for s in out]
    problems += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    if problems:
        raise ScoreError(problems)
    return out


def _write(path: Path, records: Sequence[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def main() -> None:
    scores = read_scores(DATA / "sample.txt")
    _write(DATA / "sample.jsonl", [s.record() for s in scores])
    _write(DATA / "faces.jsonl", list(library().values()))
    used = {f for s in scores for f in s.faces()}
    drawn = {d.name for d in DRAWINGS}
    print(
        f"{len(scores)} replies, {sum(len(s.beats) + 1 for s in scores)} beats, "
        f"{len(used)} different faces ({len(used & drawn)} of {len(drawn)} new drawings)"
    )


if __name__ == "__main__":
    main()
