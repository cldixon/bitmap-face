"""
Asking a teacher model for span labels, and not trusting the answer.

GoEmotions says what a whole comment feels like. The head needs more than
that: *where* in a reply the state changes, the chat states no emotion dataset
has, and cues like "about to joke". A stronger model can label that, a span at
a time. This module is the two ends of that exchange and nothing in between:

- the prompt (`templates/teacher_*.md`, rendered here), which shows the text as
  numbered words and asks for spans over word numbers in one strict JSON shape;
- the parser, which turns a response into `labels.Span`s or says exactly what
  is wrong with it.

It does not call a model. Whoever does can pass `RESPONSE_SCHEMA` to an API
that enforces JSON schemas, and should still run the parser: a schema cannot
say "spans must not overlap" or "end is at most the number of words".

Words, not tokens. A teacher cannot see the host model's tokenizer and counts
characters badly, but it can read `[12]word`. `spans_to_tokens` moves word
spans onto any tokenizer's character offsets afterwards.

The parser is tolerant about packaging and strict about content. A code fence
or a sentence of preamble around the object is forgiven, because models do
that and nothing is lost by unwrapping it. Inside the object nothing is
forgiven or repaired: an unknown label, an overlap, an out-of-range index, a
missing or extra key each reject the whole response, since a "repaired" label
is a guess presented as supervision.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from bitmap_face.express.labels import (
    BY_NAME,
    CUE_BY_NAME,
    CUE_NAMES,
    CUES,
    LABELS,
    TEACHING_LABELS,
    Span,
    span_problems,
)

TEMPLATES = Path(__file__).resolve().parent / "templates"

#: Responses longer than this are refused unread. A full labelling of a long
#: reply is a few kilobytes.
MAX_RESPONSE_CHARS = 200_000

SPAN_KEYS = ("start", "end", "emotion", "intensity", "cue")

#: The response as a JSON Schema, for APIs that can enforce one.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "spans": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 1},
                    "emotion": {"type": "string", "enum": list(LABELS)},
                    "intensity": {"type": "number", "minimum": 0, "maximum": 1},
                    "cue": {
                        "anyOf": [{"type": "null"}, {"type": "string", "enum": list(CUE_NAMES)}]
                    },
                },
                "required": list(SPAN_KEYS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["spans"],
    "additionalProperties": False,
}


# -- the prompt ---------------------------------------------------------------


@cache
def _environment() -> Environment:
    # The same settings as bitmap_face.prompts, for the same reasons: a missing
    # variable is a loud failure, and partials keep their trailing newline.
    return Environment(
        loader=FileSystemLoader(TEMPLATES),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


@dataclass(frozen=True)
class Word:
    """A whitespace-delimited run of text, by character offsets: text[start:end]."""

    start: int
    end: int


def words(text: str) -> list[Word]:
    return [Word(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def numbered(text: str) -> str:
    """`[0]Oh [1]no, [2]I'm ...` -- the text as the teacher sees it. Line breaks are kept."""
    ws = words(text)
    out: list[str] = []
    for i, w in enumerate(ws):
        if i:
            between = text[ws[i - 1].end : w.start]
            out.append("\n" if "\n" in between else " ")
        out.append(f"[{i}]{text[w.start : w.end]}")
    return "".join(out)


def system_prompt() -> str:
    return (
        _environment().get_template("teacher_system.md").render(labels=TEACHING_LABELS, cues=CUES)
    )


def user_prompt(text: str) -> str:
    n = len(words(text))
    if n == 0:
        raise ValueError("nothing to label: the text has no words")
    return _environment().get_template("teacher_user.md").render(n=n, numbered=numbered(text))


def retry_prompt(problems: Sequence[str]) -> str:
    """What to send back after a rejected answer: the parser's complaints, verbatim."""
    return _environment().get_template("teacher_retry.md").render(problems=list(problems))


# -- the parser ---------------------------------------------------------------


class TeacherFormatError(ValueError):
    """A response that cannot be used. `problems` lists every reason found."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class _Reject(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _Reject(f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_constants(name: str) -> Any:
    raise _Reject(f"{name} is not a JSON number")


_DECODER = json.JSONDecoder(object_pairs_hook=_no_duplicates, parse_constant=_no_constants)


def _find_object(response: str) -> dict[str, Any]:
    """
    The one JSON object in the response that has a "spans" key.

    Tried at every "{" in turn, so a code fence, a sentence of preamble or a
    trailing remark does not matter. Two such objects is an error: there is no
    principled way to choose between a model's first answer and its second
    thought.
    """
    found: list[dict[str, Any]] = []
    reasons: list[str] = []
    at = response.find("{")
    while at != -1:
        try:
            value, end = _DECODER.raw_decode(response, at)
        except _Reject as e:
            reasons.append(str(e))
            at = response.find("{", at + 1)
            continue
        except (json.JSONDecodeError, RecursionError):
            at = response.find("{", at + 1)
            continue
        if isinstance(value, dict) and "spans" in value:
            found.append(value)
        at = response.find("{", end)
    if len(found) > 1:
        raise TeacherFormatError([f'found {len(found)} JSON objects with "spans"; expected one'])
    if not found:
        if reasons:
            raise TeacherFormatError(sorted(set(reasons)))
        raise TeacherFormatError(['no JSON object with a "spans" key found'])
    return found[0]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _name(v: Any, known: dict[str, Any]) -> str | None:
    """A label or cue name, forgiving case and surrounding space only."""
    if not isinstance(v, str):
        return None
    cleaned = " ".join(v.strip().lower().split())
    return cleaned if cleaned in known else None


def parse_response(response: str, n_words: int) -> list[Span]:
    """
    A teacher's response -> spans over word numbers, in order.

    Raises TeacherFormatError listing every problem. Never returns a partial
    or repaired labelling: either every span is valid and they are consistent
    with each other and with `n_words`, or nothing is returned.
    """
    if not isinstance(response, str):
        raise TeacherFormatError([f"response must be text, got {type(response).__name__}"])
    if len(response) > MAX_RESPONSE_CHARS:
        raise TeacherFormatError([f"response is over {MAX_RESPONSE_CHARS} characters"])

    obj = _find_object(response)
    problems: list[str] = []
    extra = sorted(set(obj) - {"spans"})
    if extra:
        problems.append(f"unexpected top-level keys: {', '.join(extra)}")
    raw = obj["spans"]
    if not isinstance(raw, list):
        raise TeacherFormatError(problems + ['"spans" must be a list'])

    spans: list[Span] = []
    for i, item in enumerate(raw):
        where = f"span {i}"
        if not isinstance(item, dict):
            problems.append(f"{where}: must be an object")
            continue
        missing = [k for k in SPAN_KEYS if k not in item]
        unknown = sorted(set(item) - set(SPAN_KEYS))
        if missing:
            problems.append(f"{where}: missing {', '.join(missing)}")
        if unknown:
            problems.append(f"{where}: unexpected keys: {', '.join(unknown)}")
        if missing or unknown:
            continue

        ok = True
        for key in ("start", "end"):
            if not _is_int(item[key]):
                problems.append(f"{where}: {key} must be an integer, got {item[key]!r}")
                ok = False
        emotion = _name(item["emotion"], BY_NAME)
        if emotion is None:
            problems.append(f"{where}: unknown emotion {item['emotion']!r}")
            ok = False
        if not _is_number(item["intensity"]) or not 0 <= item["intensity"] <= 1:
            problems.append(
                f"{where}: intensity must be a number from 0 to 1, got {item['intensity']!r}"
            )
            ok = False
        cue = None
        if item["cue"] is not None:
            cue = _name(item["cue"], CUE_BY_NAME)
            if cue is None:
                problems.append(f"{where}: unknown cue {item['cue']!r}")
                ok = False
        if ok:
            assert emotion is not None
            spans.append(Span(item["start"], item["end"], emotion, float(item["intensity"]), cue))

    # Ranges and overlaps are only meaningful once every span is individually
    # sound; the indices in these messages then match the response's own order.
    if not problems:
        problems.extend(span_problems(spans, n_words))
    if problems:
        raise TeacherFormatError(problems)
    return sorted(spans, key=lambda s: s.start)


def try_parse(response: str, n_words: int) -> tuple[list[Span] | None, list[str]]:
    """`parse_response` without the exception: (spans, []) or (None, problems)."""
    try:
        return parse_response(response, n_words), []
    except TeacherFormatError as e:
        return None, e.problems


# -- words -> tokens ----------------------------------------------------------


def spans_to_tokens(
    spans: Sequence[Span], text: str, token_offsets: Sequence[tuple[int, int]]
) -> list[Span]:
    """
    Move spans from word numbers onto a tokenizer's tokens.

    `token_offsets[i]` is the (start, end) character range of token i in
    `text`, as a fast tokenizer's offset mapping gives it. A token belongs to
    the span containing its first non-space character, so a token that carries
    its leading space (" sorry") lands with its word, and a word split into
    several tokens stays whole. Tokens with no characters (specials) or only
    whitespace belong to no span. A span no token lands in is dropped.
    """
    ws = words(text)
    problems = span_problems(spans, len(ws))
    if problems:
        raise ValueError("; ".join(problems))
    ordered = sorted(spans, key=lambda s: s.start)
    ranges = [(ws[s.start].start, ws[s.end - 1].end) for s in ordered]

    members: list[list[int]] = [[] for _ in ordered]
    k = 0
    last = -1
    for i, (a, b) in enumerate(token_offsets):
        if not 0 <= a <= b <= len(text):
            raise ValueError(f"token {i}: offsets ({a}, {b}) are outside the text")
        pos = next((c for c in range(a, b) if not text[c].isspace()), None)
        if pos is None:
            continue
        if pos < last:
            raise ValueError(f"token {i}: offsets go backwards")
        last = pos
        while k < len(ranges) and ranges[k][1] <= pos:
            k += 1
        if k < len(ranges) and ranges[k][0] <= pos:
            members[k].append(i)
    return [
        Span(m[0], m[-1] + 1, s.emotion, s.intensity, s.cue) for s, m in zip(ordered, members) if m
    ]
