"""
A teacher's answer becomes training data without a person reading it, so the
parser is the only reviewer. These are canned responses of the kinds models
actually produce: the right thing, the right thing in a wrapper, and a range of
wrong things that each have to be refused rather than repaired.
"""

import json

import pytest

from bitmap_face.express import labels as L
from bitmap_face.express import teacher as T
from bitmap_face.express.labels import Span

TEXT = "Oh no, I'm so sorry to hear that. Let me take a look at the logs."
N = len(T.words(TEXT))  # 16

GOOD = {
    "spans": [
        {"start": 0, "end": 8, "emotion": "sympathetic", "intensity": 0.7, "cue": None},
        {"start": 8, "end": 16, "emotion": "determined", "intensity": 0.4, "cue": None},
    ]
}
GOOD_SPANS = [Span(0, 8, "sympathetic", 0.7), Span(8, 16, "determined", 0.4)]


def span(**kw) -> dict:
    return {"start": 0, "end": 3, "emotion": "joy", "intensity": 0.5, "cue": None} | kw


def response(*spans: dict) -> str:
    return json.dumps({"spans": list(spans)})


# -- the prompt ---------------------------------------------------------------


def test_words_and_numbering() -> None:
    assert N == 16
    ws = T.words(TEXT)
    assert TEXT[ws[0].start : ws[0].end] == "Oh" and TEXT[ws[-1].start : ws[-1].end] == "logs."
    assert T.numbered("Oh no,  I'm\nsorry") == "[0]Oh [1]no, [2]I'm\n[3]sorry"
    assert T.words("   ") == []


def test_system_prompt_offers_every_label_and_cue_and_the_exact_format() -> None:
    system = T.system_prompt()
    for t in L.TEACHING_LABELS:
        assert f'- "{t.name}": {t.description}\n' in system
    for c in L.CUES:
        assert f'- "{c.name}": {c.description}\n' in system
    # face32 names that are not teaching labels must not be offered
    for gone in ("laughing", "crying", "furious", "adoring"):
        assert f'"{gone}"' not in system
    assert "{{" not in system and "{%" not in system
    # the example in the prompt is itself an acceptable answer
    example = next(line for line in system.splitlines() if line.startswith('{"spans"'))
    assert T.parse_response(example, 10) == [Span(0, 4, "sympathetic", 0.6)]


def test_user_prompt_states_the_word_count() -> None:
    user = T.user_prompt(TEXT)
    assert "16 words, numbered 0 to 15" in user and "at most 16" in user
    assert "[0]Oh [1]no," in user and "[15]logs." in user
    assert "1 word, numbered 0 to 0" in T.user_prompt("Hi")
    with pytest.raises(ValueError):
        T.user_prompt("  \n ")


def test_retry_prompt_carries_the_problems() -> None:
    _, problems = T.try_parse(response(span(emotion="happy")), N)
    retry = T.retry_prompt(problems)
    assert "unknown emotion 'happy'" in retry


def test_schema_and_parser_agree_on_the_names() -> None:
    item = T.RESPONSE_SCHEMA["properties"]["spans"]["items"]
    assert item["properties"]["emotion"]["enum"] == list(L.LABELS)
    assert item["required"] == list(T.SPAN_KEYS)
    assert set(item["properties"]) == set(T.SPAN_KEYS)


# -- good responses -----------------------------------------------------------


@pytest.mark.parametrize(
    "wrap",
    [
        lambda j: j,
        lambda j: f"\n\n  {j}  \n",
        lambda j: f"```json\n{j}\n```",
        lambda j: f"```\n{j}\n```\n",
        lambda j: f"Here are the spans:\n\n{j}\n\nLet me know if you want changes.",
        lambda j: f"I considered {{sadness}} first, but:\n{j}",
    ],
    ids=["bare", "whitespace", "json-fence", "plain-fence", "prose-around", "braces-in-prose"],
)
@pytest.mark.parametrize("indent", [None, 2])
def test_good_responses_are_accepted_whatever_they_are_wrapped_in(wrap, indent) -> None:
    assert T.parse_response(wrap(json.dumps(GOOD, indent=indent)), N) == GOOD_SPANS


def test_no_spans_is_a_valid_answer() -> None:
    assert T.parse_response('{"spans": []}', N) == []


def test_spans_are_returned_in_order_with_gaps_left_alone() -> None:
    out = T.parse_response(response(span(start=9, end=12), span(start=1, end=4, cue="wink")), N)
    assert out == [Span(1, 4, "joy", 0.5, "wink"), Span(9, 12, "joy", 0.5)]


def test_case_and_spacing_of_names_are_forgiven_and_integers_as_intensity() -> None:
    out = T.parse_response(response(span(emotion=" Joy ", cue="About  to joke", intensity=1)), N)
    assert out == [Span(0, 3, "joy", 1.0, "about to joke")]
    assert isinstance(out[0].intensity, float)


def test_parsed_spans_feed_track() -> None:
    assert L.track(T.parse_response(json.dumps(GOOD), N), N).shape == (N, 26)


# -- bad responses ------------------------------------------------------------

BAD = {
    "empty": ("", "no JSON object"),
    "refusal": ("I can't label this text.", "no JSON object"),
    "truncated": ('{"spans": [{"start": 0, "end": 3, "emotion": "joy", "intens', "no JSON object"),
    "a list, not an object": (json.dumps(GOOD["spans"]), "no JSON object"),
    "wrong top-level key": ('{"labels": []}', "no JSON object"),
    "single quotes": ("{'spans': []}", "no JSON object"),
    "trailing comma": ('{"spans": [],}', "no JSON object"),
    "spans not a list": ('{"spans": {"start": 0}}', "must be a list"),
    "spans null": ('{"spans": null}', "must be a list"),
    "extra top-level key": ('{"spans": [], "notes": "tricky"}', "unexpected top-level keys: notes"),
    "two answers": ('{"spans": []}\nActually:\n{"spans": []}', "found 2 JSON objects"),
    "span is a list": ('{"spans": [[0, 3, "joy", 0.5, null]]}', "span 0: must be an object"),
    "missing cue": (
        '{"spans": [{"start": 0, "end": 3, "emotion": "joy", "intensity": 0.5}]}',
        "span 0: missing cue",
    ),
    "missing several": ('{"spans": [{"start": 0}]}', "missing end, emotion, intensity, cue"),
    "extra span key": (response(span(text="Oh no,")), "span 0: unexpected keys: text"),
    "duplicate key": (
        '{"spans": [{"start": 0, "start": 2, "end": 3, "emotion": "joy", "intensity": 0.5, "cue": null}]}',
        "duplicate key 'start'",
    ),
    "face32 name, not a teaching label": (
        response(span(emotion="happy")),
        "unknown emotion 'happy'",
    ),
    "goemotions name": (response(span(emotion="gratitude")), "unknown emotion 'gratitude'"),
    "two emotions": (response(span(emotion="joy, amused")), "unknown emotion"),
    "emotion a list": (response(span(emotion=["joy"])), "unknown emotion"),
    "emotion null": (response(span(emotion=None)), "unknown emotion"),
    "unknown cue": (response(span(cue="sarcastic")), "unknown cue 'sarcastic'"),
    "cue empty string": (response(span(cue="")), "unknown cue ''"),
    "cue a number": (response(span(cue=1)), "unknown cue 1"),
    "intensity over 1": (response(span(intensity=7)), "intensity must be a number from 0 to 1"),
    "intensity negative": (response(span(intensity=-0.1)), "intensity must be"),
    "intensity a string": (response(span(intensity="0.5")), "intensity must be"),
    "intensity a word": (response(span(intensity="high")), "intensity must be"),
    "intensity null": (response(span(intensity=None)), "intensity must be"),
    "intensity a bool": (response(span(intensity=True)), "intensity must be"),
    "intensity NaN": (
        '{"spans": [{"start": 0, "end": 3, "emotion": "joy", "intensity": NaN, "cue": null}]}',
        "NaN is not a JSON number",
    ),
    "intensity Infinity": (
        '{"spans": [{"start": 0, "end": 3, "emotion": "joy", "intensity": Infinity, "cue": null}]}',
        "Infinity is not a JSON number",
    ),
    "float index": (response(span(start=0.0)), "start must be an integer"),
    "string index": (response(span(end="3")), "end must be an integer"),
    "bool index": (response(span(start=False)), "start must be an integer"),
    "negative start": (response(span(start=-1)), "needs 0 <= start < end <= 16"),
    "empty span": (response(span(start=3, end=3)), "needs 0 <= start < end <= 16"),
    "backwards span": (response(span(start=5, end=2)), "needs 0 <= start < end <= 16"),
    "past the end": (response(span(start=10, end=17)), "needs 0 <= start < end <= 16"),
    "inclusive end off by one": (
        response(span(start=0, end=16), span(start=16, end=17)),
        "got [16, 17)",
    ),
    "overlap": (
        response(span(start=0, end=5), span(start=4, end=8)),
        "span 0 [0, 5) overlaps span 1",
    ),
    "overlap out of order": (response(span(start=4, end=8), span(start=0, end=5)), "overlaps"),
    "same span twice": (response(span(), span()), "overlaps"),
    "one bad among good": (
        response(span(), span(start=3, end=6, emotion="meh")),
        "span 1: unknown emotion",
    ),
}


@pytest.mark.parametrize("name", list(BAD))
def test_bad_responses_are_rejected_with_the_reason(name: str) -> None:
    text, fragment = BAD[name]
    with pytest.raises(T.TeacherFormatError) as caught:
        T.parse_response(text, N)
    assert any(fragment in p for p in caught.value.problems), caught.value.problems
    spans, problems = T.try_parse(text, N)
    assert spans is None and problems == caught.value.problems


def test_every_problem_is_reported_at_once() -> None:
    text = response(span(emotion="happy", intensity=3, cue="x"), span(start="a"))
    _, problems = T.try_parse(text, N)
    assert len(problems) == 4


def test_non_text_and_oversized_responses_are_refused() -> None:
    for junk in (None, 5, b'{"spans": []}', {"spans": []}):
        assert T.try_parse(junk, N)[0] is None  # type: ignore[arg-type]
    huge = '{"spans": []}' + " " * T.MAX_RESPONSE_CHARS
    assert "characters" in T.try_parse(huge, N)[1][0]


def test_hostile_nesting_does_not_crash_the_parser() -> None:
    deep = '{"spans": ' + "[" * 50_000 + "]" * 50_000 + "}"
    assert T.try_parse(deep, N)[0] is None
    assert T.try_parse("{" * 20_000, N)[0] is None


def test_the_same_response_is_judged_against_the_text_it_was_for() -> None:
    assert T.try_parse(json.dumps(GOOD), 16)[0] == GOOD_SPANS
    assert T.try_parse(json.dumps(GOOD), 15)[0] is None


# -- words -> tokens ----------------------------------------------------------


def offsets(text: str, pieces: list[str]) -> list[tuple[int, int]]:
    out, at = [], 0
    for p in pieces:
        assert text.startswith(p, at), (p, text[at:])
        out.append((at, at + len(p)))
        at += len(p)
    assert at == len(text)
    return out


def test_word_spans_move_onto_tokens_that_carry_their_leading_space() -> None:
    text = "I am so sorry, unbelievably sorry."
    #        0 1  2  3      4            5
    pieces = ["I", " am", " so", " sorry", ",", " un", "believ", "ably", " sorry", "."]
    spans = [Span(0, 2, "neutral", 0.0), Span(2, 4, "sympathetic", 0.6), Span(4, 6, "sadness", 0.8)]
    out = T.spans_to_tokens(spans, text, offsets(text, pieces))
    assert out == [
        Span(0, 2, "neutral", 0.0),
        Span(2, 5, "sympathetic", 0.6),  # " so", " sorry", ","
        Span(5, 10, "sadness", 0.8),  # the split word stays whole
    ]
    L.validate_spans(out, len(pieces))


def test_special_and_whitespace_tokens_and_gaps() -> None:
    text = "well\n\nthat is funny"
    toks = [(0, 0), (0, 4), (4, 6), (6, 10), (10, 13), (13, 19), (19, 19)]  # bos, ..., eos
    out = T.spans_to_tokens([Span(3, 4, "amused", 0.5, "wink")], text, toks)
    assert out == [Span(5, 6, "amused", 0.5, "wink")]
    # a span whose words no token starts in is dropped, not invented
    assert T.spans_to_tokens([Span(0, 1, "joy")], text, [(6, 19)]) == []


def test_bad_offsets_and_bad_spans_are_refused() -> None:
    with pytest.raises(ValueError, match="outside the text"):
        T.spans_to_tokens([Span(0, 1, "joy")], "hi there", [(0, 99)])
    with pytest.raises(ValueError, match="backwards"):
        T.spans_to_tokens([Span(0, 1, "joy")], "hi there", [(3, 8), (0, 2)])
    with pytest.raises(ValueError, match="<= 2"):
        T.spans_to_tokens([Span(0, 3, "joy")], "hi there", [(0, 2)])
