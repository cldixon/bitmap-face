import json

import pytest

np = pytest.importorskip("numpy")

from bitmap_face.bitmap import bits_from_grid, bits_from_hex
from bitmap_face.directed import review
from bitmap_face.directed.drawings import DRAWINGS
from bitmap_face.directed.score import DATA, ScoreError, library, parse, read_scores
from bitmap_face.face32.vocab import keyframes


def score(marked):
    return parse(marked, id="t", prompt="p", author="a")


def test_marks_come_out_of_the_text():
    s = score("{sad:50} Oh no. {happy:75} Wait, {idea} yes!")
    assert s.text == "Oh no. Wait, yes!"
    assert s.opening == "sad:50"
    assert [(s.text[b.at :].split()[0], b.face) for b in s.beats] == [
        ("Wait,", "happy:75"),
        ("yes!", "idea"),
    ]


def test_an_opening_face_can_be_replaced_on_the_first_word():
    s = score("{surprised:75} {happy:75} Yes!")
    assert (s.opening, s.face_at(0)) == ("surprised:75", "happy:75")


@pytest.mark.parametrize(
    "marked, problem",
    [
        ("{glum:50} Oh.", "unknown face"),
        ("{sad:60} Oh.", "unknown face"),
        ("Oh. {sad:50} No.", "first mark"),
        ("{sad:50} Oh. {happy:50}", "no text after"),
        ("{sad:50} Oh. {sad:50} No.", "already up"),
        ("{sad:50} O{happy:50}h.", "inside a word"),
        ("{sad:50} Oh. {happy:50} {idea} No.", "two marks"),
        ("{sad:50} Oh. {happy:50 No.", "unbalanced"),
        ("{sad:50}", "no text"),
    ],
)
def test_a_bad_score_is_refused_with_a_reason(marked, problem):
    with pytest.raises(ScoreError, match=problem):
        score(marked)


def test_tokens_take_the_face_of_their_first_letter():
    s = score("{neutral} Oh {happy:50} happy day")
    #        "Oh"    " hap"  "py"    " "     "day"   end
    offs = [(0, 2), (2, 6), (6, 8), (8, 9), (9, 12), (12, 12)]
    assert s.for_tokens(offs) == ["neutral"] + ["happy:50"] * 5


def test_drawings_are_whole_faces_and_all_different():
    seen = {f.bits.tobytes() for f in keyframes()}
    for d in DRAWINGS:
        assert d.bits.shape == (32, 32) and set(np.unique(d.bits)) == {0, 1}
        assert d.bits.tobytes() not in seen, d.name
        seen.add(d.bits.tobytes())


def test_committed_files_match_their_sources():
    scores = read_scores(DATA / "sample.txt")
    lines = (DATA / "sample.jsonl").read_text().splitlines()
    assert [json.loads(x) for x in lines] == [s.record() for s in scores]
    faces = [json.loads(x) for x in (DATA / "faces.jsonl").read_text().splitlines()]
    assert faces == list(library().values())
    for f in faces:
        bits = bits_from_hex(f["hex"], 32)
        assert len(bits) == 32
        if "grid" in f:
            assert bits_from_grid(f["grid"], 32) == bits


def test_review_page_carries_every_face_it_shows():
    page = review.build()
    data = json.loads(page.split('id="data">')[1].split("</script>")[0])
    for s in data["scores"]:
        for name in [s["opening"], *(b["face"] for b in s["beats"])]:
            assert len(data["faces"][name]) == 256
