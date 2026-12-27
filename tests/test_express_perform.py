"""A face acting out a reply that is still being written."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_express_chat import _chat, host  # noqa: F401 - host is a fixture

from bitmap_face.direct.clocks import clocks
from bitmap_face.direct.model import DirectConfig, DirectFace
from bitmap_face.express import perform
from bitmap_face.express.host import HFHost
from bitmap_face.express.modal_serve import lines, service
from bitmap_face.express.perform import (
    CODES,
    ITSELF,
    LATER,
    PAUSE,
    RECORD,
    STATE,
    VERSIONS,
    Drawn,
    Listener,
    Moods,
    Performer,
    Script,
    asleep,
    check_past,
    check_portrait,
    pictures,
    unpack,
    version,
)
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.model import MotionConfig, MotionModel
from bitmap_face.motion.mood import STRIDE, Reader, ReaderConfig, frames, louder, sooner
from bitmap_face.motion.words import as_chat, last_tokens, script, spoken_at
from bitmap_face.wide.model import FaceTokenizer

HI = [{"role": "user", "content": "How  are\nyou?"}]
SAY = (
    "Oh, I have been better. The roof fell in on Monday, and the cat has not spoken to me "
    "since then! Still, one gets by; the stars are lovely from bed."
)


@pytest.fixture(autouse=True)
def layer(monkeypatch):
    monkeypatch.setattr(perform, "LAYER", 1)  # the stand-in host has two


@pytest.fixture(scope="module")
def performer() -> Performer:
    torch.manual_seed(0)
    small = MotionConfig(
        context=12, width=16, layers=1, heads=2, code_width=16, code_layers=1, code_heads=2,
        dropout=0.0, moods=7,
    )  # fmt: skip
    versions = {}
    for v in VERSIONS[1:]:
        if "painter" in v:
            tiny = DirectConfig(
                context=60, states=32, width=16, layers=1, heads=2, paint_width=16,
                paint_layers=1, paint_heads=2, strides=2,
            )  # fmt: skip
            shown = v.get("portrait", False)
            tiny = replace(tiny, portrait=shown, clocks=shown, turning=shown)
            painter = DirectFace(tiny).eval()
            versions[v["id"]] = {"painter": painter, "guide": v["guide"], "portrait": shown}
            continue
        reader = Reader(ReaderConfig(words=32, squeeze=4, width=8, ahead=3.0 * v["smooth"]))
        versions[v["id"]] = {
            "motion": MotionModel(small).eval(),
            "reader": reader.eval(),
            "spread": [0.05] * 7,
            "temperature": 1.0,
            "smooth": v["smooth"],
        }
    return Performer(FaceTokenizer().eval(), versions)


def acted(performer, host, say, name="face-3.2", **kw):  # noqa: F811
    pieces = iter(re.findall(r"\s*\S{1,3}", say))  # tokens rarely end where words do
    return list(performer.perform(name, host, HI, pieces, **{"rest": 1.0, "seed": 0, **kw}))


def records(events) -> np.ndarray:
    data = b"".join(base64.b64decode(e["frames"]) for e in events if "frames" in e)
    return np.frombuffer(data, np.uint8).reshape(-1, RECORD)


def test_the_words_are_read_as_they_were_in_training(host: HFHost) -> None:  # noqa: F811
    mine, theirs = SAY.split(), HI[0]["content"].split()
    listener = Listener(host, HI)
    got = torch.cat([listener.theirs, listener.hear(mine[:5]), listener.hear(mine[5:])])
    text, ends = as_chat(mine, spoken_at(mine, 9.0), theirs, spoken_at(theirs))
    tokens = host.tokenize(text)
    whole = host.forward([tokens.ids], [1])[0][0, :, 0]
    rows = last_tokens(np.r_[ends[len(mine) :], ends[: len(mine)]], tokens.offsets)
    assert torch.allclose(got, whole[rows], atol=1e-5)


@pytest.mark.parametrize("name", ["face-2", "face-3.2"])
def test_moods_are_settled_before_the_reply_is_whole(performer, name) -> None:
    v = performer.versions[name]
    theirs, mine = HI[0]["content"].split(), SAY.split()
    states = torch.randn(1 + len(theirs) + len(mine), 32)
    states[0] = 0
    s = script(mine, theirs, lambda t: (range(len(t)), [(i, i + 1) for i in range(len(t))]), 25)
    # The same as `mood.py` makes of the whole script, whose rows have own words first.
    order = [0, *range(1 + len(theirs), len(states)), *range(1, 1 + len(theirs))]
    rows, at = states[order], slice(0, None, STRIDE)
    n = len(s["now"])
    soon = sooner(s["soon"], v["reader"].cfg.ahead)
    who, talk = (torch.as_tensor(s[k][at].astype(np.int64))[None] for k in ("who", "talk"))
    with torch.no_grad():
        guess = v["reader"](rows[s["now"][at]][None], rows[soon[at]][None], who, talk)[0].numpy()
    if v["smooth"]:
        full = frames(guess, n)
    else:
        full = np.stack(
            [np.interp(np.arange(n) / STRIDE, np.arange(len(guess)), c) for c in guess.T], 1
        )
    full = louder(full, np.array(v["spread"]))

    said = {"words": theirs, "states": states[1 : 1 + len(theirs)]}
    moods = Moods(v["reader"], v["spread"], v["smooth"], said)
    seen = 0
    for word, state in zip(mine, states[1 + len(theirs) :]):
        moods.add(word)
        moods.states.append(state[None])
        known = moods.known()
        assert known >= seen
        if known > seen:
            assert np.allclose(moods.read(known)[0], full[:known], atol=1e-5)
        seen = known
    assert seen > 5 * FPS  # most of it, long before the end
    moods.whole = True
    mood, talk = moods.read(n)
    assert np.allclose(mood, full, atol=1e-5) and (talk == s["talk"]).all()
    assert talk[moods.end - 3] and not talk[moods.end :].any()


def test_what_a_dot_hears_is_settled_before_the_reply_is_whole() -> None:
    theirs, mine = HI[0]["content"].split(), SAY.split()
    s = script(mine, theirs, lambda t: (range(len(t)), [(i, i + 1) for i in range(len(t))]), 25)
    n = len(s["now"])
    # Rows as `Script` has them: theirs first, then the reply's.
    order = np.r_[0, np.arange(len(mine)) + 1 + len(theirs), np.arange(len(theirs)) + 1]
    told = Script({"words": theirs, "states": torch.zeros(len(theirs), 32)}, LATER)
    seen = 0
    for word in mine:
        told.add(word)
        known = told.known()
        assert known >= seen
        if not known:
            continue
        now, soon, who, talk = told.tracks(known)
        assert (now == order[s["now"][:known]]).all() and (who == s["who"][:known]).all()
        assert (soon == order[s["soon"][: len(soon)]]).all() and (talk == s["talk"][:known]).all()
        seen = known
    assert 5 * FPS < seen < n


def test_a_dot_goes_on_from_the_pictures_and_a_face_from_a_dot(performer, host) -> None:  # noqa: F811
    painter = performer.versions["dot-1.1"]["painter"]
    began = []
    roll = painter.roll
    painter.roll = lambda start, *a, **k: began.append(start) or roll(start, *a, **k)
    try:
        # Codes that would draw another picture, so it is plain which of the two is used.
        past = records(acted(performer, host, "Well."))[-12:].copy()
        past[:, STATE:] = np.arange(12)[:, None]
        after = records(acted(performer, host, "Well, yes.", "dot-1.1", past=past.tobytes()))
        assert ((began[0][0, -12:].numpy() > 0) == pictures(past.tobytes())).all()
        # Later blocks go on from what was drawn.
        assert ((began[1][0, -5:].numpy() > 0) == pictures(after[:5].tobytes())).all()
        # A page that sends no pictures has them drawn again from the codes.
        acted(performer, host, "Well.", "dot-1.1", past=past[:, :STATE].tobytes())
    finally:
        del painter.roll
    codes, talk, mood = unpack(after.tobytes())
    near = performer.tokenizer.tokenize(torch.as_tensor(pictures(after.tobytes()).copy()))
    assert (codes == near.numpy()).all() and talk.any() and not mood.any()
    assert len(records(acted(performer, host, "Well.", past=after[-12:].tobytes()))) > 10


def test_the_clocks_are_what_they_were_in_training_before_the_reply_is_whole(performer) -> None:
    theirs, mine = HI[0]["content"].split(), SAY.split()
    s = script(mine, theirs, lambda t: (range(len(t)), [(i, i + 1) for i in range(len(t))]), 25)
    whole = clocks(s["now"], s["who"], s["talk"])
    said = {"words": theirs, "states": torch.zeros(len(theirs), 32)}
    past = np.zeros((40, RECORD), np.uint8)
    past[:, STATE:] = np.arange(40)[:, None]
    part = Drawn(performer, performer.versions["dot-2"], past.tobytes(), said, None, ITSELF)
    seen = 0
    for word in mine:
        part.script.add(word)
        known = part.script.known()
        if known <= part.first:
            continue
        part.plan(known)
        got = part.clocks[40 : 40 + known - part.first]
        # Only this message is known here, so what was before it counts as long ago.
        began = np.arange(len(got))[:, None] < 23
        assert ((got == whole[part.first : known]) | (began & (got == 23))).all()
        seen = known
    assert seen > 5 * FPS


def test_a_character_starts_from_its_picture(performer, host) -> None:  # noqa: F811
    robot = bytes(range(128))
    painter = performer.versions["dot-2"]["painter"]
    began = []
    roll = painter.roll
    painter.roll = lambda *a, **k: began.append((a[0], k["portrait"])) or roll(*a, **k)
    act = partial(acted, performer, host, "Well.", "dot-2")

    def first(**kw):
        began.clear()
        out = records(act(**kw))
        start, shown = began[0]
        assert np.packbits(shown[0].numpy() > 0).tobytes() == kw.get("portrait", ITSELF)
        return np.packbits(start[0].numpy() > 0, axis=-1).reshape(-1, 128), out

    try:
        start, after = first(portrait=robot)
        assert [x.tobytes() for x in start] == [robot]
        assert len(began[1][0][0]) == 6  # and grows from there
        assert [x.tobytes() for x in first()[0]] == [ITSELF]
        # The picture again and again, as a page shows it, is still one picture.
        still = (bytes(STATE) + robot) * 30
        assert [x.tobytes() for x in first(portrait=robot, past=still)[0]] == [robot]
        after = np.tile(after, (9, 1))[:120]
        after[:, STATE:] = np.arange(120)[:, None]
        moved = still + after[:5].tobytes()
        start, _ = first(portrait=robot, past=moved)
        assert start[0].tobytes() == robot and (start[1:] == after[:5, STATE:]).all()
        assert len(first(portrait=robot, past=after.tobytes())[0]) == painter.cfg.context
    finally:
        del painter.roll


def test_a_character_sits_quietly_from_its_picture_on(performer) -> None:
    quiet = records(performer.sit("dot-2", ITSELF, 2.0, seed=0))
    assert len(quiet) == 2 * FPS and not unpack(quiet.tobytes())[1].any()
    with pytest.raises(ValueError):
        next(performer.sit("dot-1.1", ITSELF))


def test_only_a_picture_is_a_portrait() -> None:
    assert check_portrait(None) is None
    assert check_portrait(base64.b64encode(ITSELF).decode()) == ITSELF
    for bad in ("", "?", 7, base64.b64encode(ITSELF[1:]).decode()):
        with pytest.raises(ValueError):
            check_portrait(bad)


def test_every_way_of_acting_says_the_same_words(performer, host) -> None:  # noqa: F811
    said = [
        [w for e in acted(performer, host, SAY, v) for w, _ in e.get("words", [])]
        for v in ("face-3.2", "dot-1.1", "dot-2")
    ]
    assert said[0] == said[1] == said[2] and "".join(said[1]) == SAY


@pytest.mark.parametrize("name", ["face-3.2", "dot-1.1", "dot-2"])
def test_a_reply_comes_with_its_words_at_their_times(performer, host, name) -> None:  # noqa: F811
    say = "Oh.\n\nI see 🙂 now"
    events = acted(performer, host, say, name)
    assert [w for e in events for w, _ in e.get("words", [])] == [
        "Oh.",
        "\n\nI",
        " see",
        " 🙂",
        " now",
    ]
    first, said, ended = 0, [], None
    for e in events:
        if "spoken" in e:
            assert ended is None
            ended = first
            continue
        said += [first + at for _, at in e["words"]]
        first += len(records([e]))
    times = (spoken_at(say.split(), PAUSE)[:, 0] * FPS).round()
    assert np.abs(np.array(said) - times).max() <= 1
    assert ended is not None and said[-1] < ended <= first - 10


def test_frames_are_sent_before_the_reply_is_whole(performer, host) -> None:  # noqa: F811
    read = 0

    def pieces():
        nonlocal read
        for word in SAY.split():
            read += 1
            yield word + " "

    events = performer.perform("face-3.2", host, HI, pieces(), rest=0, seed=0)
    assert "frames" in next(events) and read < len(SAY.split()) - 3


def test_a_face_goes_on_from_the_state_it_is_given(performer, host) -> None:  # noqa: F811
    before = records(acted(performer, host, "Well."))
    past = before[-12:, :STATE].tobytes()
    codes, talk, mood = unpack(past)
    assert codes.shape == (12, CODES) and set(talk) <= {0, 1} and np.abs(mood).max() <= 3.5
    held = performer.versions["face-2"]["motion"].cfg.held
    after = records(acted(performer, host, "Well.", "face-2", past=past))
    assert (after[:, held] == codes[-1, held]).all()
    # The mood is handed over, not dropped.
    assert np.abs(unpack(after[:1, :STATE].tobytes())[2][0] - mood[-1]).max() < 0.02


def test_only_a_past_the_model_can_use_is_let_in() -> None:
    whole = base64.b64encode(bytes(3 * RECORD)).decode()
    assert len(check_past(whole, 3)) == 3 * RECORD
    with pytest.raises(ValueError):
        check_past(whole, 2)
    good = base64.b64encode(bytes(3 * STATE)).decode()
    assert check_past(None, 5) is None and len(check_past(good, 3)) == 3 * STATE
    for bad in (good[:-4], "", "?", 7, [good]):
        with pytest.raises(ValueError):
            check_past(bad, 3)
    with pytest.raises(ValueError):
        check_past(good, 2)


def test_the_versions_are_well_formed() -> None:
    assert VERSIONS[0]["kind"] == "labels"  # what a page that names none gets
    assert len({v["id"] for v in VERSIONS}) == len({v["name"] for v in VERSIONS}) == len(VERSIONS)
    assert version("face-3.2")["was"] == "mixture_ahead"
    with pytest.raises(ValueError):
        version("face-9")


def test_the_app_shows_the_face_asleep() -> None:
    source = Path(__file__).parents[1] / "app" / "src" / "lib" / "asleep.ts"
    bits = np.packbits(asleep().astype(bool)).tobytes()
    assert base64.b64encode(bits).decode() in source.read_text()


def test_a_performance_ends_like_any_other_reply(performer, host, monkeypatch) -> None:  # noqa: F811
    c = _chat(host)
    monkeypatch.setattr(performer, "perform", partial(performer.perform, rest=0.5))
    monkeypatch.setattr(c, "write", lambda *a, **k: iter([("Hi ", None), ("you.", None)]))
    events = [json.loads(line) for line in lines(c.act(performer, "face-3", HI, limit=2))]
    done = [e for e in events if "done" in e]
    assert len(done) == 1 and done[0]["tokens"] == 2 and done[0]["cut"] is True
    assert "frames" in events[-1]  # and then it rests
    monkeypatch.setattr(c, "write", lambda *a, **k: iter([]))
    assert [set(e) for e in c.act(performer, "face-3", HI)] == [
        {"done", "tokens", "seconds", "cut"}
    ]

    def broken(*a, **k):
        yield "One ", None
        raise RuntimeError("no model")

    monkeypatch.setattr(c, "write", broken)
    got = []
    with pytest.raises(RuntimeError):
        got.extend(c.act(performer, "face-3", HI))
    assert not got or "no model" in got[-1]["error"]


def test_the_service_speaks_every_version(performer, host, monkeypatch) -> None:  # noqa: F811
    pytest.importorskip("httpx")
    monkeypatch.setattr("bitmap_face.express.chat.MAX_NEW_TOKENS", 12)
    client = pytest.importorskip("fastapi.testclient").TestClient(service(_chat(host), performer))
    monkeypatch.setattr(performer, "perform", partial(performer.perform, rest=0.5))
    opening = base64.b64decode(client.post("/wake").json()["opening"])
    assert opening == performer.opening and len(opening) == 150 * RECORD
    past = base64.b64encode(opening[:STATE]).decode()
    ask = lambda **kw: client.post("/chat", json={"messages": HI, **kw})
    assert "frame" in json.loads(ask().text.splitlines()[0])
    for v in VERSIONS[1:]:
        said = [json.loads(x) for x in ask(version=v["id"], past=past).text.splitlines()]
        assert "done" in {k for e in said for k in e}
    for bad in ({"version": "face-9"}, {"past": "?"}, {"messages": []}, {"portrait": "?"}):
        assert ask(**bad).status_code == 400
    monkeypatch.setattr(performer, "sit", partial(performer.sit, seconds=1.0))
    who = {"version": "dot-2", "portrait": base64.b64encode(ITSELF).decode()}
    quiet = [json.loads(x) for x in client.post("/sit", json=who).text.splitlines()]
    assert len(records(quiet)) == FPS
    for bad in (who | {"version": "dot-1.1"}, who | {"portrait": None}, {}, []):
        assert client.post("/sit", json=bad).status_code == 400


def test_a_dots_pictures_get_their_codes_wherever_the_tokenizer_is() -> None:
    # Nothing is computed on "meta", but a constant left on the CPU fails there as on a GPU.
    away = FaceTokenizer().to("meta")
    assert away.tokenize(torch.zeros(3, 32, 32, device="meta")).shape == (3, CODES)
