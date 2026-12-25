"""A face acting out a reply that is still being written."""

from __future__ import annotations

import base64
import json
import re
from functools import partial
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_express_chat import _chat, host  # noqa: F401 - host is a fixture

from bitmap_face.express import perform
from bitmap_face.express.host import HFHost
from bitmap_face.express.modal_serve import lines, service
from bitmap_face.express.perform import (
    CODES,
    PAUSE,
    RECORD,
    STATE,
    VERSIONS,
    Listener,
    Moods,
    Performer,
    asleep,
    check_past,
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


def test_a_reply_comes_with_its_words_at_their_times(performer, host) -> None:  # noqa: F811
    say = "Oh.\n\nI see 🙂 now"
    events = acted(performer, host, say)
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
    for bad in ({"version": "face-9"}, {"past": "?"}, {"messages": []}):
        assert ask(**bad).status_code == 400
