import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from bitmap_face.motion.knobs import MOVING
from bitmap_face.motion.model import MotionConfig, MotionModel
from bitmap_face.motion.mood import (
    MOOD,
    Reader,
    ReaderConfig,
    felt,
    fit_reader,
    moods,
    sooner,
    strong,
)
from bitmap_face.motion.words import (
    LEAD,
    MINE,
    NOBODY,
    THEIRS,
    as_chat,
    heard,
    last_tokens,
    script,
)

MOVE = {
    "slots": 5,
    "codes": 8,
    "context": 12,
    "width": 32,
    "layers": 2,
    "heads": 4,
    "code_width": 32,
    "held": (),
}


def times(*starts):
    return np.array([(s, s + 0.2) for s in starts], float).reshape(-1, 2)


def test_chat_keeps_an_interrupted_sentence_whole():
    mine, theirs = ["I", "went", "home."], ["Yeah.", "Why?"]
    text, ends = as_chat(mine, times(0, 0.5, 1), theirs, times(0.6, 3))
    assert text == ("<|im_start|>assistant\nI went home.<|im_end|>\n<|im_start|>user\nYeah. Why?")
    assert [text[:e].split()[-1] for e in ends[1:]] == ["went", "home.", "Yeah.", "Why?"]


def test_last_token_covers_the_words_last_character():
    offsets = [(0, 2), (2, 5), (5, 6), (6, 9)]  # "he|llo|.| yo"
    assert last_tokens(np.array([6, 9]), offsets).tolist() == [2, 3]


def test_a_face_sees_only_its_own_words_coming():
    t = np.array([0.0, 1.0, 2.0, 5.0])
    now, soon, who = heard(t, times(2.0), times(1.0, 5.0), 1)
    assert who.tolist() == [NOBODY, THEIRS, MINE, THEIRS]
    assert now.tolist() == [0, 2, 1, 3]
    assert LEAD == 1.5 and soon.tolist() == [0, 1, 1, 1]


def small():
    torch.manual_seed(0)
    m = MotionModel(MotionConfig(**MOVE, dropout=0.0, moods=2)).eval()
    torch.nn.init.normal_(m.heads)
    return m


def test_a_mood_changes_nothing_until_it_is_learned():
    m = small()
    a, talk = torch.randint(0, 8, (2, 13, 5)), torch.zeros(2, 12, dtype=torch.long)
    mood = torch.randn(2, 12, 2)
    plain = m(a[:, :-1], talk, a[:, 1:])
    assert torch.equal(plain, m(a[:, :-1], talk, a[:, 1:], mood))
    torch.nn.init.normal_(m.mood_in.weight)
    assert not torch.allclose(plain, m(a[:, :-1], talk, a[:, 1:], mood))
    assert torch.equal(plain, m(a[:, :-1], talk, a[:, 1:], mood * float("nan")))


def test_rolling_with_a_mood_matches_the_training_view():
    m = small()
    torch.nn.init.normal_(m.mood_in.weight)
    start, talk, mood = (
        torch.randint(0, 8, (2, 4, 5)),
        torch.ones(2, 12).long(),
        torch.randn(2, 12, 2),
    )
    new = m.roll(start, talk, 0, mood=mood)
    full = torch.cat([start, new], 1)
    logits = m(full[:, :-1], talk[:, 1:], full[:, 1:], mood[:, 1:]).view(2, 11, 5, 8)
    assert torch.equal(logits.argmax(-1)[:, 3:], new)


def test_moods_stay_inside_their_segment_and_are_measured_on_the_training_people():
    knobs = np.zeros((400, len(MOVING)))
    knobs[:200, MOVING.index("curve")] = np.sin(np.arange(200) / 20)
    knobs[200:, MOVING.index("curve")] = 50
    m, center, scale = moods(knobs, [0, 200], [200, 200], [True, False])
    assert abs(m[:200, 0].mean()) < 1e-3 and abs(m[:200, 0].std() - 1) < 1e-3
    assert np.allclose(m[200:, 0] * scale[0] + center[0], 50)


def test_the_reader_learns_what_words_say_and_not_from_the_wrong_ones(tmp_path):
    rng = np.random.default_rng(0)
    n, k = 60000, 6000  # frames, words
    states = rng.normal(size=(k + 1, 8)).astype(np.float32)
    states[0] = 0
    now = np.repeat(np.arange(1, k + 1), n // k)
    tracks = {
        "now": now,
        "soon": now,
        "who": np.ones(n, np.uint8),
        "talk": np.ones(n, bool),
        "mood": np.repeat(np.sign(states[now, :1]), 7, 1),
        "start": np.arange(0, n, 3000),
        "length": np.full(20, 3000),
        "held": np.arange(20) % 4 == 0,
    }
    fit = {"steps": 250, "batch": 16, "span": 30, "lr": 5e-3}
    small = ReaderConfig(words=8, squeeze=16, width=16, dropout=0.0)
    r = {
        h: fit_reader(tracks, torch.tensor(states), tmp_path / h, hear=h, config=small, **fit)
        for h in ("own", "other")
    }
    assert r["own"]["best"]["mean_r"] > 0.8
    assert r["other"]["best"]["mean_r"] < 0.2
    assert Reader.load(tmp_path / "own")[1]["spread"][0] > 0.5


def test_a_reader_of_shortened_states_can_be_given_whole_ones():
    rng = np.random.default_rng(0)
    basis = {
        "center": rng.normal(size=12).astype(np.float32),
        "scale": rng.uniform(1, 2, 12).astype(np.float32),
        "turn": np.linalg.qr(rng.normal(size=(12, 5)))[0].astype(np.float32),
    }
    small = Reader(ReaderConfig(words=5, squeeze=4, width=6)).eval()
    small.center.copy_(torch.randn(5))
    small.scale.copy_(torch.rand(5) + 0.5)
    states = rng.normal(size=(1, 7, 12)).astype(np.float32)
    short = ((states - basis["center"]) / basis["scale"]) @ basis["turn"]
    states[0, 2] = short[0, 2] = 0  # no word
    who = torch.ones(1, 7, dtype=torch.long)
    with torch.no_grad():
        a = small(torch.tensor(short), torch.tensor(short), who, who)
        whole = small.whole(basis)
        b = whole(torch.tensor(states), torch.tensor(states), who, who)
    assert torch.allclose(a, b, atol=1e-4)


def test_a_written_reply_is_laid_out_after_the_question():
    def tokenize(text):
        return list(range(len(text))), [(i, i + 1) for i in range(len(text))]

    s = script(["Oh", "no."], ["It", "died."], tokenize, 6.0)
    assert s["who"][0] == NOBODY and s["who"][-1] == MINE
    first = int(np.argmax(s["who"] == MINE))
    assert s["mine_at"][0, 0] <= first / 15 < s["mine_at"][0, 0] + 1 / 15
    assert not s["talk"][: first - 3].any() and s["talk"][first]


def test_a_strong_feeling_takes_over_only_where_it_is_said():
    pytest.importorskip("numpy")
    from bitmap_face.express.labels import LABELS

    def says(label, p):
        m = np.full((2, len(LABELS)), (1 - p) / (len(LABELS) - 1))
        m[-1, LABELS.index(label)] = p
        return m

    w = strong([says("joy", 0.9), says("anger", 0.9), says("neutral", 0.5), says("sadness", 0.9)])
    assert w[0].tolist() == [0, 0] and w[1].tolist() == [1, 0] and w[3].tolist() == [0, 1]
    assert 0 < w[2, 0] < 1 and w[2, 1] == 0
    poses = np.stack([np.full(7, 2.0), np.full(7, -2.0)])
    out = felt(np.ones((300, 7)), np.array([2.0, 6.0, 10.0, 14.0]), w, poses)
    assert np.allclose(out[:70], 1)  # nothing before the angry sentence
    assert np.allclose(out[120, [0, 1, 2]], 2) and np.allclose(out[280, 0], -2)
    assert (out[:, MOOD.index("open")] == 1).all()


def test_looking_further_ahead_stays_within_the_recording():
    soon = np.array([0, 1, 2, 3, 0, 7, 8, 9])
    far = sooner(soon, 2 / 15, [0, 4], [4, 4])
    assert far.tolist() == [2, 3, 3, 3, 8, 9, 9, 9]
    assert soon[0] == 0
