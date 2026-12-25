import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from bitmap_face.motion import knobs
from bitmap_face.motion.model import MotionConfig, MotionModel
from bitmap_face.motion.train import Windows

SMALL = MotionConfig(
    slots=5, codes=8, context=12, width=32, layers=2, heads=4, code_width=32, dropout=0.0, held=()
)


def small_model():
    torch.manual_seed(0)
    m = MotionModel(SMALL).eval()
    torch.nn.init.normal_(m.heads)  # zero heads would make every check below pass
    return m


def test_no_frame_or_code_sees_what_comes_after_it():
    m = small_model()
    a = torch.randint(0, 8, (2, 13, 5))
    talk = torch.zeros(2, 12, dtype=torch.long)
    before = m(a[:, :-1], talk, a[:, 1:]).view(2, 12, 5, 8)
    b = a.clone()
    b[:, 7, 3:] = (b[:, 7, 3:] + 1) % 8  # predicted at time 6, read from time 7
    after = m(b[:, :-1], talk, b[:, 1:]).view(2, 12, 5, 8)
    assert torch.allclose(before[:, :6], after[:, :6], atol=1e-5)
    assert torch.allclose(before[:, 6, :4], after[:, 6, :4], atol=1e-5)
    assert not torch.allclose(before[:, 6, 4], after[:, 6, 4], atol=1e-5)
    assert not torch.allclose(before[:, 7], after[:, 7], atol=1e-5)


def test_step_agrees_with_training_view():
    m = small_model()
    a = torch.randint(0, 8, (3, 12, 5))
    talk = torch.ones(3, 12, dtype=torch.long)
    nxt = m.step(a, talk, temperature=0)
    target = torch.cat([a[:, 1:], nxt[:, None]], 1)
    logits = m(a, talk, target).view(3, 12, 5, 8)[:, -1]
    assert torch.equal(logits.argmax(-1), nxt)


def test_roll_outlasts_the_context():
    out = small_model().roll(torch.zeros(2, 3, 5, dtype=torch.long), torch.zeros(2, 30).long())
    assert out.shape == (2, 27, 5)


def test_windows_stay_inside_their_segment():
    owner = np.repeat([0, 1, 2], [40, 13, 30])
    data = {
        "codes": np.repeat(owner[:, None], 5, 1).astype(np.uint8),
        "talk": owner == 1,
        "start": np.array([0, 40, 53]),
        "length": np.array([40, 13, 30]),
        "held": np.array([False, False, True]),
    }
    rng = np.random.default_rng(0)
    seq = Windows(data, False, 11, "cpu").draw(500, rng)[0]
    assert (seq == seq[:, :1]).all()
    assert set(seq[:, 0, 0].tolist()) == {0, 1}
    assert (Windows(data, True, 11, "cpu").draw(50, rng)[0] == 2).all()


def test_knobs_cut_at_unusable_frames_and_keep_a_short_blink():
    n = 600
    rng = np.random.default_rng(0)
    fau = rng.random((n, len(knobs.AU))).astype(np.float32) * 0.1
    fau[100:103, knobs.AU.index("EyesClosed")] = 2.0
    valid = np.ones(n, bool)
    valid[300:310] = False
    fau[300:310] = np.nan
    out = knobs.to_knobs(fau, np.zeros((n, 2)), np.zeros((n, 3)), valid, np.array([[1.0, 2.0]]))
    assert [len(k) for k, _ in out] == [150, 145]
    k, talk = out[0]
    assert np.isfinite(k).all() and np.isfinite(out[1][0]).all()
    assert k[49:53, 0].min() < 0.1 and k[:40, 0].min() > 0.4
    assert talk[20] and not talk[60]


def test_a_character_keeps_its_looks():
    torch.manual_seed(0)
    m = MotionModel(MotionConfig(**{**vars(SMALL), "held": (0, 4)})).eval()
    start = torch.randint(0, 8, (4, 3, 5))
    out = m.roll(start, torch.zeros(4, 20, dtype=torch.long))
    assert (out[..., [0, 4]] == start[:, -1:, [0, 4]]).all()
    assert not (out[..., 1:4] == start[:, -1:, 1:4]).all()


def test_remembering_reads_the_same_as_rereading():
    from bitmap_face.motion.selfplay import Memory

    torch.manual_seed(0)
    m = MotionModel(MotionConfig(**{**vars(SMALL), "moods": 3})).eval()
    torch.nn.init.normal_(m.mood_in.weight)
    a, talk = torch.randint(0, 8, (2, 9, 5)), torch.randint(0, 2, (2, 9))
    mood = torch.randn(2, 9, 3)
    memory = Memory(m)
    got = [memory.read(a[:, :6], talk[:, :6], mood[:, :6])]
    got += [memory.read(a[:, i : i + 1], talk[:, i : i + 1], mood[:, i : i + 1]) for i in (6, 7, 8)]
    whole = m.read(a, talk, mood)
    assert torch.allclose(torch.stack(got, 1), whole[:, 5:], atol=1e-5)


def test_quick_acting_lines_up_words_with_frames():
    from bitmap_face.motion.selfplay import act

    torch.manual_seed(0)
    m = MotionModel(MotionConfig(**{**vars(SMALL), "moods": 3})).eval()
    torch.nn.init.normal_(m.mood_in.weight)
    torch.nn.init.normal_(m.heads)
    start, talk = torch.randint(0, 8, (2, 4, 5)), torch.randint(0, 2, (2, 12))
    mood = torch.randn(2, 12, 3)
    made = act(m, start, talk, mood, temperature=1e-4)
    assert torch.equal(made, m.roll(start, talk, 0, mood=mood))
