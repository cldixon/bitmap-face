import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from bitmap_face.motion.mood import Reader, ReaderConfig
from bitmap_face.motion.taste import Choice, Lines, check, choices, interval, learn, margins, right


def row(**more):
    base = {"set": "train", "mode": "compare", "line": "dd-1", "verdict": "first"}
    return {**base, "a": "dd-1/3", "b": "dd-1/0", **more}


def test_only_comparisons_are_read_and_test_lines_are_refused():
    got = choices([row(), row(mode="rate", verdict="wrong", b=None), row(verdict="both")])
    assert got == [Choice("dd-1", 3, 0, 1.0), Choice("dd-1", 3, 0, 0.5)]
    with pytest.raises(ValueError, match="test line"):
        choices([row(set="test")])


@pytest.fixture(scope="module")
def stage():
    """60 one-word lines of two kinds of word, with 4 takes each."""
    torch.manual_seed(0)
    r = np.random.default_rng(0)
    n, t = 60, 9
    kind = np.arange(n) % 2
    states = r.normal(size=(n + 1, 6)).astype(np.float32) * 0.1
    states[1:, 0] += 2 * kind - 1
    states[0] = 0
    word = np.repeat(np.arange(1, n + 1), t)
    takes = np.repeat(r.normal(size=(n, 1, 4, 7)), t, 1).astype(np.float32)
    data = {"states": states, "mood": takes.reshape(n * t, 4, 7), "now": word, "soon": word}
    data |= {"who": np.ones(n * t, int), "talk": np.ones(n * t, int)}
    data |= {"line": np.array([f"l{i}" for i in range(n)]), "start": np.arange(n) * t}
    data |= {"length": np.full(n, t), "begin": np.full(n, 2)}
    reader = Reader(ReaderConfig(words=6, squeeze=4, width=16)).eval()
    asked = []
    for i in range(n):  # they like smiles on one kind of word, and none on the other
        for a, b in ((0, 1), (2, 3), (0, 2)):
            smile = takes[i, 0, a, 0] - takes[i, 0, b, 0]
            asked.append(Choice(f"l{i}", a, b, float((smile > 0) == bool(kind[i]))))
    return Lines(data, reader, np.ones(7)), reader.out, asked


def test_choices_carry_over_to_lines_never_seen(stage):
    lines, out, asked = stage
    before, after = (right(m, asked) for m in check(lines, out, asked, hold=0.05, lr=0.05))
    assert before.mean() < 0.65
    assert after.mean() > 0.75
    assert interval(before, after, asked)[0] > 0


def test_a_dear_hold_keeps_the_old_reader(stage):
    lines, out, asked = stage
    old = lines.guess(out)
    near = lines.guess(learn(lines, out, asked, hold=1000.0))
    far = lines.guess(learn(lines, out, asked, hold=0.05))
    assert (near - old).abs().mean() < 0.1 * (far - old).abs().mean()


def test_ties_are_neither_right_nor_wrong(stage):
    lines, out, _ = stage
    asked = [Choice("l0", 0, 1, 0.5), Choice("l0", 0, 1, 1.0)]
    got = right(margins(lines, out, asked), asked)
    assert np.isnan(got[0]) and got[1] in (0, 1)
