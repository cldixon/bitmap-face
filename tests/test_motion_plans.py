import json

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from bitmap_face.motion import plans as P
from bitmap_face.motion.evaluate import Meaning
from bitmap_face.motion.lab import Bench
from bitmap_face.motion.model import MotionConfig, MotionModel

CPU = "cpu"


def small_plans(**kw):
    torch.manual_seed(0)
    return P.Plans(P.PlanConfig(width=16, layers=1, told=8, **kw)).eval()


def test_a_plan_is_a_few_levels_and_can_be_learned_through():
    p = small_plans(tokens=2, levels=(5, 3))
    plan = p.encode(torch.randint(0, 256, (6, 31, 15)))
    assert plan.shape == (6, 4)
    assert torch.allclose(p.value(p.level(plan)), plan, atol=1e-6)
    plan.sum().backward()
    assert p.faces.table.weight.grad.abs().sum() > 0


def test_a_seer_knows_nothing_later_and_nothing_of_the_numbers_it_has_yet_to_choose():
    p = small_plans()
    seer = P.Seer(P.SeerConfig(width=16, layers=1, words=8), p.cfg).eval()
    torch.nn.init.normal_(seer.out)
    b, t = 2, 5
    x = [
        torch.rand(b, t, 4),
        torch.randint(0, 256, (b, t, 15)),
        torch.randint(0, 2, (b, t, 60)),
        torch.randint(0, 3, (b, t, 6)),
        torch.rand(b, t, 6, 8),
        torch.rand(b, t, 6, 8),
    ]
    a = seer.read(*x)
    for i in range(6):
        y = [v.clone() for v in x]
        y[i][:, 3] = 0
        z = seer.read(*y)
        assert torch.allclose(z[:, :3], a[:, :3], atol=1e-5)
        assert not torch.allclose(z[:, 3], a[:, 3], atol=1e-5)
    plan = torch.rand(b, 4)
    other = plan.clone()
    other[:, 2] = -1
    one, two = seer.odds(a[:, 0], plan), seer.odds(a[:, 0], other)
    assert torch.allclose(one[:, :3], two[:, :3], atol=1e-5)
    assert not torch.allclose(one[:, 3], two[:, 3], atol=1e-5)


def test_the_interval_widens_when_moments_belong_to_few_people():
    gain = np.repeat(np.random.default_rng(0).normal(size=20), 50)
    mean, lo, hi = P.paired(gain, np.repeat(np.arange(20), 50))
    alone = P.paired(gain, np.arange(1000))
    assert lo < mean < hi
    assert hi - lo > 3 * (alone[2] - alone[1])


def recordings(tmp_path):
    """Twelve segments of 900 frames, four copies; the last four segments are held out."""
    r = np.random.default_rng(0)
    n, m = 900, 12
    one = np.repeat(r.integers(0, 4, (n * m // 6, 15)), 6, 0).astype(np.uint8)
    knobs = r.random((len(one), 15))
    bench = Bench(
        torch.as_tensor(np.tile(one, (4, 1))),
        torch.as_tensor(np.tile(r.random(n * m) < 0.5, 4)),
        np.arange(4 * m) * n,
        np.full(4 * m, n),
        np.tile(np.arange(m) >= 8, 4),
        Meaning(one, knobs),
        CPU,
    )
    (tmp_path / "words").mkdir()
    (tmp_path / "plan-data").mkdir()
    rows = 1 + np.arange(n * m) // 5
    np.savez(
        tmp_path / "words" / "words.npz",
        states=r.normal(size=(rows.max() + 2, 128)).astype(np.float16),
        now=rows.astype(np.int32),
        soon=(rows + 1).astype(np.int32),
        who=(1 + rows // 7 % 2).astype(np.uint8),
    )
    np.savez(tmp_path / "plan-data" / "people.npz", person=np.r_[0:8, 20, 20, 21, 22])
    return bench


def test_borrowed_words_come_from_elsewhere_at_the_same_times(tmp_path):
    bench = recordings(tmp_path)
    bench.hear(tmp_path / "words" / "words.npz")
    now, soon, who = P.Heard(bench, 30).rows(torch.tensor([[7200, 7230, 7260]]))
    a, b = P.Lender(bench, True).swap(now, soon, who, np.random.default_rng(0))
    assert not (a == now).any()
    assert ((a[..., 1:] == a[..., :-1]) == (now[..., 1:] == now[..., :-1])).all()
    assert min(a.min(), b.min()) > 7200 // 5


def test_the_three_jobs_run_one_after_another(tmp_path):
    bench = recordings(tmp_path)
    begin = tmp_path / "start"
    begin.mkdir()
    torch.manual_seed(0)
    cfg = MotionConfig(width=16, layers=1, heads=2, code_width=16, code_layers=1, code_heads=2)
    MotionModel(cfg).save(begin / "motion.pt")
    small = {"width": 16, "layers": 1, "told": 8}
    learned = P.job_plan(
        bench, tmp_path, tmp_path / "p", "lab/start", small, steps=3, batch=4, val_batches=1
    )
    seers = {"own": {"width": 16, "layers": 1}, "none": {"width": 16, "layers": 1, "words": 0}}
    seers["late"] = {"width": 16, "layers": 1, "late": 4, "begin": "none"}
    seers["other"] = {**seers["late"], "hear": "other"}
    (tmp_path / "f").mkdir()
    seen = P.job_foresee(
        bench, tmp_path, tmp_path / "f", "p", seers, seeds=2, steps=3, batch=4, val_every=2
    )
    assert "held_borrowed" in seen["own-0"] and "held_borrowed" not in seen["none-0"]
    for name in ("late", "other"):  # every seed starts from the wordless seer of its own
        for seed in range(2):
            begun = seen[f"{name}-{seed}"]["log"][0][-1]
            assert begun == pytest.approx(seen[f"none-{seed}"]["dev"])
    arms = {"own": ["own", "f/late-0.pt"], "none": ["none", "f/none-0.pt"]}
    arms |= {"borrowed": ["borrowed", "f/own-0.pt"], "true": ["true", ""], "alone": ["alone", ""]}
    (tmp_path / "g").mkdir()
    out = P.job_perform(bench, tmp_path, tmp_path / "g", "p", arms, seconds=4, samples=1, most=3)
    json.dumps([learned, seen, out])
    with np.load(tmp_path / "g" / "clips.npz") as z:
        assert z["made-own"].shape == (1, 3, 2, 4)
        assert z["real"].shape == (3, 2, 4)
