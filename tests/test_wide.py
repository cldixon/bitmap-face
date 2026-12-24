import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from bitmap_face.face32.vocab import keyframes
from bitmap_face.wide import sample
from bitmap_face.wide.evaluate import glide
from bitmap_face.wide.export_web import export
from bitmap_face.wide.model import (
    Config,
    FaceTokenizer,
    both_described,
    describe,
    from_ids,
    lesson_loss,
    looking_loss,
    naming_loss,
    quantize,
    to_ids,
)
from bitmap_face.wide.motion import CLIPS, FPS, change
from bitmap_face.wide.space import BASE, GROUPS, KNOB_NAMES, OPTIONS, from_params, render
from bitmap_face.wide.tokens import faces_from_params, ids_of, steady


def lesson_batch(n=8):
    return {k: torch.from_numpy(v) for k, v in sample.lessons(n, seed=5).items()}


def test_the_keyframes_are_points_in_the_wide_space_give_or_take_a_step():
    # A step moves a stroke by a pixel at most, which on these faces is a few dozen pixels.
    off = [int((render(from_params(k.params)) != k.bits).sum()) for k in keyframes()]
    assert max(off) < 80 and np.mean(off) < 25


@pytest.mark.parametrize("choice", OPTIONS)
def test_every_option_draws_something_of_its_own(choice):
    # Some options only show in some poses: a tongue needs an open mouth, a pupil a wide eye.
    shut = BASE.with_(head_w=0.4, symbol="note" if choice == "side" else "none")
    wide = shut.with_(open=0.6, open_l=1.0, open_r=1.0, eye_size=0.8)
    drawn = [
        [render(p.with_(**{choice: o})).tobytes() for p in (shut, wide)] for o in OPTIONS[choice]
    ]
    assert len(set(map(tuple, drawn))) == len(drawn)


def test_a_seed_is_a_dataset():
    a, b = sample.lessons(3, seed=9), sample.lessons(3, seed=9)
    assert all((a[k] == b[k]).all() for k in a)


def test_withheld_pairs_never_reach_a_lesson():
    rng = np.random.default_rng(1)
    for _ in range(400):
        x = sample.lesson(rng)
        assert not any(map(sample.withheld, (x.a, x.b, x.mixed, x.between)))
    assert all(map(sample.withheld, sample.withheld_faces(20, seed=1)))


def test_taking_a_mouth_takes_only_the_mouth():
    rng = np.random.default_rng(2)
    a, b = sample.face(rng), sample.face(rng)
    c = a.take(b, ["mouth"])
    assert c["curve"] == b["curve"] and c["mouth_style"] == b["mouth_style"]
    assert c["hat"] == a["hat"] and c["gaze_x"] == a["gaze_x"]


def test_ids_and_numbers_are_the_same_thing():
    ids = torch.randint(0, 256, (50, 15))
    assert (to_ids(from_ids(ids)) == ids).all()
    z = torch.rand(20, 60) * 2 - 1
    assert torch.allclose(from_ids(to_ids(z)), quantize(z), atol=1e-6)


def test_swapping_codes_touches_only_the_marked_groups():
    model = FaceTokenizer()
    a, b = torch.zeros(1, 60), torch.ones(1, 60)
    groups = torch.zeros(1, len(GROUPS), dtype=torch.bool)
    groups[0, GROUPS.index("mouth")] = True
    taken = model.take(a, b, groups)[0].view(-1, 4)[:, 0].bool().tolist()
    assert [GROUPS[s] for s, t in zip(model.cfg.slots, taken) if t] == ["mouth", "mouth"]


def test_each_phase_teaches_what_it_should():
    model = FaceTokenizer(Config(width=16, hidden=16, enc_width=32, enc_hidden=32))
    batch = lesson_batch()

    def taught(loss):
        model.zero_grad()
        loss.backward()
        parts = {"reader": model.reader, "unpack": model.dec.unpack, "sheets": model.dec.sheets,
                 "place": model.dec.place, "enc": model.enc}  # fmt: skip
        return {
            n
            for n, m in parts.items()
            if all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
        }

    assert taught(naming_loss(model, both_described(batch), batch["t"])) == {"reader", "unpack"}
    assert taught(lesson_loss(model, batch, told=True)["loss"]) >= {"sheets", "place"}
    assert taught(looking_loss(model, batch)) == {"enc"}
    assert taught(lesson_loss(model, batch)["loss"]) >= {"enc", "sheets", "place"}


def test_a_description_is_the_face_as_drawn():
    a = BASE.with_(gaze_x=0.52)
    b = BASE.with_(gaze_x=0.48)
    assert (render(a) == render(b)).all()
    told = [
        describe(torch.from_numpy(f.knobs)[None], torch.from_numpy(f.choices)[None]) for f in (a, b)
    ]
    assert torch.equal(*told)


@pytest.mark.parametrize("name", CLIPS)
def test_clips_start_where_they_are_told_and_move(name):
    frames = CLIPS[name](BASE)
    assert len(frames) >= 1.5 * FPS
    assert (render(frames[0]) == render(BASE)).all()
    assert any((render(f) != render(BASE)).any() for f in frames)


def test_a_change_of_choices_happens_behind_shut_eyes():
    a, b = BASE.with_(eye_style="star"), BASE.with_(eye_style="heart", hat="crown")
    frames = change(a, b)
    styles = [f["eye_style"] for f in frames]
    swap = styles.index("heart")
    assert frames[swap]["open_l"] < 0.1 and frames[-1]["hat"] == "crown"


def test_glide_passes_through_its_tokens():
    z = torch.rand(9, 60) * 2 - 1
    g = glide(z, every=4)
    assert torch.allclose(g[[0, 4, 8]], quantize(z[[0, 4, 8]]))
    assert torch.allclose(g[2], (g[0] + g[4]) / 2)


def test_the_export_describes_every_weight():
    model = FaceTokenizer()
    meta, blob = export(model)
    weights = sum(m.weight.numel() for m in model.dec.modules() if isinstance(m, torch.nn.Linear))
    assert len(blob) > weights  # a byte each, and the scales and biases after them
    assert meta["layers"][0]["name"] == "head"
    assert meta["groups"].count("eyes") == 3


def test_old_knobs_become_the_same_face():
    p = keyframes()[10].params
    wide = faces_from_params(["eye_open_l", "brow_tilt"], np.array([[p.eye_open_l, 0.6]]))[0]
    f = dict(zip(KNOB_NAMES, wide))
    assert f["open_l"] == np.float32(p.eye_open_l)
    assert f["tilt_l"] == f["tilt_r"] == np.float32(0.6)
    assert f["width"] == 0.5  # not named, so at rest
    with pytest.raises(ValueError, match="not FaceParams"):
        faces_from_params(["nose"], np.zeros((1, 1)))


def test_a_trembling_knob_keeps_its_code_and_a_real_move_does_not():
    clip = np.repeat(BASE.knobs[None], 40, 0)
    i = KNOB_NAMES.index("gaze_x")  # drawn at -1, -0.5, 0, 0.5, 1
    clip[:20, i] = 0.25 + 0.04 * (-1) ** np.arange(20)
    clip[20:, i] = 1.0
    out = steady(clip)[:, i]
    assert len(set(out[:20])) == 1 and (out[20:] == 1.0).all()
    assert len(set(steady(clip, slack=0)[:20, i])) == 2


def test_codes_from_knobs_are_the_readers():
    ids = ids_of(FaceTokenizer().eval(), np.repeat(BASE.knobs[None], 5, 0), batch=2)
    assert ids.shape == (5, 15) and ids.dtype == np.uint8 and (ids == ids[0]).all()
