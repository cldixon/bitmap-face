"""
Learning from the difference between a real person and the model's own go at it.

Predicting the next face scores one frame at a time, and there the last face says
nearly everything. So the model is also shown whole passages: it continues a real
opening by itself, hearing the same words as the person did, and is then trained to
find what the person really did likelier, and its own version less likely, than it
did before. Once the two can't be told apart the pull is zero. (Self-play fine-tuning,
Chen et al. 2024.) Nothing in it says which habits to fix.

Words reach the motion model through the input made for moods: the states of the word
being heard and of the person's own coming word, and whose word it is.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bitmap_face.motion.model import MotionModel

OPENING = 120
KNOBS = ("curve", "raise_l", "tilt_l")


def split_heads(block, x):
    b, t, w = x.shape
    q, k, v = block.qkv(block.n1(x)).view(b, t, 3, block.heads, w // block.heads).unbind(2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


class Memory:
    """The time transformer read a few frames at a time, keeping what it already worked out."""

    def __init__(self, model: MotionModel):
        self.model, self.seen = model, 0
        self.kept: list = [None] * len(model.time)

    def read(self, past, talk, mood=None) -> torch.Tensor:
        """State after the last of the new frames. The first call may bring many, later ones 1."""
        m, t = self.model, past.shape[1]
        if self.seen and t != 1:
            raise ValueError("after the opening, one frame at a time")
        x = m.frame_in(past + m.offset).sum(2) + m.talk(talk)
        x = x + m.when.weight[self.seen : self.seen + t]
        if mood is not None:
            told = ~mood.isnan().any(-1, keepdim=True)
            x = x + m.mood_in(mood.nan_to_num()) * told
        for i, block in enumerate(m.time):
            q, k, v = split_heads(block, x)
            if self.kept[i] is not None:
                k, v = (torch.cat([a, b], 2) for a, b in zip(self.kept[i], (k, v)))
            self.kept[i] = k, v
            a = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1)
            x = x + block.out(a.transpose(1, 2).reshape(x.shape))
            x = x + block.mlp(block.n2(x))
        self.seen += t
        return m.to_code(m.time_norm(x[:, -1]))


@torch.no_grad()
def act(model: MotionModel, start, talk, mood=None, generator=None, temperature=1.0):
    """`MotionModel.roll`, quicker, for passages that fit in the model's memory."""
    s, n = start.shape[1], talk.shape[1]
    if n > model.cfg.context:
        raise ValueError(f"{n} frames do not fit in {model.cfg.context}")
    model.eval()
    memory, seq, new = Memory(model), start, start
    for i in range(s, n):
        a = i - new.shape[1] + 1  # talk and mood are those of the frame being predicted
        state = memory.read(new, talk[:, a : i + 1], None if mood is None else mood[:, a : i + 1])
        known = start[:, 0, :0]
        for slot in range(model.cfg.slots):
            if slot in model.cfg.held:
                known = torch.cat([known, seq[:, -1:, slot]], 1)
                continue
            logits = model._codes(state, known)[:, -1].float() / temperature
            known = torch.cat(
                [known, torch.multinomial(logits.softmax(-1), 1, generator=generator)], 1
            )
        new = known[:, None]
        seq = torch.cat([seq, new], 1)
    return seq[:, s:]


def reread(model: MotionModel, start, talk, mood=None, generator=None):
    """`act` for passages longer than the model's memory."""
    return model.roll(start, talk, 1.0, generator, mood)


def likelihood(net, slots, seq, talk, mood):
    """Log-probability of each clip's frames after the opening, (clips, frames)."""
    logits = net(seq[:, :-1], talk[:, 1:], seq[:, 1:], None if mood is None else mood[:, 1:])
    logits, target = logits.float()[:, slots], seq[:, 1:, slots].flatten(0, 1)
    lp = -F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
    return lp.view(len(seq), -1, len(slots)).sum(-1)[:, OPENING - 1 :]


def hearing(bench, places, frames: int) -> torch.Tensor:
    """What is heard at each frame, (clips, frames, 259)."""
    at = bench.rows(places, frames) % len(bench.now)
    who = F.one_hot(bench.who[at].long(), 3).float()
    return torch.cat(
        [bench.states[bench.now[at]].float(), bench.states[bench.soon[at]].float(), who], -1
    )


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


def listen(bench, model, person, fresh, words: bool, clips=600, frames=450, takes=4, seed=5):
    """
    Clips of people seen nowhere in training: does each generated clip's average smile,
    brow, frown and head motion follow the real person's, with own, borrowed and no words?
    """
    from bitmap_face.motion.evaluate import habits
    from bitmap_face.motion.lab import head_moves

    # Several clips a segment, never overlapping.
    first = len(bench.start) // 4
    rng = np.random.default_rng(seed)
    spots = [
        (a, person[j])
        for j in np.flatnonzero(fresh[:first])
        for a in range(bench.start[j], bench.start[j] + bench.length[j] - frames + 1, frames)
    ]
    spots = [spots[i] for i in rng.permutation(len(spots))[:clips]]
    places, who = np.array([s[0] for s in spots]), np.array([s[1] for s in spots])
    codes, talk = bench.at(places, frames)

    def sums(x):
        x = x.cpu().numpy().astype(np.uint8)
        k, _ = bench.meaning.read(x)
        return np.stack(
            [*(k[n].mean(1) for n in KNOBS), head_moves(x, bench.meaning).mean(1)], 1
        ), x

    truth, real = sums(codes[:, OPENING:])
    t = talk[:, OPENING:].cpu().numpy()
    out = {
        "clips": len(places),
        "people": len(set(who)),
        "habits_real": habits(real, t, bench.meaning),
    }
    heard = hearing(bench, places, frames) if words else None
    arms = {"none": None}
    if words:
        nothing = torch.full_like(heard, float("nan"))
        # Borrowed: another person's words, laid over this clip's own timing of who speaks.
        order = np.argsort(who, kind="stable")
        swap = np.empty(len(who), int)
        swap[order] = np.roll(order, len(who) // 2)
        lent = torch.cat(
            [heard[torch.as_tensor(swap, device=heard.device)][..., :-3], heard[..., -3:]], -1
        )
        arms = {"none": nothing, "own": heard, "borrowed": lent}
        out["borrowed_from_same_person"] = float((who[swap] == who).mean())
    got = {}
    for arm, mood in arms.items():
        kept = []
        for take in range(takes):
            made = []
            for i in range(0, len(places), 300):
                g = torch.Generator(codes.device).manual_seed(1000 * take + i)
                with torch.autocast(codes.device.type, dtype=torch.bfloat16):
                    made.append(
                        (act if frames <= model.cfg.context else reread)(
                            model,
                            codes[i : i + 300, :OPENING],
                            talk[i : i + 300],
                            None if mood is None else mood[i : i + 300],
                            g,
                        )
                    )
            s, x = sums(torch.cat(made))
            kept.append(s)
        got[arm] = np.mean(kept, 0)
        out[f"habits_{arm}"] = habits(x, t, bench.meaning)
        out[f"corr_{arm}"] = corr(got[arm], truth).round(3).tolist()
    ids = np.unique(who)
    rows = {p: np.flatnonzero(who == p) for p in ids}
    draws = [np.concatenate([rows[p] for p in rng.choice(ids, len(ids))]) for _ in range(2000)]
    for a, b in (("own", "none"), ("own", "borrowed")):
        if a in got:
            d = [corr(got[a][q], truth[q]) - corr(got[b][q], truth[q]) for q in draws]
            out[f"{a}_minus_{b}_95"] = np.percentile(d, [2.5, 50, 97.5], axis=0).T.round(3).tolist()
    out["order"] = [*KNOBS, "head moves"]
    return out


def job_strangers(bench, runs: Path, out: Path, names=("clean", "lab/nodrop", "lab/long")) -> dict:
    """How finished models move, wordless, on people who appear nowhere in training."""
    with np.load(out.parent / "people.npz") as z:
        person, fresh = z["person"], z["fresh"]
    result = {}
    for name in names:
        source = out.parent / name[4:] if name.startswith("lab/") else runs / name
        model, _ = MotionModel.load(source / "motion.pt", bench.device)
        result[name] = listen(bench, model, person, fresh, False, takes=2)
        print(name, result[name], flush=True)
    return result


def job_selfplay(bench, runs: Path, out: Path, begin="long", words=True, minutes=8.0, pairs=16,
                 per_round=2048, passage=360, lr=2e-5, words_lr=10.0, slope=0.05, pull=1.0, seed=0) -> dict:  # fmt: skip
    from bitmap_face.motion.lab import diagnose

    began, device = time.time(), bench.device
    with np.load(out.parent / "people.npz") as z:
        person, fresh = z["person"], z["fresh"]
    saved = torch.load(out.parent / begin / "motion.pt", map_location="cpu", weights_only=True)
    config = {**saved["config"], "dropout": 0.0}
    if words:
        bench.hear(out.parent / "words" / "words.npz")
        config["moods"] = 2 * bench.states.shape[1] + 3
    model = MotionModel(
        type(MotionModel.load(out.parent / begin / "motion.pt")[0].cfg)(**config)
    ).to(device)
    lost, extra = model.load_state_dict(saved["state"], strict=False)
    if extra or any(not k.startswith("mood_in.") for k in lost):
        raise ValueError(f"wrong shape: {lost} {extra}")
    before = listen(bench, model, person, fresh, False, takes=2)
    print("before", before, flush=True)
    groups = [{"params": [p], "lr": lr * (words_lr if n.startswith("mood_in.") else 1),
               "weight_decay": 0.01 * (p.dim() > 1)} for n, p in model.named_parameters()]  # fmt: skip
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), fused=device == "cuda")
    base = [g["lr"] for g in opt.param_groups]
    rng, g = np.random.default_rng(seed), torch.Generator(device).manual_seed(seed)
    amp = lambda: torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")
    slots, log, trained, rounds = model.moving, [], time.time(), 0
    fit = np.flatnonzero(~bench.held & (bench.length >= passage))
    room = np.cumsum(bench.length[fit] - passage + 1)

    def left():
        return 1 - (time.time() - trained) / 60 / minutes

    def untold(mood):
        if mood is None:
            return None
        hide = torch.rand(len(mood), 1, 1, device=device, generator=g) < 0.2
        return mood.masked_fill(hide, float("nan"))

    while left() > 0.02:
        rounds += 1
        u = rng.integers(0, room[-1], per_round)
        i = np.searchsorted(room, u, side="right")
        places = bench.start[fit[i]] + u - (room[i] - (bench.length[fit[i]] - passage + 1))
        real, talk = bench.at(places, passage)
        mood = untold(hearing(bench, places, passage)) if words else None
        part = lambda x, a, b: None if x is None else x[a:b]
        with amp():
            made = torch.cat([
                act(model, real[a : a + 512, :OPENING], talk[a : a + 512], part(mood, a, a + 512), g)
                for a in range(0, per_round, 512)
            ])  # fmt: skip
        made = torch.cat([real[:, :OPENING], made], 1)
        with torch.no_grad(), amp():
            was = [
                torch.cat(
                    [
                        likelihood(
                            model, slots, x[a : a + 64], talk[a : a + 64], part(mood, a, a + 64)
                        )
                        for a in range(0, per_round, 64)
                    ]
                )
                for x in (real, made)
            ]
        margins, bits = [], []
        for a in range(0, per_round, pairs):
            if left() <= 0:
                break
            b = a + pairs
            scale = min(1, len(log) + (a + 1) / per_round) * min(1, 3 * left())
            for group, r in zip(opt.param_groups, base):
                group["lr"] = r * scale
            with amp():
                lp = likelihood(
                    model, slots, torch.cat([real[a:b], made[a:b]]), torch.cat([talk[a:b]] * 2),
                    None if mood is None else torch.cat([mood[a:b]] * 2),
                )  # fmt: skip
            gain = lp - torch.cat([was[0][a:b], was[1][a:b]])
            margin = (gain[: b - a] - gain[b - a :]).sum(1)
            loss = (
                -lp[: b - a].mean()
                + pull * F.softplus(-slope * margin).mean() / slope / lp.shape[1]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            margins.append(margin.mean().item())
            bits.append(-lp[: b - a].mean().item() / np.log(2))
        log.append({"round": rounds, "margin": round(float(np.mean(margins[-20:])), 2), "bits": round(float(np.mean(bits)), 3), "minutes": round((time.time() - began) / 60, 2)})  # fmt: skip
        print(log[-1], flush=True)
        model.save(out / "motion.pt", rounds=rounds)
    return {
        "log": log,
        "before": before,
        "after": listen(bench, model, person, fresh, words),
        "held": diagnose(bench, model, clips=256, seconds=22) if not words else {},
    }
