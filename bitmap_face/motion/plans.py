"""
Words -> plan -> face, with the plan learned instead of designed.

The last face says almost everything about the next one, so words told frame by frame
are ignored. A plan is slower: a few small numbers that sum up the coming two seconds.
Nobody chooses what they mean. An encoder reads the two seconds that really followed and
may pass on only `tokens` x `levels` quantised numbers; the motion model, told those,
learns to use whatever saves it the most bits. Then a predictor learns which plan comes
next from the past and the words, and the face samples its plans from that.

    job_plan     encoder and motion model together, from a trained motion model
    job_foresee  the predictor, with words and without, and its bits on held-out people
    job_perform  faces left to themselves under predicted plans, beside the real people
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bitmap_face.motion.evaluate import habits
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.lab import Bench, head_moves, persistence
from bitmap_face.motion.model import UNTOLD, Block, MotionConfig, MotionModel

HEAR = 5  # the predictor listens every this many frames, and plans may start there
HOPS = 17  # plans in a stretch the predictor reads: 34 seconds


@dataclass
class PlanConfig:
    frames: int = 30  # how long a plan lasts
    tokens: int = 1
    #: Values each number of a token can take. Odd, so that zero is one of them.
    levels: tuple[int, ...] = (5, 5, 5, 5)
    codes: int = 256
    seen: tuple[int, ...] = tuple(range(2, 11))  # slots that say what a face is doing
    width: int = 192
    layers: int = 2
    told: int = 64  # width of what the motion model is told, its `moods`

    @property
    def numbers(self) -> tuple[int, ...]:
        return tuple(self.levels) * self.tokens


class Faces(nn.Module):
    """A face as one vector, without who it is."""

    def __init__(self, cfg: PlanConfig, width: int):
        super().__init__()
        self.seen = list(cfg.seen)
        self.register_buffer("offset", torch.arange(len(cfg.seen)) * cfg.codes, persistent=False)
        self.table = nn.Embedding(len(cfg.seen) * cfg.codes, width)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, codes):
        return self.table(codes[..., self.seen].long() + self.offset).sum(-2)


class Plans(nn.Module):
    """Two seconds of faces -> a plan, and a plan -> what the motion model is told."""

    def __init__(self, cfg: PlanConfig):
        super().__init__()
        self.cfg = cfg
        half = torch.tensor([(n - 1) / 2 for n in cfg.numbers])
        self.register_buffer("reach", half, persistent=False)
        self.faces = Faces(cfg, cfg.width)
        self.place = nn.Parameter(0.02 * torch.randn(1 + cfg.frames + cfg.tokens, cfg.width))
        self.blocks = nn.ModuleList(Block(cfg.width, 4, 0.0) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.squeeze = nn.Linear(cfg.width, len(cfg.levels))
        self.phase = nn.Embedding(cfg.frames, cfg.told)
        self.tell = nn.Sequential(
            nn.Linear(len(cfg.numbers) + cfg.told, 4 * cfg.told),
            nn.GELU(),
            nn.Linear(4 * cfg.told, cfg.told),
        )

    def encode(self, codes) -> torch.Tensor:
        """
        (n, 1 + frames, slots), the face before the plan and those under it, -> (n, numbers)
        from -1 to 1. The blocks are causal, so the tokens come last and see everything.
        """
        x = F.pad(self.faces(codes), (0, 0, 0, self.cfg.tokens)) + self.place
        for block in self.blocks:
            x = block(x)
        x = self.squeeze(self.norm(x[:, -self.cfg.tokens :])).flatten(1).float()
        x = torch.tanh(x) * self.reach
        return (x + (x.round() - x).detach()) / self.reach

    def forward(self, plan, phase) -> torch.Tensor:
        """(..., numbers) plan in force and (...) frames into it -> (..., told)."""
        when = self.phase(phase).expand(*plan.shape[:-1], -1)
        return self.tell(torch.cat([plan, when], -1))

    def level(self, plan) -> torch.Tensor:
        """Numbers from -1 to 1 -> which of their levels they are."""
        return ((plan + 1) * self.reach).round().long()

    def value(self, level) -> torch.Tensor:
        return level / self.reach - 1


@dataclass
class SeerConfig:
    width: int = 192
    layers: int = 3
    dropout: float = 0.0
    deaf: float = 0.0  # dropout on the word states alone
    words: int = 128  # 0 for a predictor that is only told who is talking
    #: Width of a separate path for the words, which adds to what a predictor without words
    #: concludes. It starts at zero, so nothing is lost if the words have nothing to say.
    late: int = 0


class Seer(nn.Module):
    """What has been, and what is being said -> how likely every next plan is."""

    def __init__(self, cfg: SeerConfig, plan: PlanConfig):
        super().__init__()
        self.cfg, n, w = cfg, len(plan.numbers), cfg.width
        self.n, self.most = n, max(plan.levels)
        hear = plan.frames // HEAR
        self.faces = Faces(plan, w)
        self.known = nn.Linear(n, w)
        self.cues = nn.Linear(2 * plan.frames + 3 * hear, w)
        early = 4 if cfg.words and not cfg.late else 0
        self.words = nn.ModuleList(nn.Linear(cfg.words, w, bias=False) for _ in range(early))
        if cfg.late:
            self.late = nn.ModuleDict(
                {
                    "squeeze": nn.Linear(4 * cfg.words, cfg.late),
                    "rnn": nn.GRU(cfg.late, 4 * cfg.late, batch_first=True),
                    "drop": nn.Dropout(cfg.deaf),
                    "out": nn.Linear(4 * cfg.late, w),
                }
            )
            nn.init.zeros_(self.late["out"].weight)
            nn.init.zeros_(self.late["out"].bias)
        self.deaf = nn.Dropout(cfg.deaf)
        self.place = nn.Parameter(0.02 * torch.randn(HOPS, w))
        self.blocks = nn.ModuleList(Block(w, 4, cfg.dropout) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(w)
        # A plan's numbers are chosen one after another, each knowing those before it.
        self.register_buffer("before", torch.ones(n, n).tril(-1), persistent=False)
        self.chosen = nn.Linear(n, w)
        self.which = nn.Parameter(0.02 * torch.randn(n, w))
        self.mix = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w)
        )
        self.out = nn.Parameter(torch.zeros(n, self.most, w))
        self.bias = nn.Parameter(torch.zeros(n, self.most))
        allowed = torch.arange(self.most) < torch.tensor(plan.numbers)[:, None]
        self.register_buffer("allowed", allowed, persistent=False)

    def read(self, plan, face, talk, who, now, soon) -> torch.Tensor:
        """
        Per plan that has been (b, t): its numbers, its last face (slots), who talks during it
        and the next (2 x frames), `who` (hear) and the word states `now` and `soon`
        (hear, words) as it went by -> (b, t, width), knowing nothing later.
        """
        cues = torch.cat([talk.float(), F.one_hot(who.long(), 3).float().flatten(-2)], -1)
        x = self.known(plan) + self.faces(face) + self.cues(cues) + self.place[: plan.shape[1]]
        if self.cfg.words:
            heard = now.float().mean(-2), now[..., -1, :].float()
            heard += soon.float().mean(-2), soon[..., -1, :].float()
            for layer, state in zip(self.words, heard):
                x = x + layer(self.deaf(state))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if self.cfg.late:
            path = self.late
            squeezed = torch.tanh(path["squeeze"](self.deaf(torch.cat(heard, -1))))
            x = x + path["out"](path["drop"](path["rnn"](squeezed)[0]))
        return x

    def odds(self, state, plan) -> torch.Tensor:
        """(..., width) and the plan to be judged -> logits (..., numbers, levels)."""
        x = state[..., None, :] + self.which + self.chosen(plan[..., None, :] * self.before)
        x = x + self.mix(x)
        logits = torch.einsum("...nw,nlw->...nl", x, self.out) + self.bias
        return logits.float().masked_fill(~self.allowed, -1e9)

    @torch.no_grad()
    def choose(self, state, plans: Plans, generator=None) -> torch.Tensor:
        """Sample a plan (b, numbers) for each (b, width)."""
        plan = torch.zeros(len(state), self.n, device=state.device)
        for i in range(self.n):
            odds = self.odds(state, plan)[:, i].softmax(-1)
            pick = torch.multinomial(odds, 1, generator=generator)[:, 0]
            plan[:, i] = pick / plans.reach[i] - 1
        return plan


# -- places in the recordings -----------------------------------------------------


class Stretches:
    """Random or tiled runs of frames that remember where their segment ends."""

    def __init__(self, bench: Bench, keep: np.ndarray, least: int):
        self.which = np.flatnonzero(keep & (bench.length >= least))
        self.lo = bench.start[self.which]
        self.hi = self.lo + bench.length[self.which]
        self.least, self.device = least, bench.device
        self.edge = np.cumsum(self.hi - self.lo - least + 1)

    def draw(self, n: int, rng: np.random.Generator):
        """First frames, and the bounds of their segments."""
        u = rng.integers(0, self.edge[-1], n)
        i = np.searchsorted(self.edge, u, side="right")
        at = self.hi[i] - self.least - (self.edge[i] - 1 - u)
        return tuple(torch.as_tensor(x, device=self.device) for x in (at, self.lo[i], self.hi[i]))


def under(codes, first, lo, hi, frames: int) -> torch.Tensor:
    """The faces of plans beginning at `first`, and the one before; held at a segment's ends."""
    span = torch.arange(-1, frames, device=codes.device)
    return codes[(first[..., None] + span).clamp(lo[..., None], hi[..., None] - 1)]


def first_copy(bench: Bench) -> tuple[np.ndarray, int]:
    """Which segments are of the first copy, and its number of frames."""
    n = len(bench.start) // 4
    return np.arange(len(bench.start)) < n, len(bench.codes) // 4


# -- plan and motion ----------------------------------------------------------------


def told(plans: Plans, codes, talk, at, lo, hi, context: int, phase):
    """Windows of `context + 1` frames from `at`, and what the plans say of each next one."""
    k = plans.cfg.frames
    ahead = torch.arange(context, device=codes.device) + phase[:, None]
    first = (at + 1 - phase)[:, None] + k * torch.arange((context - 1) // k + 2, device=at.device)
    faces = under(codes, first, lo[:, None], hi[:, None], k)
    plan = plans.encode(faces.flatten(0, 1)).view(*first.shape, -1)
    mine = plan.gather(1, (ahead // k)[..., None].expand(-1, -1, plan.shape[-1]))
    idx = at[:, None] + torch.arange(context + 1, device=at.device)
    return codes[idx].long(), talk[idx].long(), plans(mine, ahead % k), plan


def variety(plans: Plans, level) -> float:
    """Bits to name one of these (n, numbers) plans, knowing only how common each is."""
    most = max(plans.cfg.levels)  # by hand, because a GPU has no integer matrix product
    mix = sum(level[:, i] * most**i for i in range(level.shape[1]))
    share = mix.unique(return_counts=True)[1] / len(mix)
    return -(share * share.log2()).sum().item()


@torch.no_grad()
def worth(model, plans: Plans, bench: Bench, where: Stretches, batches: int, batch=64) -> dict:
    """Bits per face told the true plan, told nothing, and told another window's plan."""
    model.eval()
    rng = np.random.default_rng(1)
    slots, k, c = model.moving, plans.cfg.frames, model.cfg.context
    total = {q: 0.0 for q in ("told", "untold", "wrong")}
    used = []
    for _ in range(batches):
        at, lo, hi = where.draw(batch, rng)
        phase = torch.as_tensor(rng.integers(0, k, batch), device=at.device)
        with torch.autocast(bench.device, dtype=torch.bfloat16, enabled=bench.device == "cuda"):
            seq, talk, say, plan = told(plans, bench.codes, bench.talk, at, lo, hi, c, phase)
            for q, what in (("told", say), ("untold", None), ("wrong", say.roll(1, 0))):
                logits = model(seq[:, :-1], talk[:, 1:], seq[:, 1:], what).float()[:, slots]
                loss = F.cross_entropy(
                    logits.flatten(0, 1), seq[:, 1:, slots].flatten(), reduction="none"
                )
                total[q] = total[q] + loss.view(-1, len(slots)).mean(0) / math.log(2) / batches
        used.append(plans.level(plan.flatten(0, 1)))
    model.train()
    out = {q: v.sum().item() for q, v in total.items()}
    out["saved_by_slot"] = [round(x, 4) for x in (total["untold"] - total["told"]).tolist()]
    out["plan_entropy_seen"] = variety(plans, torch.cat(used))
    return out


def job_plan(
    bench: Bench,
    runs: Path,
    out: Path,
    begin: str = "clean",
    plan: dict | None = None,
    minutes: float = 6.0,
    steps: int = 6000,
    batch: int = 64,
    lr: float = 5e-4,
    base: float = 0.4,
    hidden: float = 0.1,
    untold: float = 0.2,
    val_every: int = 1000,
    val_batches: int = 40,
) -> dict:
    """Learn plans and to follow them. `hidden` windows get no plan, so it still moves alone."""
    began = time.time()
    torch.manual_seed(0)
    out.mkdir(parents=True, exist_ok=True)
    source = out.parent / begin[4:] if begin.startswith("lab/") else runs / begin
    saved = torch.load(source / "motion.pt", map_location=bench.device, weights_only=True)
    cfg = PlanConfig(**(plan or {}))
    model = MotionModel(MotionConfig(**{**saved["config"], "dropout": 0.0, "moods": cfg.told})).to(
        bench.device
    )
    model.load_state_dict(saved["state"], strict=False)
    plans = Plans(cfg).to(bench.device)
    c = model.cfg.context
    fit = Stretches(bench, ~bench.held, c + 1)
    held = Stretches(bench, bench.held, c + 1)
    slots = model.moving
    old = [p for n, p in model.named_parameters() if not n.startswith("mood_in")]
    new = [*model.mood_in.parameters(), *plans.parameters()]
    groups = [
        {
            "params": [p for p in ps if (p.dim() >= 2) == wide],
            "weight_decay": 0.05 * wide,
            "rate": r,
        }
        for ps, r in ((old, base), (new, 1.0))
        for wide in (True, False)
    ]
    cuda = bench.device == "cuda"
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), fused=cuda)
    fwd = torch.compile(model) if cuda else model
    rng = np.random.default_rng(0)
    log, best, step = [], float("inf"), 0
    while True:
        done = max(step / steps, (time.time() - began) / 60 / minutes)
        if done < 1:
            scale = min(1, (step + 1) / 300) * (0.03 + 0.97 * (1 + math.cos(math.pi * done)) / 2)
            for g in opt.param_groups:
                g["lr"] = lr * scale * g["rate"]
            at, lo, hi = fit.draw(batch, rng)
            phase = torch.as_tensor(rng.integers(0, cfg.frames, batch), device=at.device)
            with torch.autocast(bench.device, dtype=torch.bfloat16, enabled=cuda):
                seq, talk, say, _ = told(plans, bench.codes, bench.talk, at, lo, hi, c, phase)
                hide = torch.rand(batch, 2, device=at.device) < torch.tensor(
                    [untold, hidden], device=at.device
                )
                talk = torch.where(hide[:, :1], UNTOLD, talk)
                say = say.masked_fill(hide[:, 1, None, None], float("nan"))
                logits = fwd(seq[:, :-1], talk[:, 1:], seq[:, 1:], say)
            loss = F.cross_entropy(
                logits.float()[:, slots].flatten(0, 1), seq[:, 1:, slots].flatten()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*old, *new], 1.0)
            opt.step()
            step += 1
        if step % val_every == 0 or done >= 1:
            v = worth(model, plans, bench, held, val_batches)
            v |= {"step": step, "loss": loss.item(), "minutes": (time.time() - began) / 60}
            log.append(v)
            print(json.dumps(v), flush=True)
            if v["told"] < best:
                best = v["told"]
                model.save(out / "motion.pt", plan=asdict(cfg), plans=plans.state_dict())
        if done >= 1:
            break
    model, plans = load_plans(out, bench.device)
    return {"log": log, "held": worth(model, plans, bench, held, 4 * val_batches)}


def load_plans(where: Path, device) -> tuple[MotionModel, Plans]:
    model, d = MotionModel.load(where / "motion.pt", device)
    plans = Plans(PlanConfig(**d["plan"])).to(device)
    plans.load_state_dict(d["plans"])
    return model, plans.eval()


# -- foreseeing a plan ----------------------------------------------------------------


class Heard:
    """What the predictor is given at any place in the first copy of the recordings."""

    def __init__(self, bench: Bench, frames: int):
        self.b, self.k = bench, frames
        self.span = torch.arange(2 * frames, device=bench.device)
        self.ear = torch.arange(HEAR - 1, frames, HEAR, device=bench.device)

    def rows(self, first):
        at = first[..., None] + self.ear
        return self.b.now[at].long(), self.b.soon[at].long(), self.b.who[at].long()

    def cues(self, first, hi):
        """Who talks from `first` until two plans later; a segment's end is held."""
        at = torch.minimum(first[..., None] + self.span, hi[..., None] - 1)
        return self.b.talk[at]


class Lender:
    """Swaps words for ones said elsewhere, a run for a run, so that their timing stays."""

    def __init__(self, bench: Bench, held: bool):
        first, _ = first_copy(bench)
        here = [
            slice(a, a + n)
            for a, n in zip(*(x[first & (bench.held == held)] for x in (bench.start, bench.length)))
        ]
        now, soon, who = (
            torch.cat([t[s] for s in here]) for t in (bench.now, bench.soon, bench.who)
        )
        self.mine = torch.cat([soon, now[who == 1]]).unique()
        self.theirs = now[who == 2].unique()
        self.mine, self.theirs = (x[x > 0].long() for x in (self.mine, self.theirs))

    def swap(self, now, soon, who, rng: np.random.Generator):
        """(b, ...) rows; each of the b gets one run from thousands of words away."""

        def moved(rows, said):
            n = len(said)
            near = min(3000, n // 4)
            far = torch.as_tensor(rng.integers(near, n - near + 1, len(rows)), device=rows.device)
            far = far.view(-1, *[1] * (rows.dim() - 1))
            i = torch.searchsorted(said, rows).clamp(max=n - 1)
            return torch.where(rows > 0, said[(i + far) % n], rows)

        both = moved(torch.stack([now, soon], 1), self.mine)
        return torch.where(who == 2, moved(now, self.theirs), both[:, 0]), both[:, 1]


@torch.no_grad()
def plan_table(bench: Bench, plans: Plans) -> torch.Tensor:
    """The plan beginning at every HEAR-th frame of the first copy."""
    first, n = first_copy(bench)
    out = []
    lo = torch.as_tensor(np.repeat(bench.start[first], bench.length[first]), device=bench.device)
    hi = lo + torch.as_tensor(np.repeat(bench.length[first], bench.length[first]), device=lo.device)
    for a in range(0, n, HEAR * 8192):
        at = torch.arange(a, min(n, a + HEAR * 8192), HEAR, device=bench.device)
        with torch.autocast(bench.device, dtype=torch.bfloat16, enabled=bench.device == "cuda"):
            out.append(plans.encode(under(bench.codes, at, lo[at], hi[at], plans.cfg.frames)))
    return torch.cat(out).float()


def tiles(where: Stretches, frames: int) -> tuple[torch.Tensor, ...]:
    """Every segment cut into runs of HOPS plans, each run sharing one with the last."""
    rows = [
        (a, lo, hi, i)
        for i, lo, hi in zip(where.which, where.lo, where.hi)
        for a in range(-(-lo // HEAR) * HEAR, hi - 2 * frames + 1, (HOPS - 1) * frames)
    ]
    return tuple(torch.as_tensor(x, device=where.device) for x in np.array(rows).T)


def paired(gain: np.ndarray, who: np.ndarray, weight=None, times: int = 2000, seed: int = 0):
    """Mean of `gain` and its 95% interval, drawing people, not moments, again and again."""
    _, who = np.unique(who, return_inverse=True)
    weight = np.ones(len(gain)) if weight is None else weight
    top, low = np.bincount(who, gain * weight), np.bincount(who, weight)
    pick = np.random.default_rng(seed).integers(0, len(top), (times, len(top)))
    means = top[pick].sum(1) / low[pick].sum(1)
    return [float(top.sum() / low.sum()), *np.percentile(means, [2.5, 97.5]).tolist()]


def job_foresee(
    bench: Bench,
    runs: Path,
    out: Path,
    plan: str,
    seers: dict[str, dict],
    seeds: int = 2,
    steps: int = 3000,
    minutes: float = 1.0,
    batch: int = 256,
    lr: float = 1e-3,
    decay: float = 0.1,
    val_every: int = 250,
) -> dict:
    """
    Train each of `seers` (name -> SeerConfig) and keep its best step on a tenth of the
    training people, so held-out people choose nothing here. `people.npz` has, for each
    segment of the first copy, a number for its person.

    A seer with `begin` starts from that one of the same seed and trains only what is new
    in it; one with `hear` "other" learns from borrowed words, which shows what the extra
    weights and the timing of words are worth without their meaning.
    """
    lab = out.parent
    bench.hear(lab / "words" / "words.npz")
    _, plans = load_plans(lab / plan, bench.device)
    k = plans.cfg.frames
    with np.load(lab / "plan-data" / "people.npz") as z:
        person = z["person"]
    first, _ = first_copy(bench)
    one = Bench(
        bench.codes,
        bench.talk,
        *(x[first] for x in (bench.start, bench.length, bench.held)),
        bench.meaning,
        bench.device,
    )
    dev = ~one.held & (person % 10 == 0)
    table = plan_table(bench, plans)
    heard = Heard(bench, k)
    hop = k * torch.arange(HOPS, device=bench.device)

    def given(at, lo, hi, lender=None, rng=None):
        starts = at[:, None] + hop
        real = starts + k <= hi[:, None]
        safe = torch.where(real, starts, at[:, None])  # what is not real is not scored
        now, soon, who = heard.rows(safe)
        if lender:
            now, soon = lender.swap(now, soon, who, rng)
        true = table[safe // HEAR]
        face = bench.codes[safe + k - 1]
        talk = heard.cues(safe, hi[:, None])
        return (true, face, talk, who, bench.states[now], bench.states[soon]), real[:, 1:]

    def bits(seer, x):
        with torch.autocast(bench.device, dtype=torch.bfloat16, enabled=bench.device == "cuda"):
            odds = seer.odds(seer.read(*x)[:, :-1], x[0][:, 1:])
        want = plans.level(x[0][:, 1:])
        loss = F.cross_entropy(odds.flatten(0, 2), want.flatten(), reduction="none")
        return loss.view(want.shape) / math.log(2), odds

    @torch.no_grad()
    def judge(seer, where, lender=None, shifts=1):
        """Bits (runs, HOPS - 1) for every plan, and which are real."""
        seer.eval()
        rng = np.random.default_rng(5)
        got, reals, surprise = [], [], []
        for i in range(0, len(where[0]), 512):
            part = [x[i : i + 512] for x in where[:3]]
            total = 0.0
            for _ in range(shifts):
                x, real = given(*part, lender, rng)
                b, odds = bits(seer, x)
                p = odds.log_softmax(-1)
                total = total + b.sum(-1)
                sure = -(p.exp() * p).sum((-1, -2)) / math.log(2)
            got.append(total / shifts)
            reals.append(real)
            surprise.append(sure)
        seer.train()
        real = torch.cat(reals)
        return torch.cat(got) * real, real, (torch.cat(surprise)[real]).mean().item()

    fit = Stretches(one, ~one.held & ~dev, 3 * k)
    on_dev = tiles(Stretches(one, dev, 2 * k + HEAR), k)
    on_held = tiles(Stretches(one, one.held, 2 * k + HEAR), k)
    lender, lend_fit = Lender(bench, True), Lender(bench, False)
    result, keep = {"levels": plans.level(table).float().mean(0).tolist()}, {}
    for name, options in seers.items():
        for seed in range(seeds):
            began = time.time()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            begin, hear = options.get("begin", ""), options.get("hear", "own")
            cfg = SeerConfig(**{q: v for q, v in options.items() if q not in ("begin", "hear")})
            seer = Seer(cfg, plans.cfg).to(bench.device)
            learns = list(seer.parameters())
            if begin:
                old = torch.load(out / f"{begin}-{seed}.pt", weights_only=True)["state"]
                seer.load_state_dict(old, strict=False)
                learns = [p for n, p in seer.named_parameters() if n not in old]
            lent = lend_fit if hear == "other" else None
            opt = torch.optim.AdamW(learns, lr=lr, weight_decay=decay)
            log, best = [], float("inf")

            for step in range(steps + 1):  # step 0 is looked at too: learning may not help
                late = max(step / steps, (time.time() - began) / 60 / minutes)
                loss = torch.zeros(())
                if step:
                    for g in opt.param_groups:
                        g["lr"] = lr * min(1, step / 200) * max(0.02, 1 - late)
                    at, lo, hi = fit.draw(batch, rng)
                    at = torch.maximum(at // HEAR * HEAR, -(-lo // HEAR) * HEAR)
                    x, real = given(at, lo, hi, lent, rng)
                    loss = bits(seer, x)[0].sum(-1)[real].mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(learns, 1.0)
                    opt.step()
                if step % val_every == 0 or late >= 1:
                    b, real, _ = judge(seer, on_dev, lent)
                    log.append([step, loss.item(), (b.sum() / real.sum()).item()])
                    if log[-1][-1] < best:
                        best = log[-1][-1]
                        now = {"config": asdict(cfg), "state": seer.state_dict(), "dev": best}
                        torch.save(now, out / f"{name}-{seed}.pt")
                    if late >= 1:
                        break
            seer = load_seer(out / f"{name}-{seed}.pt", plans, bench.device)
            b, real, sure = judge(seer, on_held, lender if lent else None)
            keep[f"{name}-{seed}"] = b.cpu().numpy()
            r = {"dev": best, "held": (b.sum() / real.sum()).item(), "expects": sure}
            if cfg.words:
                b, _, _ = judge(seer, on_held, lender, 4)
                keep[f"{name}-{seed}-borrowed"] = b.cpu().numpy()
                r["held_borrowed"] = (b.sum() / real.sum()).item()
            r["log"], r["seconds"] = log, time.time() - began
            print(name, seed, json.dumps(r), flush=True)
            result[f"{name}-{seed}"] = r
    level = plans.level(table[:: k // HEAR])
    result["entropy_of_a_plan"] = variety(plans, level)
    ahead = heard.cues(on_held[0][:, None] + hop, on_held[2][:, None])[:, :-1, k:].float().mean(-1)
    np.savez(
        out / "bits.npz",
        real=real.cpu().numpy(),
        talk=ahead.cpu().numpy(),
        person=person[on_held[3].cpu().numpy()],
        **keep,
    )
    return result


def load_seer(path: Path, plans: Plans, device) -> Seer:
    d = torch.load(path, map_location=device, weights_only=True)
    seer = Seer(SeerConfig(**d["config"]), plans.cfg).to(device)
    seer.load_state_dict(d["state"])
    return seer.eval()


# -- left to itself --------------------------------------------------------------------


@torch.no_grad()
def perform(model, plans: Plans, start, talk, seer=None, ears=None, true=None, generator=None):
    """
    Continue `start` (b, s, slots), s a whole number of plans, for as long as `talk`
    (b, s + n) goes on. Each plan is sampled from `seer`, given `ears` = (who, now, soon),
    the last two states, per plan from the start of `start`; or taken from `true` (b, plans,
    numbers); with neither the face is told nothing. The seer sees the plans that were
    carried out, read back from the faces, as it did when it learned.
    """
    k, s = plans.cfg.frames, start.shape[1]
    b, total = len(start), talk.shape[1]
    device = start.device
    faces, zero = start, torch.zeros(b, dtype=torch.long, device=device)
    phase = torch.arange(k, device=device)

    def read(a):
        at = zero[:, None] + a
        idx = (at + torch.arange(-1, k, device=device)).clamp(min=0)
        return plans.encode(faces.gather(1, idx[..., None].expand(-1, -1, faces.shape[-1])))

    done = [read(a) for a in range(0, s, k)]
    say = [plans(p[:, None].expand(-1, k, -1), phase) for p in done]
    for a in range(s, total, k):
        i = a // k
        if true is not None:
            plan = true[:, i]
        elif seer is not None:
            j = max(0, i - HOPS + 1)
            flags = torch.stack(
                [
                    talk[:, (torch.arange(2 * k, device=device) + q * k).clamp(max=total - 1)]
                    for q in range(j, i)
                ],
                1,
            )
            last = faces[:, k * j + k - 1 :: k]
            state = seer.read(torch.stack(done[j:], 1), last, flags, *(e[:, j:i] for e in ears))
            plan = seer.choose(state[:, -1].float(), plans, generator)
        else:
            plan = None
        if plan is not None:
            say.append(plans(plan[:, None].expand(-1, k, -1), phase))
        told_so_far = None if plan is None else torch.cat(say, 1)
        for t in range(a, min(a + k, total)):
            feel = None if plan is None else told_so_far[:, 1 : t + 1]
            new = model.step(faces, talk[:, 1 : t + 1], 1.0, generator, feel)
            faces = torch.cat([faces, new[:, None]], 1)
        if faces.shape[1] == a + k:
            done.append(read(a))
    return faces[:, s:]


def summary(codes: np.ndarray, meaning, frames: int = 2 * FPS) -> np.ndarray:
    """(clips, t, slots) -> (clips, spells, 4): smile, brow, frown and head moves a minute."""
    knobs, _ = meaning.read(codes)
    moves = np.pad(head_moves(codes, meaning), ((0, 0), (1, 0))) * FPS * 60.0
    x = np.stack([knobs["curve"], knobs["raise_l"], knobs["tilt_l"], moves], -1)
    n = x.shape[1] // frames
    return x[:, : n * frames].reshape(len(x), n, frames, -1).mean(2)


def job_perform(
    bench: Bench,
    runs: Path,
    out: Path,
    plan: str,
    arms: dict[str, list],
    seconds: int = 30,
    samples: int = 4,
    most: int = 100000,
    batch: int = 1024,
    minutes: float = 10.0,
    compare: str = "",
) -> dict:
    """
    `arms`: name -> [kind, seer path]. Kinds: own, none and borrowed words, "true" plans, and
    "alone" for no plan. `compare` names a run that never knew plans, on the same clips.
    """
    began = time.time()
    lab = out.parent
    bench.hear(lab / "words" / "words.npz")
    model, plans = load_plans(lab / plan, bench.device)
    k, c, n = plans.cfg.frames, model.cfg.context, seconds * FPS
    with np.load(lab / "plan-data" / "people.npz") as z:
        person = z["person"]
    first, _ = first_copy(bench)
    pick = np.flatnonzero(first & bench.held & (bench.length >= c + n))
    at, who = [], []
    for j in pick:  # what is made never overlaps; the eight seconds before it may
        for a in range(bench.start[j], bench.start[j] + bench.length[j] - c - n + 1, n):
            at.append(a), who.append(person[j])
    at = torch.as_tensor(np.array(at)[:most], device=bench.device)
    who = np.array(who)[:most]
    idx = at[:, None] + torch.arange(c + n, device=bench.device)
    codes, talk = bench.codes[idx].long(), bench.talk[idx].long()
    hops = at[:, None] + k * torch.arange((c + n) // k, device=bench.device)
    ear = Heard(bench, k)
    now, soon, whose = ear.rows(hops)
    lender = Lender(bench, True)
    host = lambda x: x.cpu().numpy().astype(np.uint8)
    lo, hi = at[:, None].expand_as(hops), at[:, None].expand_as(hops) + c + n
    faces = under(bench.codes, hops, lo, hi, k)
    true = plans.encode(faces.flatten(0, 1)).view(*hops.shape, -1)
    real, before, t = host(codes[:, c:]), host(codes[:, :c]), host(talk[:, c:])
    keep = {"real": summary(real, bench.meaning), "before": summary(before, bench.meaning)}
    keep |= {
        "person": who,
        "talk": t.mean(1),
        "words": host((now[:, c // k - 1 :] > 0).sum((1, 2)).clamp(max=255)),
    }
    result: dict = {"clips": len(at), "people": len(set(who.tolist())), "made": {}}

    def manner(x):
        h = head_moves(x, bench.meaning)
        rate = h.mean(1) * FPS * 60
        w = 5 * FPS
        return {
            **habits(x, t, bench.meaning),
            "head_by_5s": [
                round(float(h[:, i : i + w].mean()) * FPS * 60, 1)
                for i in range(0, h.shape[1] - w // 2, w)
            ],
            "head_rate_percentiles": np.percentile(rate, [5, 25, 50, 75, 95]).round(0).tolist(),
            "persistence": {a: round(b, 2) for a, b in persistence(h).items()},
        }

    result["real"] = manner(real)
    other = (
        MotionModel.load(
            (lab / compare[4:] if compare.startswith("lab/") else runs / compare) / "motion.pt",
            bench.device,
        )[0]
        if compare
        else None
    )
    made: dict = {a: [] for a in arms}
    for s in range(samples):
        for name, (kind, path) in arms.items():
            if (time.time() - began) / 60 > minutes:
                break
            rng = np.random.default_rng(100 + s)
            seer = load_seer(lab / path, plans, bench.device) if path else None
            said = lender.swap(now, soon, whose, rng) if kind == "borrowed" else (now, soon)
            parts = []
            for i in range(0, len(at), batch):
                part = slice(i, i + batch)
                g = torch.Generator(bench.device).manual_seed(1000 * s + i)
                ears = (whose[part], *(bench.states[r[part]] for r in said)) if seer else None
                with torch.autocast(
                    bench.device, dtype=torch.bfloat16, enabled=bench.device == "cuda"
                ):
                    parts.append(
                        perform(
                            other if kind == "alone" and other else model,
                            plans,
                            codes[part, :c],
                            talk[part],
                            seer,
                            ears,
                            true[part] if kind == "true" else None,
                            g,
                        )
                    )
            x = host(torch.cat(parts))
            made[name].append(summary(x, bench.meaning))
            if s == 0:
                result["made"][name] = manner(x)
            print(name, s, round(time.time() - began), flush=True)
            np.savez(
                out / "clips.npz",
                **keep,
                **{f"made-{a}": np.stack(v) for a, v in made.items() if v},
            )
    return result
