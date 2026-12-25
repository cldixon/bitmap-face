"""
Experiments on how the motion model moves when it is left to itself.

Every job takes the data already on the GPU (`Bench`) and returns plain numbers.
`lab_app.py` runs them on Modal.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bitmap_face.motion.evaluate import Meaning, habits
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.model import MotionModel

POSE = [2, 3]


@dataclass
class Bench:
    codes: torch.Tensor  # (n, slots) uint8
    talk: torch.Tensor  # (n,) bool
    start: np.ndarray
    length: np.ndarray
    held: np.ndarray
    meaning: Meaning
    device: str = "cuda"

    @classmethod
    def load(cls, data: Path, meaning: Path, device: str = "cuda") -> Bench:
        with np.load(data) as z:
            a = {k: z[k] for k in ("codes", "talk", "start", "length", "held")}
        return cls(
            torch.as_tensor(a["codes"], device=device),
            torch.as_tensor(a["talk"], device=device),
            a["start"],
            a["length"],
            a["held"],
            Meaning.load(meaning),
            device,
        )

    def hear(self, path: Path) -> None:
        """
        Load the words: `states` (rows, 128), row 0 for no word, and for each frame of the
        first copy of the recordings the rows `now` and `soon`, and `who` (see `words.py`).
        """
        with np.load(path) as z:
            for k in ("states", "now", "soon", "who"):
                setattr(self, k, torch.as_tensor(z[k], device=self.device))

    def places(self, n: int, frames: int, held: bool, seed: int) -> np.ndarray:
        """First frames of `n` random clips of `frames`, each from a different segment."""
        rng = np.random.default_rng(seed)
        fits = np.flatnonzero((self.held == held) & (self.length >= frames))
        # Copies of a segment are the same motion: the first copy's segments come first.
        fits = fits[rng.permutation(len(fits))]
        _, first = np.unique(fits % (len(self.start) // 4), return_index=True)
        pick = fits[np.sort(first)][:n]
        return self.start[pick] + np.array(
            [rng.integers(0, self.length[j] - frames + 1) for j in pick]
        )

    def rows(self, places: np.ndarray, frames: int) -> torch.Tensor:
        """Frame numbers (clips, frames); take them modulo len(now) to index the words."""
        steps = torch.arange(frames, device=self.device)
        return torch.as_tensor(places, device=self.device)[:, None] + steps

    def at(self, places: np.ndarray, frames: int):
        idx = self.rows(places, frames)
        return self.codes[idx].long(), self.talk[idx].long()


@torch.no_grad()
def roll(model, start, talk, temperature=1.0, seed=0, batch=512, **inputs) -> torch.Tensor:
    out = []
    for i in range(0, len(start), batch):
        g = torch.Generator(start.device).manual_seed(seed + i)
        with torch.autocast(start.device.type, dtype=torch.bfloat16):
            some = {k: v[i : i + batch] for k, v in inputs.items() if v is not None}
            out.append(
                model.roll(start[i : i + batch], talk[i : i + batch], temperature, g, **some)
            )
    return torch.cat(out)


def head_moves(codes: np.ndarray, meaning: Meaning) -> np.ndarray:
    """(clips, frames - 1) bool: did the head take a visible step?"""
    k, _ = meaning.read(codes)
    head = np.stack([k["turn_x"], k["turn_y"], k["tilt"]], -1)
    return np.abs(np.diff(head, axis=1)).max(-1) > 0.15


def persistence(x: np.ndarray, lags=(1, 2, 4, 8, 15, 30, 75, 150)) -> dict[int, float]:
    """P(move again `lag` frames after a move) over P(move): 1 is no memory."""
    return {
        k: float((x[:, k:] & x[:, :-k]).mean() / max(x[:, k:].mean() * x[:, :-k].mean(), 1e-9))
        for k in lags
        if k < x.shape[1]
    }


@torch.no_grad()
def diagnose(bench: Bench, model: MotionModel, clips=512, seconds=40, held=True, seed=0) -> dict:
    """Is the next face right given a real past, and what goes wrong once the past is its own?"""
    c, n = model.cfg.context, seconds * FPS
    codes, talk = bench.at(bench.places(clips, c + n, held, seed), c + n)
    out: dict = {"clips": len(codes)}
    # 1. One step ahead of a real past: how often does it say the head moves?
    says, does, quiet = [], [], []
    for i in range(0, len(codes), 64):
        past, target, t = codes[i : i + 64, :-1], codes[i : i + 64, 1:], talk[i : i + 64, 1:]
        for a in range(0, n, c // 2):
            p, q = past[:, a : a + c], target[:, a : a + c]
            with torch.autocast(bench.device, dtype=torch.bfloat16):
                logits = model(p, t[:, a : a + c], q)
            logits = logits.float().view(*q.shape, -1)[:, c // 2 :]
            p, q = p[:, c // 2 :], q[:, c // 2 :]
            # The pose slots come first among the moving ones, so this chain is exact.
            first = logits[:, :, POSE[0]].softmax(-1).gather(-1, p[..., POSE[0], None])[..., 0]
            stays = logits[:, :, POSE[1]].softmax(-1).gather(-1, p[..., POSE[1], None])[..., 0]
            moved = p[..., POSE[0]] != q[..., POSE[0]]
            says.append((1 - first).flatten())
            does.append(moved.flatten())
            quiet.append((1 - stays)[~moved].flatten())
    says, does = torch.cat(says), torch.cat(does)
    out["pose_changes_given_real_past"] = {
        "says": says.mean().item(),
        "does": does.float().mean().item(),
    }
    # Reliability: among moments it gave about this chance, how often did it happen?
    edges = torch.tensor([0, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 1.01], device=says.device)
    b = torch.bucketize(says, edges[1:-1])
    out["reliability"] = [
        [
            round(says[b == i].mean().item(), 3),
            round(does[b == i].float().mean().item(), 3),
            int((b == i).sum()),
        ]
        for i in range(len(edges) - 1)
        if (b == i).any()
    ]
    # 2. Left to itself.
    made = roll(model, codes[:, :c], talk, seed=seed).cpu().numpy().astype(np.uint8)
    real = codes[:, c:].cpu().numpy().astype(np.uint8)
    before = codes[:, :c].cpu().numpy().astype(np.uint8)
    t = talk[:, c:].cpu().numpy()
    out["habits"] = {"real": habits(real, t, bench.meaning), "made": habits(made, t, bench.meaning)}
    hr, hm, hb = (head_moves(x, bench.meaning) for x in (real, made, before))
    w = 5 * FPS
    out["head_moves_per_minute_by_5s"] = {
        k: [
            round(float(h[:, i : i + w].mean()) * FPS * 60, 1)
            for i in range(0, h.shape[1] - w // 2, w)
        ]
        for k, h in (("real", hr), ("made", hm))
    }
    out["persistence"] = {"real": persistence(hr), "made": persistence(hm)}
    rate = lambda h: h.mean(1) * FPS * 60
    out["clip_rate_percentiles"] = {
        k: np.percentile(rate(h), [5, 25, 50, 75, 95]).round(0).tolist()
        for k, h in (("real", hr), ("made", hm))
    }
    late = slice(-10 * FPS, None)
    out["start_predicts_late_rate"] = {
        k: float(np.corrcoef(rate(hb), h[:, late].mean(1))[0, 1])
        for k, h in (("real", hr), ("made", hm))
    }
    # By how lively the person was in the eight seconds both began from.
    q = np.argsort(np.argsort(rate(hb))) * 4 // len(hb)
    out["rate_by_start_quarter"] = {
        k: [round(float(rate(h)[q == i].mean()), 1) for i in range(4)]
        for k, h in (("real", hr), ("made", hm))
    }
    out["talking"] = {
        k: [float(h[t[:, 1:] == v].mean() * FPS * 60) for v in (0, 1)]
        for k, h in (("real", hr), ("made", hm))
    }
    return out


def job_diagnose(bench: Bench, runs: Path, out: Path, name: str = "clean", **kw) -> dict:
    model, _ = MotionModel.load(runs / name / "motion.pt", bench.device)
    return {"held": diagnose(bench, model, **kw), "seen": diagnose(bench, model, held=False, **kw)}


@torch.no_grad()
def changes(bench: Bench, model: MotionModel, held: bool, batches=40, autocast=True) -> dict:
    """Chance given to a change in each slot, beside how often it changes, on random windows."""
    from bitmap_face.motion.train import Windows

    data = {"start": bench.start, "length": bench.length, "held": bench.held}
    windows = Windows.over(data, bench.codes, bench.talk, held, model.cfg.context)
    rng = np.random.default_rng(3)
    says, does = 0.0, 0.0
    for _ in range(batches):
        seq, talk, _ = windows.draw(64, rng)
        past, target = seq[:, :-1], seq[:, 1:]
        with torch.autocast(bench.device, dtype=torch.bfloat16, enabled=autocast):
            logits = model(past, talk[:, 1:], target)
        same = logits.float().softmax(-1).gather(-1, past.flatten(0, 1)[..., None])[..., 0]
        says = says + (1 - same).mean(0)[model.moving]
        does = does + (past != target).flatten(0, 1).float().mean(0)[model.moving]
    r = lambda x: [round(v, 4) for v in (x / batches).tolist()]
    return {
        "slots": model.moving,
        "says": r(says),
        "does": r(does),
        "ratio": round((says.sum() / does.sum()).item(), 3),
    }


def job_dropout(bench: Bench, runs: Path, out: Path, names=("clean", "full3")) -> dict:
    """Does switching dropout off, as sampling does, make the model hold still?"""
    result = {}
    for name in names:
        model, _ = MotionModel.load(runs / name / "motion.pt", bench.device)
        for mode in ("off", "on"):
            model.train(mode == "on")
            for held in (False, True):
                result[f"{name} dropout {mode} {'held' if held else 'seen'}"] = changes(
                    bench, model, held
                )
        model.eval()
        result[f"{name} dropout off full precision"] = changes(bench, model, False, autocast=False)
    return result


def longer(state: dict, context: int) -> dict:
    """Weights for a longer memory: the extra places start as copies of the last one."""
    when = state["when.weight"]
    extra = when[-1:].expand(max(context - len(when), 0), -1)
    return {**state, "when.weight": torch.cat([when, extra])[:context]}


def job_train(bench: Bench, runs: Path, out: Path, begin="clean", model=None, **options) -> dict:
    """Train from an earlier run (a lab run as "lab/NAME"), then see how it moves by itself."""
    from bitmap_face.motion.model import MotionConfig
    from bitmap_face.motion.train import TrainConfig, train

    if begin:
        source = out.parent / begin[4:] if begin.startswith("lab/") else runs / begin
        saved = torch.load(source / "motion.pt", map_location="cpu", weights_only=True)
        config = MotionConfig(**{**saved["config"], **(model or {})})
        torch.save({"state": longer(saved["state"], config.context)}, "/tmp/begin.pt")
    else:
        config = MotionConfig(**(model or {}))
    data = {
        "codes": bench.codes,
        "talk": bench.talk,
        "start": bench.start,
        "length": bench.length,
        "held": bench.held,
    }
    log = train(data, config, TrainConfig(**options), out, begin="/tmp/begin.pt" if begin else None)
    net, _ = MotionModel.load(out / "motion.pt", bench.device)
    return {
        "log": log[-3:],
        "best": min(v["bits_per_face"] for v in log),
        "changes": {k: changes(bench, net, k == "held") for k in ("seen", "held")},
        "held": diagnose(bench, net),
    }


def job_words(bench: Bench, runs: Path, out: Path, keep: int = 128) -> dict:
    """Once: the language model's word states, cut to their `keep` widest directions."""
    with np.load(runs.parent / "basis512.npz") as z:
        center, scale, turn = (torch.as_tensor(z[k], device=bench.device) for k in z.files)
    states = np.load(runs.parent / "words_states.npy", mmap_mode="r")
    parts = []
    for i in range(0, len(states), 50000):
        x = torch.as_tensor(np.array(states[i : i + 50000]), device=bench.device).float()
        parts.append(((x - center) / scale) @ turn[:, :keep])
    x = torch.cat(parts)
    spread = x[1:].std(0)
    x = (x - x[1:].mean(0)) / spread[0].clamp(min=1e-6)  # wide directions stay wider
    x[0] = 0  # no word
    with np.load(runs.parent / "words.npz") as z:
        tracks = {k: z[k] for k in ("now", "soon", "who")}
    np.savez(out / "words.npz", states=x.half().cpu().numpy(), **tracks)
    return {"shape": list(x.shape), "spread": (spread / spread[0])[::16].tolist()}


def run(job: str, data: Path, meaning: Path, runs: Path, out: Path, args: dict) -> dict:
    began = time.time()
    torch.set_float32_matmul_precision("high")
    bench = Bench.load(data, meaning)
    from bitmap_face.motion import selfplay

    jobs = {**globals(), **vars(selfplay)}
    result = jobs[f"job_{job}"](bench, runs, out, **args)
    result = {"job": job, "args": args, "seconds": round(time.time() - began), **result}
    (out / f"{job}.json").write_text(json.dumps(result, indent=1))
    return result
