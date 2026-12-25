"""
Learn from someone's choices which mood suits which words.

Every annotated line has several takes, each with the moods it was acted to. A reader
guesses one mood track per line, and a take is as good as it is close to that guess. When
a person prefers take A to take B, the reader is moved so that A comes closer than B
(Bradley-Terry). Only the reader's last layer learns, and it is held near its old guesses,
because a few hundred choices are far fewer than the hours it learned from.

    python -m bitmap_face.motion.taste --data taste.npz --answers train.jsonl --reader reader.pt
    ... --out reader_taste.pt      # train on everything and save

Without `--out` it only checks: lines are split in five, each fifth is judged by a reader
that never saw it, and the share of choices it gets right is set beside the old reader's.

`--data` holds `states` (row 0 for no word), per-step tracks `now`, `soon`, `who`, `talk`
and `mood` (steps, takes, moods), and per line `line`, `start`, `length`, `begin` (the first
step shown). The 48 test replies are refused.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from bitmap_face.motion.mood import Reader

#: How often the person chose the first take: a tie says that neither is better.
SAID = {"first": 1.0, "second": 0.0, "both": 0.5, "neither": 0.5}

PARTS = 2


@dataclass
class Choice:
    line: str
    a: int
    b: int
    first: float


def choices(rows: list[dict]) -> list[Choice]:
    """The comparisons among annotation rows. A repeated question counts again."""
    out = []
    for r in rows:
        if r["set"] != "train":
            raise ValueError(f"{r['line']} is a test line: never learn from it")
        if r["mode"] == "compare":
            a, b = (int(r[k].rsplit("/", 1)[1]) for k in ("a", "b"))
            out.append(Choice(r["line"], a, b, SAID[r["verdict"]]))
    return out


class Lines:
    """All annotated lines in one padded batch, with the reader's hidden states worked out."""

    def __init__(self, data: dict, reader: Reader, spread):
        n, longest = len(data["line"]), int(max(data["length"]))
        self.at = {str(k): i for i, k in enumerate(data["line"])}
        self.spread = torch.as_tensor(spread, dtype=torch.float32)
        states = torch.as_tensor(data["states"])
        steps = np.minimum(np.arange(longest), np.asarray(data["length"])[:, None] - 1)
        steps = steps + np.asarray(data["start"])[:, None]
        real = np.arange(longest) < np.asarray(data["length"])[:, None]
        shown = real & (np.arange(longest) >= np.asarray(data["begin"])[:, None])
        self.shown = torch.as_tensor(shown)
        self.moods = torch.as_tensor(data["mood"][steps], dtype=torch.float32)  # n, t, takes, moods
        track = {k: torch.as_tensor(data[k][steps].astype(np.int64)) for k in ("who", "talk")}
        hidden = {}
        hook = reader.drop.register_forward_hook(lambda m, i, o: hidden.update(h=o))
        with torch.no_grad():
            for part in np.array_split(np.arange(n), n // 64 + 1):
                now, soon = (
                    states[torch.as_tensor(data[k][steps[part]].astype(np.int64))]
                    for k in ("now", "soon")
                )
                reader(now, soon, track["who"][part], track["talk"][part])
                hidden.setdefault("all", []).append(hidden["h"])  # the last drop is before `out`
        hook.remove()
        self.hidden = torch.cat(hidden["all"])

    def guess(self, out: torch.nn.Linear) -> torch.Tensor:
        return (out(self.hidden) / self.spread).clamp(-3.5, 3.5)

    def closeness(self, guess: torch.Tensor) -> torch.Tensor:
        """
        (lines, takes): minus the squared distance between the two average moods, in each
        of PARTS stretches of the clip. People judge a take by how it feels, not by the
        second at which each smile falls.
        """
        w = self.shown[..., None].float()
        part = (w.cumsum(1) * PARTS / w.sum(1, keepdim=True)).ceil() == torch.arange(1, PARTS + 1)
        part = part.float() * w  # n, t, parts
        part = part / part.sum(1, keepdim=True)
        far = torch.einsum("ntkm,ntp->nkpm", self.moods - guess[:, :, None], part)
        return -(far**2).mean((-1, -2))


def _arrays(lines: Lines, asked: list[Choice]):
    i = torch.tensor([lines.at[c.line] for c in asked])
    a, b = torch.tensor([c.a for c in asked]), torch.tensor([c.b for c in asked])
    return i, a, b, torch.tensor([c.first for c in asked])


def margins(lines: Lines, out: torch.nn.Linear, asked: list[Choice]) -> np.ndarray:
    """Positive where the reader too would choose the first take."""
    i, a, b, _ = _arrays(lines, asked)
    with torch.no_grad():
        s = lines.closeness(lines.guess(out))
    return (s[i, a] - s[i, b]).numpy()


def learn(
    lines: Lines,
    out: torch.nn.Linear,
    asked: list[Choice],
    hold: float = 0.3,
    steps: int = 200,
    lr: float = 0.01,
) -> torch.nn.Linear:
    """`hold` is how dearly each step away from the old guesses is paid for, on every line."""
    new = copy.deepcopy(out).requires_grad_(True)
    sure = torch.zeros((), requires_grad=True)  # log of how sharply closeness decides
    i, a, b, first = _arrays(lines, asked)
    with torch.no_grad():
        old = lines.guess(out)
    w = lines.shown[..., None].float()
    opt = torch.optim.Adam([*new.parameters(), sure], lr=lr)
    for step in range(steps):
        opt.param_groups[0]["lr"] = lr * (1 - step / steps)
        guess = lines.guess(new)
        s = lines.closeness(guess)
        # Summed, not averaged: more choices should be able to move the reader further.
        miss = F.binary_cross_entropy_with_logits(
            sure.exp() * (s[i, a] - s[i, b]), first, reduction="sum"
        )
        moved = ((guess - old) ** 2 * w).sum() / w.sum() / old.shape[-1]
        loss = miss / 100 + hold * moved
        opt.zero_grad()
        loss.backward()
        opt.step()
    return new.requires_grad_(False)


def right(margin: np.ndarray, asked: list[Choice]) -> np.ndarray:
    """1 where the margin agrees with the person, 0 where not; ties are left out as NaN."""
    said = np.array([c.first for c in asked])
    return np.where(said == 0.5, np.nan, (margin > 0) == (said > 0.5))


def check(lines: Lines, out, asked: list[Choice], folds: int = 5, seed: int = 0, **how):
    """Margins of the old reader, and of readers that never saw the line, for every choice."""
    names = sorted({c.line for c in asked})
    fold = dict(zip(names, np.random.default_rng(seed).permutation(len(names)) % folds))
    of = np.array([fold[c.line] for c in asked])
    new = np.zeros(len(asked))
    for f in range(folds):
        test = np.flatnonzero(of == f)
        seen = [c for c, g in zip(asked, of) if g != f]
        if len(test) and seen:
            new[test] = margins(lines, learn(lines, out, seen, **how), [asked[j] for j in test])
    return margins(lines, out, asked), new


def interval(before: np.ndarray, after: np.ndarray, asked: list[Choice], draws: int = 2000):
    """95% interval of the gain in the share right, redrawing whole lines."""
    names, of = np.unique([c.line for c in asked], return_inverse=True)
    gain, n = np.zeros(len(names)), np.zeros(len(names))
    kept = ~np.isnan(before)
    np.add.at(gain, of[kept], (after - before)[kept])
    np.add.at(n, of[kept], 1)
    take = np.random.default_rng(0).integers(0, len(names), (draws, len(names)))
    return np.percentile(gain[take].sum(1) / np.maximum(n[take].sum(1), 1), [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name in ("data", "answers", "reader"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--out")
    p.add_argument("--hold", type=float, default=0.3)
    a = p.parse_args()
    with open(a.answers) as f:
        asked = choices([json.loads(line) for line in f if line.strip()])
    reader, meta = Reader.load(a.reader)
    with np.load(a.data) as z:
        lines = Lines({k: z[k] for k in z.files}, reader, meta["spread"])
    before, after = check(lines, reader.out, asked, hold=a.hold)
    old, new = right(before, asked), right(after, asked)
    low, high = interval(old, new, asked)
    print(
        f"{len(asked)} comparisons on {len({c.line for c in asked})} lines, {np.isnan(old).sum()} ties"
    )
    print(f"agrees with the choice: before {np.nanmean(old):.0%}, after {np.nanmean(new):.0%}")
    print(f"gain {np.nanmean(new - old):+.0%} ({low:+.0%} to {high:+.0%})")
    if a.out:
        reader.out = learn(lines, reader.out, asked, hold=a.hold)
        reader.save(a.out, spread=meta["spread"], mean=meta["mean"], choices=len(asked))
        print("saved", a.out)


if __name__ == "__main__":
    main()
