"""
Judges' answers -> how each version did.

    python -m bitmap_face.judge.score --key round1_key.json --answers answers [--picks picks.json]

A judge writes PACK.json: {"01": {"fit": "A", "alive": "same", ...}, ...} for pairs and
{"01": {"feeling": "sad", "strength": 2}, ...} for faces alone. `--picks` is a person's
picks from the page, [{"reply", "a", "b", "pick"}], scored the same way and compared.

Uncertainty comes from redrawing whole replies, since judges of one sheet see the same
faces and are not independent.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

from bitmap_face.judge import REPLIES

REPLY = {r["id"]: r for r in REPLIES}
DRAWS = 4000
GROUPS = {
    "warm": {"warm"},
    "sad or angry": {"sad", "angry", "disgusted"},
    "the rest": {"scared", "surprised", "puzzled", "plain"},
}


def votes(key: dict, answers: dict, question: str) -> list[dict]:
    """One row per judged pair: `score` is 1 where the first version in the alphabet won."""
    out = []
    for name, held in key.items():
        pack, n = name.split("/")
        if len(held["shown"]) != 2 or n not in answers.get(pack, {}):
            continue
        said = answers[pack][n][question]
        a, b = held["shown"]
        score = {"A": 1.0, "B": 0.0, "same": 0.5}[said]
        first = a if said == "A" else b if said == "B" else None
        lo, hi = sorted((a, b))
        out.append(
            {
                "reply": held["reply"],
                "pair": (lo, hi),
                "score": score if a == lo else 1 - score,
                "won": first,
                "top": score,
                "judge": pack[-1],
            }
        )
    return out


def spread(rows: list[dict], value) -> tuple[float, float, float]:
    """The mean of `value(row)`, with a 95% interval over replies."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["reply"]].append(value(r))
    total = np.array([sum(v) for v in by.values()], float)
    count = np.array([len(v) for v in by.values()], float)
    ix = np.random.default_rng(0).integers(0, len(total), (DRAWS, len(total)))
    draws = total[ix].sum(1) / count[ix].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return total.sum() / count.sum(), lo, hi


def agreement(rows: list[dict]) -> tuple[float, int]:
    """How often two judges of the same pair, both of whom chose, chose the same one."""
    by = collections.defaultdict(list)
    for r in rows:
        if r["won"]:
            by[r["reply"], r["pair"]].append(r["won"])
    same = [x == y for v in by.values() for x, y in itertools.combinations(v, 2)]
    return float(np.mean(same)) if same else float("nan"), len(same)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--key", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--picks")
    p.add_argument("--out")
    a = p.parse_args()
    key = json.loads(Path(a.key).read_text())
    answers = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.answers).glob("*.json"))}
    result: dict = {}
    for question in ("fit", "alive"):
        rows = votes(key, answers, question)
        agree, n = agreement(rows)
        print(
            f"\n{question.upper()}: {len(rows)} votes, judges agree {agree:.0%} of {n}, "
            f"A chosen {np.mean([r['top'] for r in rows]):.0%}"
        )
        out = result[question] = {"votes": len(rows), "agree": agree, "pairs": {}, "wins": {}}
        for v in sorted({v for r in rows for v in r["pair"]}):
            mine = [
                r | {"s": r["score"] if r["pair"][0] == v else 1 - r["score"]}
                for r in rows
                if v in r["pair"]
            ]
            out["wins"][v] = spread(mine, lambda r: r["s"])
            print("  {:16} wins {:.0%} ({:.0%} to {:.0%})".format(v, *out["wins"][v]))
        for pair in sorted({r["pair"] for r in rows}):
            some = [r for r in rows if r["pair"] == pair]
            out["pairs"][" over ".join(pair)] = spread(some, lambda r: r["score"])
            print(
                "    {} over {}: {:.0%} ({:.0%} to {:.0%})".format(
                    *pair, *out["pairs"][" over ".join(pair)]
                )
            )
            for group, kinds in GROUPS.items():
                part = [r for r in some if REPLY[r["reply"]]["reads"][0] in kinds]
                if part:
                    got = spread(part, lambda r: r["score"])
                    out["pairs"][" over ".join(pair) + ": " + group] = got
                    print(
                        "        {:12} {:.0%} ({:.0%} to {:.0%})".format(group, *got),
                        len({r["reply"] for r in part}),
                        "replies",
                    )
    named = collections.defaultdict(list)
    for name, held in key.items():
        pack, n = name.split("/")
        if len(held["shown"]) == 1 and n in answers.get(pack, {}):
            said = answers[pack][n]["feeling"]
            named[held["shown"][0]].append({"reply": held["reply"], "said": said})
    print("\nNAMED FROM THE FACE ALONE")
    result["named"] = {}
    for v, rows in sorted(named.items()):
        # Judges who name a common feeling are often right by luck: compare with their own
        # answers dealt out to the wrong replies.
        said = [r["said"] for r in rows]
        luck = np.mean([s in REPLY[r["reply"]]["reads"] for r in rows for s in said])
        right = spread(rows, lambda r: r["said"] in REPLY[r["reply"]]["reads"])
        result["named"][v] = {"right": right, "luck": luck, "said": collections.Counter(said)}
        print(
            "  {:16} right {:.0%} ({:.0%} to {:.0%}), by luck {:.0%}".format(v, *right, luck),
            dict(collections.Counter(said).most_common()),
        )
    if a.picks:
        rows = votes(key, answers, "fit")
        judged = collections.defaultdict(list)
        for r in rows:
            judged[r["reply"], r["pair"]].append(r["score"])
        both = []
        for q in json.loads(Path(a.picks).read_text()):
            lo, hi = sorted((q["a"], q["b"]))
            s = np.mean(judged.get((q["reply"], (lo, hi)), [0.5]))
            won = q["a"] if q["pick"] == "a" else q["b"] if q["pick"] == "b" else None
            if won and s != 0.5:
                both.append((lo if s > 0.5 else hi) == won)
        print(f"\nPERSON: {len(both)} pairs both chose on, judges agree on {np.mean(both):.0%}")
        result["person"] = {"pairs": len(both), "agree": float(np.mean(both))}
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
