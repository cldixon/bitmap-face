"""
Lay the held-out replies out in time and give each an opening: eight quiet seconds of a
held-out person, drawn as one character. Every version continues the same openings.

    python -m bitmap_face.judge.stage --coded coded_x4.npz --mood mood.npz --out stage.npz

Reads the replies with the language model on Modal (a minute of one GPU).

In the file, for replies r and frames f (15 a second, the opening's 120 first):

    start  (r, 120, 15)  the opening, as codes      mood   (r, 120, 7)  its recorded mood
    talk   (r, 120 + n)  is the face speaking       who    (r, n)       whose word is latest
    now, soon  (r, n)    rows of `states`: the latest word, and the one 1.5 s ahead
    states (rows, 2048)  the language model's state at each word; row 0 is no word
    begin, end  (r,)     the reply, in frames after the opening
    words  (rows,)  word_at (rows, 2)  word_of (rows,)   text, seconds, reply (-1: theirs)
"""

from __future__ import annotations

import argparse

import numpy as np

from bitmap_face.judge import REPLIES
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.words import script

OPENING = 120


def openings(coded, moods, rng, skip=()) -> tuple[np.ndarray, np.ndarray]:
    """A quiet held-out stretch for each reply; every fourth is a bare face."""
    talk = coded["talk"]
    said = np.r_[0, np.cumsum(talk)]
    at, plain = [], []
    for a, n, held, bare in zip(coded["start"], coded["length"], coded["held"], coded["plain"]):
        if not held:
            continue
        for o in range(a, a + n - OPENING, OPENING):
            if said[o + OPENING] == said[o]:
                at.append(o)
                plain.append(bare)
    at, plain = np.array(at), np.array(plain)
    order = [rng.permutation(at[plain]), rng.permutation(at[~plain])]
    used, took, out = set(), [0, 0], []
    for r in range(len(REPLIES)):
        k = int(r % 4 != 0)
        while True:
            a = order[k][took[k]]
            took[k] += 1
            if a % len(moods) not in used and a not in skip:
                break
        used.add(a % len(moods))
        out.append(a)
    ix = np.array(out)[:, None] + np.arange(OPENING)
    return coded["codes"][ix], moods[ix % len(moods)].astype(np.float32), np.array(out)


def scenes(tokenize) -> list[dict]:
    out = []
    for r in REPLIES:
        s = script(r["say"].split(), r["ask"].split(), tokenize, 60)
        n = int((s["mine_at"][-1, 1] + 1.5) * FPS)
        out.append(s | {k: s[k][:n] for k in ("now", "soon", "who", "talk")})
    return out


def main() -> None:
    from transformers import AutoTokenizer

    from bitmap_face.motion import modal_app as gpu

    p = argparse.ArgumentParser()
    for name in ("coded", "mood", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--skip", type=int, nargs="*", default=[], help="openings not to use")
    a = p.parse_args()

    host = AutoTokenizer.from_pretrained(gpu.HOST)

    def tokenize(text):
        e = host(text, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], e["offset_mapping"]

    S = scenes(tokenize)
    longest = max(len(s["talk"]) for s in S)
    R = len(S)
    track = {k: np.zeros((R, longest), np.int32) for k in ("now", "soon", "who")}
    talk = np.zeros((R, OPENING + longest), bool)
    words, word_at, word_of, first = [""], [(0.0, 0.0)], [-1], 1
    for i, (s, r) in enumerate(zip(S, REPLIES)):
        n = len(s["talk"])
        talk[i, OPENING : OPENING + n] = s["talk"]
        track["who"][i, :n] = s["who"]
        for k in ("now", "soon"):
            track[k][i, :n] = np.where(s[k] > 0, s[k] + first - 1, 0)
        words += r["say"].split() + r["ask"].split()
        word_at += [*s["mine_at"], *s["theirs_at"]]
        word_of += [i] * len(s["mine_at"]) + [-1] * len(s["theirs_at"])
        first += len(s["tokens"])
    with np.load(a.coded) as z:
        coded = {k: z[k] for k in z.files}
    with np.load(a.mood) as z:
        moods = z["mood"]
    start, mood, opened = openings(coded, moods, np.random.default_rng(48), set(a.skip))
    with gpu.app.run():
        states = gpu.read_texts.remote(
            [s["ids"].astype(np.int32) for s in S], [s["tokens"] for s in S]
        )
    np.savez_compressed(
        a.out,
        id=np.array([r["id"] for r in REPLIES]),
        start=start,
        mood=mood,
        opened=opened,
        talk=talk,
        states=np.concatenate([np.zeros((1, states.shape[1]), np.float16), states]),
        begin=np.array([int(s["mine_at"][0, 0] * FPS) for s in S]),
        end=np.array([len(s["talk"]) for s in S]),
        words=np.array(words),
        word_at=np.array(word_at, np.float32),
        word_of=np.array(word_of),
        **track,
    )


if __name__ == "__main__":
    main()
