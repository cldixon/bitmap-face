"""
Draw every recording again, with the mouth read from the raw jaw and lips.

The first drawings of the recordings lost most of how mouths follow words: a smoothed jaw, and
steps of the knob too small to show. Here the mouth is open when jaw and lips rise above their
own low point of the moment, each on the person's own scale, speaking or not. Every frame also
gets the sounds of the person's own words (`sounds.py`), and smiles, brows and heads lose the
moves that are undone at once, by the cheapest track under a price for each move.

It runs by itself wherever there is a processor and the bucket, and carries on where it stopped:

    python -m bitmap_face.direct.redraw --parts 1     # one fortieth, to see what it costs
    python -m bitmap_face.direct.redraw --parts 40

Variables: BUCKET, ENDPOINT, ACCESS_KEY_ID, SECRET_ACCESS_KEY, REGION. It reads the tracks and
word lists that are in the bucket and the recordings from the dataset's own public host, and
writes `redrawn/tracks.npz`, `redrawn/drawn_NN.npz` (what `modal_app.load_drawn` takes) and
`redrawn/report.json`. The recordings are CC BY-NC 4.0: nothing learned or drawn from them goes
in a public place. `recordings.json` holds only the dataset's names of the recordings used.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import resource
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from multiprocessing import get_context
from pathlib import Path
from typing import Self

import numpy as np

from bitmap_face.direct.sounds import sounds
from bitmap_face.motion.knobs import AU, MOVING

FPS, HOST = 15, "https://dl.fbaipublicfiles.com/seamless_interaction/improvised/train/"
PARTS = 40  # as in modal_app.py
JAW, LIPS = AU.index("JawDrop"), AU.index("LipsParts")
SHARE = 0.7  # of the lips in a mouth; the jaw has the rest
NEAR, BAR, LET_GO = 3, 0.25, 0.6  # frames either side, height that opens, share that keeps open
#: What a move must be worth, in steps of the knob times frames, for the knobs made steadier.
PRICE = {"curve": 1.4, "raise": 1.4, "tilt_": 1.4, "turn_x": 1.26, "turn_y": 1.26, "tilt": 1.26}
POORLY = 0.4  # weight of a recording whose mouth hardly follows its words
SPEECH = 300  # frames of speech it takes to tell


def mouth(moves: np.ndarray, valid: np.ndarray, speaking: np.ndarray) -> np.ndarray:
    """(frames, 2) jaw and lips of a whole recording -> (frames,) steps 0 (shut) or 2 to 6."""
    said = speaking & valid
    if not said.any():
        return np.zeros(len(moves), np.uint8)
    height = np.zeros(len(moves))
    for one, share in zip(moves.astype(float).T, (1 - SHARE, SHARE)):
        low, high = np.percentile(one[valid], 10), np.percentile(one[said], 90)
        height += share * (one - low) / max(high - low, 0.05)
    around = np.lib.stride_tricks.sliding_window_view(
        np.pad(height, NEAR, mode="edge"), 2 * NEAR + 1
    )
    rise = height - np.sort(around, axis=-1)[:, int(0.4 * NEAR)]
    rise /= max(np.percentile(rise[said], 85), 1e-3)
    out, is_open = np.zeros(len(moves), np.uint8), False
    steps = np.clip(np.rint(1 + 4 * height), 2, 6).astype(np.uint8)
    for i, r in enumerate(rise):
        is_open = r > (BAR * LET_GO if is_open else BAR)
        if is_open:
            out[i] = steps[i]
    return out


def steady(track: np.ndarray, price: float) -> np.ndarray:
    """(frames,) steps -> the track with the least distance from it plus `price` a move."""
    top = int(track.max()) + 1
    if top == 1:
        return track.copy()
    away = np.abs(np.arange(top)[None] - track[:, None].astype(float))
    cost, back = away[0], np.zeros((len(track), top), np.int8)
    for t in range(1, len(track)):
        best = int(cost.argmin())
        move = cost[best] + price < cost
        back[t] = np.where(move, best, np.arange(top))
        cost = np.where(move, cost[best] + price, cost) + away[t]
    out, at = np.empty_like(track), int(cost.argmin())
    for t in range(len(track) - 1, -1, -1):
        out[t], at = at, back[t, at]
    return out


def steadied(steps: np.ndarray) -> np.ndarray:
    """(frames, 15) knobs in steps, with the knobs in PRICE made steadier."""
    out = steps.copy()
    for i, name in enumerate(MOVING):
        key = name if name in PRICE else name[:5]
        if key in PRICE:
            out[:, i] = steady(steps[:, i], PRICE[key])
    return out


def follows(opened: np.ndarray, said: np.ndarray, expected: np.ndarray) -> float:
    """
    How closely a mouth keeps to its words: the correlation, within speech and with slow changes
    taken out, between it and what the sounds around each frame lead one to expect. `expected`
    (lags * 8,) was fitted once on training people. NaN with too little speech.
    """
    speech = said[:, -1] > 0
    if speech.sum() < SPEECH:
        return float("nan")
    lags = len(expected) // said.shape[1] // 2
    wide = np.pad(said / 255, ((lags, lags), (0, 0)))
    near = np.lib.stride_tricks.sliding_window_view(wide, 2 * lags + 1, axis=0)
    guess = (near.transpose(0, 2, 1).reshape(len(said), -1) @ expected)[speech]
    quick = opened - np.convolve(np.pad(opened * 1.0, 7, mode="edge"), np.ones(15) / 15, "valid")
    quick = quick[speech]
    if not quick.std() or not guess.std():
        return 0.0
    return float(np.corrcoef(guess, quick)[0, 1])


def fetched(url: str, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if getattr(e, "code", 0) in (403, 404) or i == tries - 1:
                raise
            time.sleep(2**i)
    raise AssertionError


def spoken(transcript: bytes) -> tuple[list[str], np.ndarray]:
    """A transcript's words and their (begin, end) seconds, in the order the word rows count."""
    said = [
        (w["word"], w["start"], w["end"])
        for line in transcript.decode().splitlines()
        if line.strip()
        for w in json.loads(line)["words"]
        if "start" in w and "end" in w
    ]
    at = np.array([w[1:] for w in said], np.float32).reshape(-1, 2).astype(float)
    fine = np.flatnonzero(np.isfinite(at).all(1))
    fine = fine[np.argsort(at[fine, 0], kind="stable")]
    return [said[i][0] for i in fine], at[fine]


def recording(name: str) -> dict:
    """From the dataset: jaw and lips at FPS, which frames are good, and the words."""
    moves = np.load(io.BytesIO(fetched(f"{HOST}movement/FAUValue/{name}.npy")))
    valid = np.load(io.BytesIO(fetched(f"{HOST}movement/is_valid/{name}.npy"))).ravel() > 0
    words, at = spoken(fetched(f"{HOST}metadata/transcript/{name}.jsonl"))
    return _halved(moves, valid, words, at)


def packed(file: bytes) -> dict:
    """The same from one of the .npz files of the first hundred hours."""
    with np.load(io.BytesIO(file)) as z:
        return _halved(z["fau"], z["valid"], [str(w) for w in z["word"]], z["word_time"])


def _halved(moves, valid, words, at) -> dict:
    n = len(moves) // 2
    moves = moves[: 2 * n : 2][:, [JAW, LIPS]].astype(np.float32)
    good = valid[: 2 * n : 2] & np.isfinite(moves).all(1)
    return {"moves": np.nan_to_num(moves), "valid": good, "whole": valid, "words": words, "at": at}


def place(now: np.ndarray, who: np.ndarray, first_row: int, starts: np.ndarray) -> int | None:
    """
    The frame of its recording that a segment begins on. Word rows count a person's own words
    from `first_row`, so the frames where a word appears say it; most of them have to agree.
    """
    began = np.flatnonzero((now[1:] != now[:-1]) & (who[1:] == 1)) + 1
    which = now[began] - first_row
    fits = (which >= 0) & (which < len(starts))
    if not fits.any():
        return None
    starts = np.maximum.accumulate(starts)
    guess = np.ceil(starts[which[fits]] * FPS - 1e-4).astype(int) - began[fits]
    values, count = np.unique(guess, return_counts=True)
    best = int(values[count.argmax()])
    agree = (np.abs(guess - best) <= 1).sum()
    return best if best >= 0 and agree > len(guess) / 2 else None


def read_again(rec: dict, book: dict, expected: np.ndarray) -> dict:
    """A whole recording's mouth, sounds, and how well they go together."""
    n = len(rec["valid"])
    said = sounds(rec["words"], rec["at"], n, FPS, book)
    steps = mouth(rec["moves"], rec["valid"], said[:, -1] > 0)
    good = rec["valid"]
    return {"open": steps, "sounds": said, "sync": follows((steps > 0)[good], said[good], expected)}


def draw(part: int, tracks: dict) -> dict:
    """Every PARTS-th recording as an ordinary face and as one of the cast, as `draw_part` does."""
    from bitmap_face.direct.cast import cast, member, ordinary

    start, length, held = tracks["start"], tracks["length"], tracks["held"]
    mine = np.arange(part, len(start), PARTS)
    bits = np.empty((2, length[mine].sum(), 128), np.uint8)
    portraits, at = np.empty((2, len(mine), 128), np.uint8), 0
    for i, j in enumerate(mine):
        rng = np.random.default_rng([7, j])
        poses, back = np.unique(
            tracks["knobs"][start[j] : start[j] + length[j]], axis=0, return_inverse=True
        )
        moving = (tracks["low"] + poses * tracks["size"]).astype(np.float32)
        some = cast(bool(held[j]))
        for take, who in enumerate((ordinary(rng), member(some[rng.integers(len(some))], rng))):
            drawn = np.packbits(who.act(moving).reshape(len(moving), -1).astype(bool), axis=1)
            bits[take, at : at + length[j]] = drawn[back.ravel()]
            portraits[take, i] = np.packbits(who.portrait().astype(bool))
        at += length[j]
    return {"bits": bits, "portraits": portraits}


class Bucket:
    def __init__(self) -> None:
        import boto3
        from botocore.config import Config

        self.name = os.environ["BUCKET"]
        self.s3 = boto3.client(
            "s3", endpoint_url=os.environ["ENDPOINT"], region_name=os.environ.get("REGION", "auto"),
            aws_access_key_id=os.environ["ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["SECRET_ACCESS_KEY"],
            config=Config(s3={"addressing_style": "virtual"}, retries={"max_attempts": 8}),
        )  # fmt: skip

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.name, Key=key)["Body"].read()

    def put(self, key: str, arrays: dict | bytes) -> None:
        if isinstance(arrays, dict):
            held = io.BytesIO()
            np.savez_compressed(held, **arrays)
            arrays = held.getvalue()
        self.s3.put_object(Bucket=self.name, Key=key, Body=arrays)

    def has(self, key: str) -> bool:
        found = self.s3.list_objects_v2(Bucket=self.name, Prefix=key, MaxKeys=1)
        return any(o["Key"] == key for o in found.get("Contents", []))


def arrays(file: bytes) -> dict:
    with np.load(io.BytesIO(file)) as z:
        return {k: z[k] for k in z.files}


def plan(bucket: Bucket, tracks: dict) -> tuple[list, list, dict]:
    """
    Which recording each segment is from: (source, name) by segment, None where nobody knows, and
    the row of that recording's first own word; the files of the first hundred hours by name.
    """
    names = json.loads(Path(__file__).with_name("recordings.json").read_text())
    start, length, now = tracks["start"], tracks["length"], tracks["now"]
    offset, lists = 0, []
    for key in ("words_all", "words_mix3"):
        z = arrays(bucket.get(f"modal/bitmap-face-motion/{key}.npz"))
        firsts = np.searchsorted(z["tokens"], z["index"]) + offset + 1
        lists.append((offset, firsts, names[key]))
        offset += len(z["tokens"]) + (1 if key == "words_all" else 0)
    files, runs = {}, []
    folder = "project-files/motion/seamless_100h/"
    manifest = json.loads(bucket.get(folder + "manifest.json"))
    for shard in sorted({m["shard"] for m in manifest}):
        with tarfile.open(fileobj=io.BytesIO(bucket.get(folder + shard))) as t:
            for one in t:
                files[one.name.removesuffix(".npz")] = t.extractfile(one).read()
    for m in manifest:  # their segments are their good stretches, in order
        with np.load(io.BytesIO(files[m["file_id"]])) as z:
            good = z["valid"]
        edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0])) // 2
        runs += [(m["file_id"], a, b - a) for a, b in zip(edges[::2], edges[1::2])]
    source, first, j = [None] * len(start), [0] * len(start), 0
    for name, a, n in runs:
        if j < names["first"] and length[j] == n:
            source[j], first[j], j = name, -int(a) - 1, j + 1  # below 0: the frame is known
    if j != names["first"]:
        raise ValueError(f"only {j} of the first {names['first']} segments were found")
    for j in range(names["first"], len(start)):
        row = int(now[start[j] : start[j] + length[j]].max())
        _, firsts, known = lists[1] if row > lists[1][0] else lists[0]
        which = int(np.searchsorted(firsts, row, "right")) - 1
        if row and str(which) in known:
            source[j], first[j] = known[str(which)], int(firsts[which])
    return source, first, files


_SHARED: dict = {}


def _read_one(name: str):
    try:
        kept = _SHARED["files"].get(name)
        rec = packed(kept) if kept else recording(name)
        again = read_again(rec, _SHARED["book"], _SHARED["expected"])
    except Exception as e:  # noqa: BLE001  a recording that is gone must not stop the rest
        return name, None, None, repr(e)[:200]
    return name, again, rec["at"][:, 0], None


def _steady_one(j: int):
    t = _SHARED["tracks"]
    return j, steadied(t["knobs"][t["start"][j] : t["start"][j] + t["length"][j]])


def _draw_one(part: int):
    began = time.process_time()
    _SHARED["bucket"]().put(f"{_SHARED['out']}drawn_{part:02}.npz", draw(part, _SHARED["tracks"]))
    return part, time.process_time() - began


def prepare(bucket: Bucket, segments: np.ndarray, pool: Callable, say: Callable) -> dict:
    """The tracks with new mouths, sounds, steadier faces and weights, for `segments`."""
    import cmudict

    tracks = arrays(bucket.get("modal/bitmap-face-motion/dot2/tracks.npz"))
    tracks["sounds"] = np.zeros((len(tracks["now"]), 8), np.uint8)
    source, first, files = plan(bucket, tracks)
    expected = np.load(io.BytesIO(bucket.get("project-files/direct/dot-2/mouths/v2/syncrule.npy")))
    expected = expected.reshape(-1, 10)[:, :8].ravel()
    _SHARED.update(files=files, book=cmudict.dict(), expected=expected, tracks=tracks)
    start, length = tracks["start"], tracks["length"]
    by: dict[str, list[int]] = {}
    for j in segments:
        if source[j]:
            by.setdefault(source[j], []).append(int(j))
    weight, lost, count, alike = np.zeros(len(start)), {}, 0, []
    with pool(6) as workers:  # most of their time goes to waiting for downloads
        for name, again, starts, wrong in workers.map(_read_one, by):
            count += 1
            if count % 500 == 0:
                say(f"{count} of {len(by)} recordings read")
            if wrong:
                lost[name] = wrong
                continue
            for j in by[name]:
                s = slice(start[j], start[j] + length[j])
                at = (
                    -first[j] - 1 if first[j] < 0
                    else place(tracks["now"][s], tracks["who"][s], first[j], starts)
                )  # fmt: skip
                if at is None or at + length[j] > len(again["open"]):
                    continue
                here = slice(at, at + length[j])
                old = tracks["knobs"][s, MOVING.index("open")].copy()
                tracks["knobs"][s, MOVING.index("open")] = again["open"][here]
                tracks["sounds"][s] = again["sounds"][here]
                usual = tracks["weight"][j]
                weight[j] = usual * (POORLY if again["sync"] < 0.1 else 1)
                if old.std() > 0.3 and again["open"][here].std() > 0 and len(old) > 150:
                    alike.append(np.corrcoef(old, again["open"][here])[0, 1])
    with pool(1) as workers:
        for j, steps in workers.map(_steady_one, [int(j) for j in segments], chunksize=16):
            tracks["knobs"][start[j] : start[j] + length[j]] = steps
    say(
        json.dumps({
            "recordings": len(by), "lost": len(lost), "segments": len(segments),
            "without a recording": int((weight[segments] == 0).sum()),
            "hours to train on": round(float(length[weight > 0].sum() / FPS / 3600), 1),
            "new mouth against the old, median correlation": round(float(np.median(alike or [0])), 3),
            "some lost": dict(list(lost.items())[:5]),
        })
    )  # fmt: skip
    tracks["weight"] = weight  # 0: still the old mouth, so not to be learned from
    return tracks


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--parts", type=int, default=1, help=f"how many of the {PARTS} to draw")
    ask.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ask.add_argument("--out", default="redrawn/")
    a = ask.parse_args()
    began, bucket, report = time.time(), Bucket(), []

    def say(text: str) -> None:
        report.append(f"{(time.time() - began) / 60:.1f} min  {text}")
        print(report[-1], flush=True)

    def pool(times: int) -> _Forked:
        return _Forked(a.workers * times)

    whole = a.parts >= PARTS
    wanted = list(range(min(a.parts, PARTS)))
    key = a.out + ("tracks.npz" if whole else f"tracks_first_{a.parts}.npz")
    if bucket.has(key):
        tracks = arrays(bucket.get(key))
        say("the tracks were ready")
    else:
        n = len(arrays(bucket.get("modal/bitmap-face-motion/dot2/tracks.npz"))["start"])
        segments = np.flatnonzero(np.isin(np.arange(n) % PARTS, wanted))
        tracks = prepare(bucket, segments, pool, say)
        bucket.put(key, tracks)
        say("tracks saved")
    _SHARED.update(tracks=tracks, out=a.out, bucket=Bucket)
    left = [p for p in wanted if not bucket.has(f"{a.out}drawn_{p:02}.npz")]
    with _Forked(a.workers) as workers:
        for part, seconds in workers.map(_draw_one, left):
            say(f"part {part} drawn, {seconds:.0f} s of processor")
    lengths = tracks["length"][np.isin(np.arange(len(tracks["length"])) % PARTS, wanted)]
    minutes, hours = (time.time() - began) / 60, lengths.sum() / FPS / 3600
    most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    use = {
        "minutes": round(minutes, 1),
        "GB in the largest process": round(most, 1),
        "workers": a.workers,
        "hours of faces": round(hours, 1),
    }
    say("done " + json.dumps(use))
    bucket.put(a.out + f"report_{a.parts}.json", json.dumps(report).encode())


class _Forked:
    """Processes that see _SHARED as it was when they started, without copying it."""

    def __init__(self, workers: int) -> None:
        self.pool = get_context("fork").Pool(workers)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.pool.terminate()

    def map(self, do, items, chunksize: int = 1):
        return self.pool.imap_unordered(do, items, chunksize=chunksize)


if __name__ == "__main__":
    main()
