"""
Let a version act out the stage.

    python -m bitmap_face.judge.enter --stage stage.npz --tokenizer tokenizer.pt \\
        --name words --motion moody.pt --reader reader.pt --note "mood read from words"

`--moods FILE` takes a (replies, frames, 7) array as .npy instead of a reader, already as
loud as it should be acted. A version built some other way can call `save` with its own
pictures: (replies, frames, 32, 32), true where a pixel is black, for the frames after
the opening. All it may look at is the stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bitmap_face.judge import REPLIES
from bitmap_face.judge.stage import OPENING
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.model import MotionModel
from bitmap_face.motion.mood import STRIDE, Reader, felt, frames, louder, pose, strong

TEMPERATURE = 1.05


def save(folder, name: str, pictures: np.ndarray, note: str, **extra) -> Path:
    shape = pictures.shape
    if shape[0] != len(REPLIES) or shape[2:] != (32, 32):
        raise ValueError(f"expected ({len(REPLIES)}, frames, 32, 32), got {shape}")
    path = Path(folder) / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    bits = np.packbits(pictures.reshape(*shape[:2], -1).astype(bool), axis=-1)
    np.savez_compressed(path, bits=bits, note=note, **extra)
    return path


def read_moods(stage, reader_path) -> np.ndarray:
    """What a reader makes of each reply's words, at full loudness."""
    reader, meta = Reader.load(reader_path)
    states = torch.as_tensor(stage["states"])
    at = slice(0, None, STRIDE)

    def track(k):
        return torch.as_tensor(stage[k][:, at].astype(np.int64))

    talk = torch.as_tensor(stage["talk"][:, OPENING:][:, at].astype(np.int64))
    with torch.no_grad():
        guess = reader(states[track("now")], states[track("soon")], track("who"), talk).numpy()
    n = stage["now"].shape[1]
    return np.stack([louder(frames(g, n), np.array(meta["spread"])) for g in guess])


def add_rule(stage, moods: np.ndarray, feelings: list, center, scale) -> np.ndarray:
    """The hand-written rule: angry and sad poses where the emotion head is sure."""
    poses = np.stack([pose(k, center, scale) for k in ("anger", "sadness")])
    out = moods.copy()
    for i in range(len(moods)):
        mine = stage["word_of"] == i
        said, at = stage["words"][mine], stage["word_at"][mine]
        first = np.r_[0, 1 + np.flatnonzero([w[-1] in ".!?" for w in said[:-1]])]
        out[i] = felt(moods[i], at[first, 0], strong(feelings[i]), poses)
    return out


def swapped(stage, moods: np.ndarray) -> np.ndarray:
    """Each face acts out some other reply, of a clearly different feeling, from its first word."""
    out = moods.copy()
    n = len(REPLIES)
    for i, r in enumerate(REPLIES):
        far = [j for j in range(n) if not set(REPLIES[j]["reads"]) & set(r["reads"])]
        j = far[(7 * i) % len(far)]
        a, b = stage["begin"][i], stage["begin"][j]
        t = np.arange(moods.shape[1]) - a + b
        out[i] = moods[j][t.clip(0, stage["end"][j] - 1)]
    return out


def act(stage, motion_path, moods: np.ndarray | None, seed: int = 0) -> np.ndarray:
    """(replies, frames, 15) codes after the opening."""
    model, _ = MotionModel.load(motion_path)
    if moods is not None:  # hand over from the recorded mood in half a second
        k = np.linspace(0, 1, 8)[None, :, None]
        moods = moods.astype(np.float32).copy()
        moods[:, :8] = stage["mood"][:, -1:] * (1 - k) + moods[:, :8] * k
        moods = torch.as_tensor(np.concatenate([stage["mood"], moods], 1))
    codes = model.roll(
        torch.as_tensor(stage["start"].astype(np.int64)),
        torch.as_tensor(stage["talk"].astype(np.int64)),
        TEMPERATURE,
        torch.Generator().manual_seed(seed),
        moods,
    )
    return codes.numpy().astype(np.uint8)


def draw(codes: np.ndarray, tokenizer_path) -> np.ndarray:
    from bitmap_face.wide import model as wide

    kinds, back = np.unique(codes.reshape(-1, codes.shape[-1]), axis=0, return_inverse=True)
    tokenizer = wide.load(tokenizer_path)
    faces = [
        tokenizer.detokenize(torch.as_tensor(k.astype(np.int64)))
        for k in np.array_split(kinds, len(kinds) // 2000 + 1)
    ]
    faces = torch.cat(faces).numpy() > 0.5
    return faces[back.reshape(-1)].reshape(*codes.shape[:2], 32, 32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name in ("stage", "tokenizer", "name", "motion", "note"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--reader")
    p.add_argument("--moods")
    p.add_argument("--rule", help="pickle of the emotion head's reading of every sentence")
    p.add_argument("--center", help=".npz with the moods' center and scale, for --rule")
    p.add_argument("--swap", action="store_true", help="control: act out another reply")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="entries")
    a = p.parse_args()
    with np.load(a.stage) as z:
        stage = {k: z[k] for k in z.files}
    moods = np.load(a.moods) if a.moods else read_moods(stage, a.reader) if a.reader else None
    if a.rule:
        import pickle

        with np.load(a.center) as z:
            moods = add_rule(
                stage, moods, pickle.loads(Path(a.rule).read_bytes()), z["center"], z["scale"]
            )
    if a.swap:
        moods = swapped(stage, moods)
    codes = act(stage, a.motion, moods, a.seed)
    extra = {} if moods is None else {"moods": moods.astype(np.float16)}
    path = save(a.out, a.name, draw(codes, a.tokenizer), a.note, codes=codes, **extra)
    print(path, f"{codes.shape[1] / FPS:.1f} s")


if __name__ == "__main__":
    main()
