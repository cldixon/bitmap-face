"""
A reply acted out while it is being written, by the faces that move.

    reply text --words--> Qwen again --states--> Reader --mood--> MotionModel --codes--> pictures

`motion/` says what the models are; this file runs them on text that is still arriving.
The reply is laid out in time as if it were spoken (`words.spoken_at`), and a frame is
drawn as soon as nothing still to be written could change it: its mood looks up to 4.5
seconds ahead in the reply, and half a second of smoothing looks a little further. Qwen
writes several times faster than anyone speaks, so that is a second's wait at the start
and none after. Frames come out the same as if the whole reply had been known.

**Reading it again.** The reader learned from conversations written the way
`words.as_chat` writes them, with no system prompt and one state per word. So the
words go through Qwen a second time, written like that, beside the pass that writes them.

**Nothing is kept here.** The motion model continues from the last eight seconds of the
face. The page has those: every frame it is sent is RECORD bytes, and it sends the first
STATE bytes of its latest frames back with the next message. So one version can carry on
from where another left the face.

The versions are listed in `versions.json`, oldest first, which the app reads too. To add
one, put its files in the volume's `faces/` folder under new names, add an entry, and
deploy both (see `modal_serve.py`).
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from bitmap_face.express.host import HFHost
from bitmap_face.motion.knobs import FPS
from bitmap_face.motion.model import QUIET, TALKING, MotionModel
from bitmap_face.motion.mood import MOOD, SIGMA, STRIDE, Reader, frames, louder, sooner
from bitmap_face.motion.words import LEAD, THEIRS, heard, last_tokens, spoken_at, talking
from bitmap_face.wide import model as wide
from bitmap_face.wide.space import BASE, render

VERSIONS: list[dict] = json.loads(Path(__file__).with_name("versions.json").read_text())
LAYER = 16  # of Qwen's 24: the one the readers learned from

CODES = 15
STATE = CODES + 1 + len(MOOD)  # codes, talking, mood: what the motion model needs to go on
RECORD = STATE + 32 * 32 // 8  # and the picture: 32 rows of 32 bits, high bit first, 1 is ink
MOOD_STEPS = 36  # a mood is within 3.5 of 0, and travels as one signed byte a number

PAUSE = 1.0  # seconds between the user's last word and the reply's first
REST = 20.0  # seconds the face goes on for after it has spoken
HANDOVER = 8  # frames over which the old mood gives way to the new
BLOCK = 5  # frames drawn at a time
WORTH = 10  # settled frames that make it worth reading on; a read costs the same for any few words

#: Who is speaking. The motion model keeps a face's looks, so this one face is everyone.
WHO = BASE.with_(eye_size=0.6)


def asleep() -> np.ndarray:
    """The picture the app shows while the model is let go: `app/src/lib/asleep.ts` holds it."""
    return render(WHO.with_(open_l=0, open_r=0, symbol="sleep"))


def version(name: str) -> dict:
    """The entry with this id, or ValueError."""
    for v in VERSIONS:
        if v["id"] == name:
            return v
    raise ValueError("there is no such version of the face")


def pack(codes: np.ndarray, talk: np.ndarray, mood: np.ndarray, pictures: np.ndarray) -> bytes:
    """(n, 15) codes, (n,) talking, (n, 7) moods, (n, 32, 32) pictures -> n records."""
    small = np.round(np.clip(mood, -3.5, 3.5) * MOOD_STEPS).astype(np.int8).view(np.uint8)
    bits = np.packbits(pictures.reshape(len(pictures), -1).astype(bool), axis=1)
    return np.concatenate(
        [codes.astype(np.uint8), talk[:, None].astype(np.uint8), small, bits], 1
    ).tobytes()


def unpack(state: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STATE bytes a frame -> codes, talking, moods."""
    rows = np.frombuffer(state, np.uint8).reshape(-1, STATE)
    mood = rows[:, CODES + 1 :].copy().view(np.int8).astype(np.float32) / MOOD_STEPS
    return rows[:, :CODES].astype(np.int64), (rows[:, CODES] > 0).astype(np.int64), mood


def check_past(text: object, context: int) -> bytes | None:
    """The `past` of a request body, or ValueError saying what is wrong with it."""
    if text is None:
        return None
    try:
        state = base64.b64decode(text, validate=True)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError) as e:
        raise ValueError("past should be base64") from e
    if not state or len(state) % STATE or len(state) > context * STATE:
        raise ValueError(f"past should be 1 to {context} frames of {STATE} bytes")
    return state


class Listener:
    """Qwen reading a conversation as `words.as_chat` writes it, a few words at a time."""

    def __init__(self, host: HFHost, messages: Sequence[dict[str, str]]) -> None:
        self.host, self.past = host, None
        *before, last = messages
        text = "".join(
            f"<|im_start|>{m['role']}\n{' '.join(m['content'].split())}<|im_end|>\n" for m in before
        )
        text += "<|im_start|>user"
        ends, glue = [], "\n"
        for word in last["content"].split():
            text += glue + word
            ends.append(len(text))
            glue = " "
        tokens = host.tokenize(text)
        states = self._read(tokens.ids)
        #: A state for each word of the user's message.
        self.theirs = states[last_tokens(np.array(ends), tokens.offsets)]
        self._next = "<|im_end|>\n<|im_start|>assistant\n"

    @torch.no_grad()
    def _read(self, ids: Sequence[int]) -> torch.Tensor:
        out = self.host.model(
            input_ids=torch.tensor([list(ids)], device=self.host.device),
            past_key_values=self.past,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        self.past = out.past_key_values
        return out.hidden_states[LAYER][0].float().cpu()

    def hear(self, words: Sequence[str]) -> torch.Tensor:
        """The states at the ends of the reply's next words."""
        ids: list[int] = []
        ends = []
        for word in words:
            ids += self.host.tokenize(self._next + word).ids
            ends.append(len(ids) - 1)
            self._next = " "
        return self._read(ids)[ends]


class Moods:
    """What a reader makes of a reply that is still being written."""

    def __init__(self, reader: Reader, spread: Sequence[float], smooth: bool, theirs) -> None:
        self.reader, self.spread, self.smooth = reader, np.array(spread), smooth
        n = len(theirs["states"])
        self.theirs_at = spoken_at(theirs["words"], 0.5)
        self.begin = (self.theirs_at[-1, 1] if n else 0.0) + PAUSE
        self.words: list[str] = []
        self.states = [torch.zeros(1, theirs["states"].shape[1]), theirs["states"]]
        self.whole = False
        #: How far past a frame its mood depends on: the look ahead, then the smoothing.
        self.reach = int(3 * SIGMA / 2 * FPS) if smooth else 0

    def add(self, word: str) -> None:
        """A word of the reply. Its state is needed by the next `read`, not before."""
        self.words.append(word)

    @property
    def mine_at(self) -> np.ndarray:
        return spoken_at(self.words, self.begin)

    @property
    def end(self) -> int:
        """The frame after the reply's last, once it is whole."""
        return int((self.mine_at[-1, 1] + 0.15) * FPS) + 1

    def known(self) -> int:
        """How many frames, from the start of the user's message, are settled so far."""
        if not self.words:
            return 0
        # Everything up to the newest word's start is known; what comes after it is not.
        last = self.mine_at[-1, 0] - LEAD - self.reader.cfg.ahead
        steps = int(last * FPS) // STRIDE  # the reader's steps 0..steps - 1 are settled
        return max((steps - 1) * STRIDE - self.reach, 0)

    @torch.no_grad()
    def read(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Moods and talking of the first `n` frames: no more than `known`, unless it is whole."""
        wanted = n
        if not self.whole:
            n += self.reach + STRIDE
        t = np.arange(n) / FPS
        theirs = len(self.theirs_at)
        now, _, who = heard(t, self.mine_at, self.theirs_at, 1 + theirs)
        # `heard` puts own words first; here theirs are, so that own ones can be added.
        now = np.where(who == THEIRS, now - len(self.words) - theirs, now)
        far = np.arange(n + round(self.reader.cfg.ahead * FPS)) / FPS
        _, soon, _ = heard(far, self.mine_at, self.theirs_at, 1 + theirs)
        soon = sooner(soon, self.reader.cfg.ahead)[:n]
        talk = talking(t, self.mine_at)
        states, at = torch.cat(self.states), slice(0, None, STRIDE)

        def one(x):
            return torch.as_tensor(x[at].astype(np.int64))

        guess = self.reader(
            states[one(now)][None], states[one(soon)][None], one(who)[None], one(talk)[None]
        )[0].numpy()
        if self.smooth:
            full = frames(guess, n)
        else:
            steps = np.arange(len(guess))
            full = np.stack([np.interp(np.arange(n) / STRIDE, steps, c) for c in guess.T], 1)
        return louder(full, self.spread).astype(np.float32)[:wanted], talk[:wanted]


class Performer:
    """Every moving version, and the one tokenizer that draws them all."""

    def __init__(self, tokenizer: wide.FaceTokenizer, versions: dict[str, dict]) -> None:
        self.tokenizer, self.versions, self.device = tokenizer, versions, "cpu"
        self.opening = self._opening()

    @classmethod
    def load(cls, folder: Path) -> Performer:
        motions: dict[str, MotionModel] = {}  # two versions may share one
        versions = {}
        for v in VERSIONS:
            if v["kind"] != "moving":
                continue
            if v["motion"] not in motions:
                motions[v["motion"]] = MotionModel.load(folder / v["motion"])[0]
            reader, meta = Reader.load(folder / v["reader"])
            versions[v["id"]] = {
                "motion": motions[v["motion"]],
                "reader": reader,
                "spread": meta["spread"],
                "temperature": v["temperature"],
                "smooth": v["smooth"],
            }
        return cls(wide.load(folder / "tokenizer.pt"), versions)

    def to(self, device: str) -> None:
        """Move what draws and moves. The readers are small and stay on the CPU."""
        self.device = device
        self.tokenizer.to(device)
        for v in self.versions.values():
            v["motion"].to(device)

    @property
    def context(self) -> int:
        return max(v["motion"].cfg.context for v in self.versions.values())

    def _opening(self, seconds: float = 10.0) -> bytes:
        """
        Records of WHO sitting quietly, for a page that has no face yet, by the newest
        version. Left to go on from a still picture it stays nearly still, so it talks to
        itself for eight seconds first, and those are dropped.
        """
        *_, newest = self.versions.values()
        look = self.tokenizer.tokenize(torch.from_numpy(render(WHO))[None])
        warm, n = 8 * FPS, int(seconds * FPS)
        mood = np.zeros((warm + n, len(MOOD)), np.float32)
        talk = np.r_[np.full(warm, TALKING), np.full(n, QUIET)]
        still = look.numpy(), np.zeros(1, np.int64), mood[:1]
        act = Act(self, newest, still, torch.Generator().manual_seed(0))
        blocks = [act.on(talk[i : i + 60], mood[i : i + 60]) for i in range(0, warm + n, 60)]
        return b"".join(blocks)[warm * RECORD :]

    def perform(
        self,
        name: str,
        host: HFHost,
        messages: Sequence[dict[str, str]],
        written: Iterator[str],
        past: bytes | None = None,
        *,
        rest: float = REST,
        seed: int | None = None,
    ) -> Iterator[dict]:
        """
        Act out a reply that arrives in pieces. Yields {frames, words}: records, base64,
        and [text, frame of this event it is said at] for the words that start in it. Then
        {spoken}, once, and frames of the face at rest until it stops.
        """
        v = self.versions[name]
        if past is None:
            past = b"".join(
                self.opening[i : i + STATE] for i in range(0, len(self.opening), RECORD)
            )
        g = torch.Generator(self.device)
        g.seed() if seed is None else g.manual_seed(seed)
        act = Act(self, v, unpack(past), g)
        listener = Listener(host, messages)
        said = {"words": messages[-1]["content"].split(), "states": listener.theirs}
        moods = Moods(v["reader"], v["spread"], v["smooth"], said)
        texts: list[str] = []
        first = done = int((moods.begin - PAUSE) * FPS)  # frames are counted from their message
        handed = act.mood[-1]

        def draw(upto: int) -> Iterator[dict]:
            nonlocal done
            if done >= upto:
                return
            heard = sum(map(len, moods.states)) - 1 - len(said["words"])
            if fresh := moods.words[heard:]:
                moods.states.append(listener.hear(fresh))
            mood, talk = moods.read(upto)
            at = np.ceil(moods.mine_at[:, 0] * FPS).astype(int)
            for a in range(done, upto, BLOCK):
                b = min(a + BLOCK, upto)
                k = np.clip((np.arange(a, b) - first) / (HANDOVER - 1), 0, 1)[:, None]
                feel = (handed * (1 - k) + mood[a:b] * k).astype(np.float32)
                records = act.on(talk[a:b].astype(np.int64), feel)
                spoken = [[texts[i], int(at[i]) - a] for i in np.flatnonzero((at >= a) & (at < b))]
                done = b
                yield {"frames": base64.b64encode(records).decode(), "words": spoken}

        for text in _words(written):
            texts.append(text)
            moods.add(text.strip())
            upto = moods.known()
            if upto >= done + WORTH:
                yield from draw(upto)
        if not texts:
            return
        moods.whole = True
        # Moods near the end depend on where the end is, so it is settled before drawing on.
        total = moods.end + int(rest * FPS)
        for event in draw(total):
            yield event
            if done - BLOCK < moods.end <= done:
                yield {"spoken": True}


class Act:
    """One face, going on frame by frame from its past."""

    def __init__(self, performer: Performer, v: dict, past, generator: torch.Generator) -> None:
        self.performer, self.motion, self.temperature = performer, v["motion"], v["temperature"]
        self.codes, self.talk, self.mood = past
        short = self.motion.cfg.context - len(self.codes)
        if short > 0:  # the first frame, held
            self.codes, self.talk, self.mood = (
                np.concatenate([np.repeat(x[:1], short, 0), x])
                for x in (self.codes, self.talk, self.mood)
            )
        self.generator = generator

    @torch.no_grad()
    def on(self, talk: np.ndarray, mood: np.ndarray) -> bytes:
        """The next len(talk) frames, as records."""
        n, c, device = len(talk), self.motion.cfg.context, self.performer.device
        codes = torch.as_tensor(self.codes[-c:], device=device)[None]
        talk = np.concatenate([self.talk[-c:], talk])
        mood = np.concatenate([self.mood[-c:], mood])
        new = self.motion.roll(
            codes,
            torch.as_tensor(talk, device=device)[None],
            self.temperature,
            self.generator,
            torch.as_tensor(mood, device=device)[None],
        )[0]
        pictures = self.performer.tokenizer.detokenize(new).cpu().numpy()
        new = new.cpu().numpy()
        self.codes = np.concatenate([self.codes, new])[-c:]
        self.talk, self.mood = talk[-c:], mood[-c:]
        return pack(new, talk[-n:], mood[-n:], pictures)


def _words(pieces: Iterator[str]) -> Iterator[str]:
    """Pieces of text -> whole words, each with the space before it."""
    text = ""
    for piece in pieces:
        text += piece
        while found := re.match(r"\s*\S+(?=\s)", text):
            yield found.group()
            text = text[found.end() :]
    if text.strip():
        yield text.rstrip()
