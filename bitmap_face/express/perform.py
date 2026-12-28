"""
A reply acted out while it is being written, by the faces that move.

    reply text --words--> Qwen again --states--> Reader --mood--> MotionModel --codes--> pictures
                                        \\--> DirectFace --> pictures

The Faces go the first way and the Bits the second, with no mood or code in between.
`motion/` and `direct/` say what the models are; this file runs them on text that is still
arriving.
The reply is laid out in time as if it were spoken (`words.spoken_at`), and a frame is
drawn as soon as nothing still to be written could change it: its mood looks up to 4.5
seconds ahead in the reply, and half a second of smoothing looks a little further. Qwen
writes several times faster than anyone speaks, so that is a second's wait at the start
and none after. Frames come out the same as if the whole reply had been known.

**Reading it again.** The reader learned from conversations written the way
`words.as_chat` writes them, with no system prompt and one state per word. So the
words go through Qwen a second time, written like that, beside the pass that writes them.

**Nothing is kept here.** A model continues from the last eight seconds of the face. The
page has those: every frame it is sent is RECORD bytes, and it sends its latest frames back
with the next message. So one version can carry on from where another left the face. The
codes of a Bit's frames are the nearest ones to its pictures, for a Face to go on from; a
Bit goes on from the pictures. A page from before the Bits sends only the first STATE
bytes of each, and the pictures are then drawn again from the codes.

**Characters.** A version with `portrait` in `versions.json` acts as whoever is in the 32x32
picture that comes with the message, any picture at all. Which ones to offer is up to the page.
It can start from the picture alone, and `Performer.sit` gives it a while of its own first.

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

from bitmap_face.direct.clocks import clocks
from bitmap_face.direct.model import LONGEST, DirectFace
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
STATE = CODES + 1 + len(MOOD)  # codes, talking, mood: what a motion model needs to go on
PICTURE = 32 * 32 // 8
RECORD = STATE + PICTURE  # and the picture: 32 rows of 32 bits, high bit first, 1 is ink
MOOD_STEPS = 36  # a mood is within 3.5 of 0, and travels as one signed byte a number

PAUSE = 1.0  # seconds between the user's last word and the reply's first
SITTING = 12.0  # seconds a new character is drawn for before anybody speaks
REST = 20.0  # seconds the face goes on for after it has spoken
LATER = 3.0  # seconds beyond `soon` that a Bit's third view of the words looks
HANDOVER = 8  # frames over which the old mood gives way to the new
BLOCK = 5  # frames drawn at a time
WORTH = 10  # settled frames that make it worth reading on; a read costs the same for any few words

#: Who is speaking. The motion model keeps a face's looks, so this one face is everyone.
WHO = BASE.with_(eye_size=0.6)


#: The same face awake: who a version that takes a portrait is, unless it is told.
ITSELF = np.packbits(render(WHO.with_(open_l=0.7, open_r=0.7)).astype(bool)).tobytes()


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


def _width(state: bytes) -> int:
    """Whole records or only their states: no past is long enough to be both."""
    return RECORD if len(state) % RECORD == 0 else STATE


def pictures(state: bytes) -> np.ndarray | None:
    """(n, 32, 32) pictures of the frames a page sent back, if it sent them."""
    if _width(state) != RECORD:
        return None
    rows = np.frombuffer(state, np.uint8).reshape(-1, RECORD)[:, STATE:]
    return np.unpackbits(rows, axis=1).reshape(-1, 32, 32)


def unpack(state: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames as a page sends them back -> codes, talking, moods."""
    rows = np.frombuffer(state, np.uint8).reshape(-1, _width(state))[:, :STATE]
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
    width = _width(state)
    if not state or len(state) % width or len(state) > context * width:
        raise ValueError(f"past should be 1 to {context} frames of {RECORD} bytes")
    return state


def check_portrait(text: object) -> bytes | None:
    """The `portrait` of a request body, or ValueError saying what is wrong with it."""
    if text is None:
        return None
    try:
        picture = base64.b64decode(text, validate=True)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError) as e:
        raise ValueError("portrait should be base64") from e
    if len(picture) != PICTURE:
        raise ValueError(f"portrait should be a 32x32 picture in {PICTURE} bytes")
    return picture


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


class Script:
    """A reply that is still being written, laid out in time after the message it answers."""

    def __init__(self, theirs: dict, ahead: float) -> None:
        n = len(theirs["states"])
        self.theirs_at = spoken_at(theirs["words"], 0.5)
        self.begin = (self.theirs_at[-1, 1] if n else 0.0) + PAUSE
        self.words: list[str] = []
        #: A row for no word, then theirs, then the reply's.
        self.states = [torch.zeros(1, theirs["states"].shape[1]), theirs["states"]]
        self.whole = False
        self.ahead = ahead  # seconds beyond `words.LEAD` that the model looks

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
        return max(int((self.mine_at[-1, 0] - LEAD - self.ahead) * FPS), 0)

    def tracks(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """`words.heard` for `n` frames and as many as `soon` looks past them, and talking."""
        t = np.arange(n) / FPS
        theirs = len(self.theirs_at)
        now, _, who = heard(t, self.mine_at, self.theirs_at, 1 + theirs)
        # `heard` puts own words first; here theirs are, so that own ones can be added.
        now = np.where(who == THEIRS, now - len(self.words) - theirs, now)
        far = np.arange(n + round(self.ahead * FPS)) / FPS
        _, soon, _ = heard(far, self.mine_at, self.theirs_at, 1 + theirs)
        return now, soon, who, talking(t, self.mine_at)


class Moods(Script):
    """What a reader makes of a reply that is still being written."""

    def __init__(self, reader: Reader, spread: Sequence[float], smooth: bool, theirs) -> None:
        super().__init__(theirs, reader.cfg.ahead)
        self.reader, self.spread, self.smooth = reader, np.array(spread), smooth
        #: How far past a frame its mood depends on: the look ahead, then the smoothing.
        self.reach = int(3 * SIGMA / 2 * FPS) if smooth else 0

    def known(self) -> int:
        steps = super().known() // STRIDE  # the reader's steps 0..steps - 1 are settled
        return max((steps - 1) * STRIDE - self.reach, 0)

    @torch.no_grad()
    def read(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Moods and talking of the first `n` frames: no more than `known`, unless it is whole."""
        wanted = n
        if not self.whole:
            n += self.reach + STRIDE
        now, soon, who, talk = self.tracks(n)
        soon = sooner(soon, self.ahead)[:n]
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
    """Every moving version, and the one tokenizer that draws the Faces."""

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
            if "painter" in v:
                painter = DirectFace.load(folder / v["painter"])[0]
                versions[v["id"]] = {
                    "painter": painter,
                    "guide": v["guide"],
                    "portrait": v.get("portrait", False),
                }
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
            v["painter" if "painter" in v else "motion"].to(device)

    @property
    def context(self) -> int:
        models = (v["painter" if "painter" in v else "motion"] for v in self.versions.values())
        return max(m.cfg.context for m in models)

    def _opening(self, seconds: float = 10.0) -> bytes:
        """
        Records of WHO sitting quietly, for a page that has no face yet, by the newest
        Face. Left to go on from a still picture it stays nearly still, so it talks to
        itself for eight seconds first, and those are dropped.
        """
        *_, newest = (v for v in self.versions.values() if "motion" in v)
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
        portrait: bytes | None = None,
        rest: float = REST,
        seed: int | None = None,
    ) -> Iterator[dict]:
        """
        Act out a reply that arrives in pieces. Yields {frames, words}: records, base64,
        and [text, frame of this event it is said at] for the words that start in it. Then
        {spoken}, once, and frames of the face at rest until it stops.
        """
        v = self.versions[name]
        g = torch.Generator(self.device)
        g.seed() if seed is None else g.manual_seed(seed)
        listener = Listener(host, messages)
        said = {"words": messages[-1]["content"].split(), "states": listener.theirs}
        if v.get("portrait"):
            part = Drawn(self, v, past, said, g, portrait or ITSELF)
        else:
            part = (Drawn if "painter" in v else Felt)(self, v, past or self.opening, said, g)
        script = part.script
        texts: list[str] = []
        done = part.first  # frames are counted from the start of their message

        def draw(upto: int) -> Iterator[dict]:
            nonlocal done
            if done >= upto:
                return
            heard = sum(map(len, script.states)) - 1 - len(said["words"])
            if fresh := script.words[heard:]:
                script.states.append(listener.hear(fresh))
            part.plan(upto)
            at = np.ceil(script.mine_at[:, 0] * FPS).astype(int)
            for a in range(done, upto, BLOCK):
                b = min(a + BLOCK, upto)
                records = part.on(a, b)
                spoken = [[texts[i], int(at[i]) - a] for i in np.flatnonzero((at >= a) & (at < b))]
                done = b
                yield {"frames": base64.b64encode(records).decode(), "words": spoken}

        for text in _words(written):
            texts.append(text)
            script.add(text.strip())
            upto = script.known()
            if upto >= done + WORTH:
                yield from draw(upto)
        if not texts:
            return
        script.whole = True
        # What it does near the end depends on where the end is, so it is settled before drawing on.
        total = script.end + int(rest * FPS)
        for event in draw(total):
            yield event
            if done - BLOCK < script.end <= done:
                yield {"spoken": True}

    def sit(
        self, name: str, portrait: bytes, seconds: float = SITTING, *, seed: int | None = None
    ) -> Iterator[dict]:
        """A character sitting quietly, from its picture on: {frames, words} with no words."""
        v = self.versions[name]
        if not v.get("portrait"):
            raise ValueError("this version of the face is always itself")
        g = torch.Generator(self.device)
        g.seed() if seed is None else g.manual_seed(seed)
        nobody = {"words": [], "states": torch.zeros(0, v["painter"].hear[0].in_features)}
        part = Drawn(self, v, None, nobody, g, portrait)
        n = int(seconds * FPS)
        part.plan(part.first + n)
        for a in range(part.first, part.first + n, BLOCK):
            records = part.on(a, min(a + BLOCK, part.first + n))
            yield {"frames": base64.b64encode(records).decode(), "words": []}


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


class Felt:
    """A reply acted by a motion model, led by the moods a reader finds in the words."""

    def __init__(self, performer: Performer, v: dict, past: bytes, said: dict, g) -> None:
        self.script = Moods(v["reader"], v["spread"], v["smooth"], said)
        self.first = int((self.script.begin - PAUSE) * FPS)
        self.act = Act(performer, v, unpack(past), g)
        self.handed = self.act.mood[-1]

    def plan(self, upto: int) -> None:
        """Read what is needed to act the frames before `upto`."""
        self.mood, self.talk = self.script.read(upto)

    def on(self, a: int, b: int) -> bytes:
        """Frames `a` to `b`, as records. They are asked for in order."""
        k = np.clip((np.arange(a, b) - self.first) / (HANDOVER - 1), 0, 1)[:, None]
        feel = (self.handed * (1 - k) + self.mood[a:b] * k).astype(np.float32)
        return self.act.on(self.talk[a:b].astype(np.int64), feel)


class Drawn:
    """
    A reply acted by a model that draws every picture itself, from the states of the words. One
    that takes a `portrait` may have no past, and starts from the portrait.
    """

    def __init__(
        self, performer: Performer, v: dict, past: bytes | None, said: dict, g,
        portrait: bytes | None = None,
    ) -> None:  # fmt: skip
        self.script = Script(said, LATER)
        self.first = int((self.script.begin - PAUSE) * FPS)
        self.performer, self.model, self.guide = performer, v["painter"], v["guide"]
        self.generator = g
        c = self.model.cfg.context
        if past:
            codes, talk, _ = unpack(past)
            faces = pictures(past)
            if faces is None:
                codes = torch.as_tensor(codes, device=performer.device)
                faces = performer.tokenizer.detokenize(codes).cpu().numpy()
        else:
            assert portrait, "nothing to start from"
            talk, faces = np.zeros(1, np.int64), _picture(portrait)[None]
        if portrait:
            # A page that shows a new character's picture sends it many times over. Left to go
            # on from stillness the face stays still, so only the last of those is a past.
            moved = np.flatnonzero((faces != faces[0]).any((1, 2)))
            from_ = max(moved[0] - 1 if len(moved) else len(faces) - 1, len(faces) - c)
            keep = np.arange(from_, len(faces))
        else:  # it learned from whole pasts only, so the first frame is held
            keep = np.r_[np.zeros(max(c - len(talk), 0), np.int64), np.arange(len(talk))[-c:]]
        self.faces, self.before = self._ink(faces[keep])[None], talk[keep]
        self.portrait = self._ink(_picture(portrait))[None] if portrait else None

    def _ink(self, bits: np.ndarray) -> torch.Tensor:
        return torch.tensor(bits, device=self.performer.device).float() * 2 - 1

    def plan(self, upto: int) -> None:
        # The clocks look a little further than the frames that are wanted.
        now, soon, who, talk = self.script.tracks(upto + LONGEST)
        soon = np.stack([soon, sooner(soon, LATER)], 1)[: len(now)]
        rows = np.concatenate([now[:, None], soon], 1)
        # What was on the page before is given the words of the message it was hearing, unless
        # the face was still speaking an earlier reply, whose words are gone.
        c = len(self.before)
        at = np.arange(self.first - c, len(now))
        rows, who = rows[at.clip(0)], who[at.clip(0)]
        rows[at < 0] = who[at < 0] = 0
        rows[:c][self.before > 0] = who[:c][self.before > 0] = 0
        self.rows, self.who = rows, who
        self.talk = np.r_[self.before, talk[self.first :]].astype(np.int64)
        self.clocks = clocks(rows[:, 0], who, self.talk)
        self.states = torch.cat(self.script.states).to(self.performer.device)

    @torch.no_grad()
    def on(self, a: int, b: int) -> bytes:
        device, n = self.performer.device, b - a
        b += len(self.before) - self.first
        a = b - n - self.faces.shape[1]  # where the faces it goes on from begin

        def one(x):
            return torch.as_tensor(x[a:b].astype(np.int64), device=device)[None]

        more = {}
        if self.portrait is not None:
            more = {"portrait": self.portrait, "clocks": one(self.clocks)}
        # In whole precision, which on a T4 is faster than half for a face at a time.
        new = self.model.roll(
            self.faces, self.states[one(self.rows)], one(self.who), one(self.talk),
            self.guide, generator=self.generator, **more,
        )  # fmt: skip
        self.faces = torch.cat([self.faces, new], 1)[:, -self.model.cfg.context :]
        ink = (new[0] > 0).to(torch.uint8)
        codes = self.performer.tokenizer.tokenize(ink).cpu().numpy()
        return pack(codes, self.talk[b - n : b], np.zeros((n, len(MOOD))), ink.cpu().numpy())


def _picture(bits: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bits, np.uint8)).reshape(32, 32)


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
