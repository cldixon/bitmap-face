"""
The thin end-to-end path: a message in, a reply out, and a face for every token of it.

    message --chat template--> Qwen --token by token--> reply text
                                 \\--hidden states--> FaceStream --> knobs --> the browser

The host writes and is read at the same time: the states the head sees are the
ones the host computes anyway to choose its next token. The head starts fresh at
the first token of the reply -- it was trained on bare comments, so it does not
read the user's message, though the host's states carry it.

    # talk to it: http://127.0.0.1:4401/face32/chat.html
    python -m bitmap_face.express.chat --head HEAD.pt
    # or write one exchange as a track for web/face32/track.html
    python -m bitmap_face.express.chat --head HEAD.pt --message "..." --out web/face32/tracks/NAME.json

The server listens on this machine only, answers one message at a time, and
keeps no conversation: the page sends the whole history with each message.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from bitmap_face.express import cache, demo
from bitmap_face.express.head import FaceHead, FaceStream, load_head
from bitmap_face.express.host import HFHost, make_host

if TYPE_CHECKING:
    from bitmap_face.express.perform import Performer

ROOT = cache.data.ROOT
PORT = 4401
SYSTEM = "You are a friendly companion. Reply in one to three short sentences of plain text."
#: What Qwen is told while the talk is about its face. Told always, it brings the face up
#: in answers about anything else, and gets sillier. Longer or more careful wording ("you
#: can't see it") made a 2B model deny having a face again.
FACE_SYSTEM = (
    "You are a friendly companion with an animated pixel face that moves as you talk. "
    "Only the user can see it. Reply in one to three short sentences of plain text."
)
#: Words that may be about the face. A wrong guess costs little: only the prompt differs.
_FACE = re.compile(
    r"\b(?:faces?|facial|expressions?|smil(?:e[sd]?|ing|ey)|frown\w*|grin(?:s|ned|ning)?"
    r"|blink\w*|wink\w*|eyes?|eyebrows?|mouth|pixel\w*|you(?:'re|\u2019re| are)? look(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
MAX_BODY = 96 * 1024
#: A stop for a reply that runs away, not a length to aim for: SYSTEM asks for short
#: ones, but a story somebody asked for runs to a few hundred tokens.
MAX_NEW_TOKENS = 600


def system_for(messages: Sequence[dict[str, str]]) -> str:
    """FACE_SYSTEM if either of the user's last two messages may be about the face, else SYSTEM."""
    asked = [m["content"] for m in messages if m["role"] == "user"][-2:]
    return FACE_SYSTEM if any(_FACE.search(text) for text in asked) else SYSTEM


class Chat:
    """A writing host and the head that reads it."""

    def __init__(self, host: HFHost, head: FaceHead, meta: dict) -> None:
        if meta["host"] != host.name:
            raise ValueError(f"this head reads {meta['host']}, not {host.name}")
        self.host, self.head, self.meta = host, head, meta

    @classmethod
    def load(cls, path: Path, **host_kwargs: Any) -> Chat:
        """A checkpoint from train.py, and the host it names."""
        head, meta = load_head(path)
        if not meta["host"].startswith("hf:"):
            raise ValueError(f"{path} was trained on {meta['host']}, which cannot write a reply")
        host = make_host(meta["host"], **host_kwargs)
        assert isinstance(host, HFHost)
        return cls(host, head, meta)

    def reply(
        self,
        messages: Sequence[dict[str, str]],
        *,
        system: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> Iterator[tuple[str, dict]]:
        """
        `(piece, frame)` for each token of the reply.

        The pieces join up to the reply. A piece is empty when its token holds
        only part of a character (emoji often span several tokens); the text
        arrives with the token that completes it.
        """
        reduce = tuple(self.meta["reduce"]) if self.meta.get("reduce") else None
        stream = FaceStream(self.head)
        for piece, states in self.write(messages, system, max_new_tokens, temperature, seed):
            frame, _ = demo.next_frame(stream, cache.reduced(states, reduce))
            yield piece, frame

    def write(
        self,
        messages: Sequence[dict[str, str]],
        system: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """
        `(piece, states)` for each token of a reply; the states are what the head reads.

        `system` defaults to `system_for(messages)`. The faces that move never see it:
        `Performer` reads the conversation again without one.
        """
        system = system_for(messages) if system is None else system
        prompt = self.host.chat_ids([{"role": "system", "content": system}, *messages])
        ids: list[int] = []
        done = ""
        for token, states in self.host.generate(
            prompt,
            self.meta["layers"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        ):
            ids.append(token)
            text = self.host.tokenizer.decode(ids, skip_special_tokens=True)
            piece = "" if text.endswith("\ufffd") else text[len(done) :]
            done += piece
            yield piece, states

    def act(
        self,
        performer: Performer,
        version: str,
        messages: Sequence[dict[str, str]],
        past: bytes | None = None,
        limit: int = MAX_NEW_TOKENS,
        portrait: bytes | None = None,
    ) -> Iterator[dict]:
        """
        What `events` streams, for a face that moves: {frames, words} as `Performer.perform`
        makes them, {done} once the reply has been spoken, then frames of the face at rest.
        """
        started, n = time.time(), 0

        def written() -> Iterator[str]:
            nonlocal n
            for piece, _ in self.write(messages, max_new_tokens=limit):
                n += 1
                yield piece

        def end() -> dict:
            seconds = round(time.time() - started, 2)
            return {"done": True, "tokens": n, "seconds": seconds, "cut": n >= limit}

        spoken = False
        acted = performer.perform(version, self.host, messages, written(), past, portrait=portrait)
        try:
            for event in acted:
                spoken = spoken or "spoken" in event
                yield end() if "spoken" in event else event
        except Exception as e:
            yield {"error": f"{type(e).__name__}: {e}"}
            raise
        if not spoken:  # it wrote nothing
            yield end()

    def track(
        self, message: str, *, note: str = "", ms_per_token: int = 220, **kwargs: Any
    ) -> dict:
        """One exchange in the format `demo.py` writes and track.html plays."""
        text, offsets, frames = "", [], []
        for piece, frame in self.reply([{"role": "user", "content": message}], **kwargs):
            offsets.append((len(text), len(text) + len(piece)))
            text += piece
            frames.append(frame)
        if not frames:
            raise ValueError("the host ended its reply without writing anything")
        return {
            "version": demo.VERSION,
            "kind": "face32-track",
            "source": "chat",
            "note": note,
            "prompt": message,
            "text": text,
            "host": self.host.name,
            "layers": list(self.meta["layers"]),
            "lookahead": self.meta.get("lookahead"),
            "ms_per_token": ms_per_token,
            "tokens": [{"start": a, "end": b} for a, b in demo.utf16_offsets(text, offsets)],
            "frames": frames,
        }


def check_messages(body: Any) -> list[dict[str, str]]:
    """The conversation in a request body, or ValueError saying what is wrong with it."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected {messages: [{role, content}, ...]}")
    for i, m in enumerate(messages):
        wanted = "assistant" if i % 2 else "user"
        if not isinstance(m, dict) or m.get("role") != wanted:
            raise ValueError(f"message {i} should have the role {wanted}")
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            raise ValueError(f"message {i} has no text")
    if len(messages) % 2 == 0:
        raise ValueError("the last message should be the user's")
    return [{"role": m["role"], "content": m["content"]} for m in messages]


Reply = Callable[[Sequence[dict[str, str]]], Iterator[tuple[str, dict]]]


def events(
    reply: Reply, messages: Sequence[dict[str, str]], limit: int | None = None
) -> Iterator[dict]:
    """
    What both servers stream, an object a line: {text, frame} per token, then {done}.

    A reply that fails part way ends in {error}, because by then the headers are
    sent and the page can only hear about it here; the exception still propagates.
    With `limit`, the most tokens `reply` writes, {done} says whether it was `cut` there.
    """
    started, n = time.time(), 0
    try:
        for piece, frame in reply(messages):
            n += 1
            yield {"text": piece, "frame": frame}
    except Exception as e:
        yield {"error": f"{type(e).__name__}: {e}"}
        raise
    end = {"done": True, "tokens": n, "seconds": round(time.time() - started, 2)}
    yield end if limit is None else {**end, "cut": n >= limit}


class _Handler(SimpleHTTPRequestHandler):
    """web/ and data/face32/ as static files, plus POST /api/chat."""

    def __init__(self, *args: Any, reply: Reply, busy: threading.Lock, **kwargs: Any) -> None:
        self.reply, self.busy = reply, busy
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def translate_path(self, path: str) -> str:
        prefix = "/data/face32/"
        if path.startswith(prefix):
            self.directory = str(ROOT / "data" / "face32")
            path = path[len(prefix) - 1 :]
        else:
            self.directory = str(ROOT / "web")
        return super().translate_path(path)

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            return self._json(404, {"error": "not found"})
        # A JSON content type makes other sites' pages ask first, and nothing here says yes.
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError(f"the conversation must be under {MAX_BODY} bytes")
            messages = check_messages(json.loads(self.rfile.read(length)))
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        if not self.busy.acquire(blocking=False):
            return self._json(409, {"error": "still answering the last message"})
        try:
            self._stream(messages)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page went away; stop generating
        finally:
            self.busy.release()

    def _stream(self, messages: list[dict[str, str]]) -> None:
        """`events`, one JSON object a line."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(event: dict) -> None:
            self.wfile.write(json.dumps(event, separators=(",", ":")).encode() + b"\n")
            self.wfile.flush()

        for event in events(self.reply, messages):
            send(event)


def server(reply: Reply, port: int = PORT) -> ThreadingHTTPServer:
    """The page and its API on 127.0.0.1; port 0 picks a free one."""
    handler = partial(_Handler, reply=reply, busy=threading.Lock())
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chat with a host while the face head reads it.")
    ap.add_argument("--head", type=Path, required=True, help="a checkpoint from train.py --save")
    ap.add_argument("--message", help="answer this once and write a track instead of serving")
    ap.add_argument("--out", type=Path, help="where the track goes (with --message)")
    ap.add_argument("--note", default="")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--dtype", default="float32", help="float32 for a CPU, bfloat16 for a GPU")
    ap.add_argument("--device", help="default: cuda if there is one, else cpu")
    args = ap.parse_args(argv)
    if bool(args.message) != bool(args.out):
        ap.error("--message and --out go together")

    chat = Chat.load(args.head, dtype=args.dtype, device=args.device)
    options = {"max_new_tokens": args.max_new_tokens, "seed": args.seed}
    if args.message:
        result = chat.track(args.message, note=args.note, **options)
        demo.write(result, args.out)
        print(f"{result['text']}\n{len(result['frames'])} tokens -> {args.out}")
        return
    with server(partial(chat.reply, **options), args.port) as s:
        print(f"chat  http://127.0.0.1:{s.server_address[1]}/face32/chat.html", flush=True)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
