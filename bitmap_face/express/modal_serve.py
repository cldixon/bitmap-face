"""
The live chat's model, on Modal: Qwen and every version of the face behind a private URL.

    modal volume put bitmap-face-states FILE.pt faces/NAME.pt    # then name it in versions.json
    modal deploy bitmap_face/express/modal_serve.py              # prints the URL
    python -c 'import modal; print(modal.Cls.from_name("bitmap-face-chat", "Live")().check.remote())'
    modal workspace proxy-tokens create --name bitmap-face-chat  # the caller's key
    modal workspace proxy-tokens allow TOKEN_ID main             # if it says "invalid credentials"

Run it from the repository root, with the client `modal_app.py` describes. The
caller is `app/`'s server, which keeps the key; a browser never sees this URL.

    POST /chat   {messages, version, past, portrait} -> one JSON object a line, as `chat.events`
                 writes them, or `Chat.act` for a face that moves. `version` is an id in
                 versions.json, the first if left out; `past` and `portrait`, the picture of
                 who to be, are described in perform.py
    POST /sit    {version, portrait} -> that character sitting quietly, in the same way
    POST /wake   {opening} once the model is loaded: a face to show until the first reply.
                 Sent while somebody is typing

**Waking.** About 36 s from nothing, and 21 s from a memory snapshot, which Modal
takes by itself after a deploy (one measurement each, on a T4).

**Cost.** Nothing runs until a request arrives, and Modal turns away a request
without the key. There is never more than one GPU, and it is let go IDLE_SECONDS
after the last request. That wait is billed: shorter is cheaper, longer means
fewer slow first messages.

**Adding a version.** Upload its files under new names, add it to versions.json and
deploy, then deploy the app, which offers what that file lists. Do not overwrite a file:
Modal skips a deploy whose code has not changed, and the memory snapshot would go on
answering with what it was taken with. The files of the moving faces learned from
recordings under CC BY-NC 4.0: they stay on the volume, out of this repository.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from bitmap_face.express import modal_app
from bitmap_face.express.modal_app import MOUNT, modal

if TYPE_CHECKING:
    from fastapi import Request

    from bitmap_face.express.chat import Chat
    from bitmap_face.express.perform import Performer

APP_NAME = "bitmap-face-chat"
HEADS = f"{MOUNT}/heads"
FACES = f"{MOUNT}/faces"
IDLE_SECONDS = 120


def lines(events: Iterator[dict]) -> Iterator[bytes]:
    """Events as newline-delimited JSON."""
    for event in events:
        yield json.dumps(event, separators=(",", ":")).encode() + b"\n"


def service(chat: Chat, performer: Performer):
    """The web app described above."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse

    from bitmap_face.express.chat import MAX_BODY, MAX_NEW_TOKENS, check_messages, events
    from bitmap_face.express.perform import VERSIONS, check_past, check_portrait, version

    api = FastAPI(openapi_url=None)

    async def answer(request: Request) -> StreamingResponse:
        body = await request.body()
        try:
            if len(body) > MAX_BODY:
                raise ValueError(f"the conversation must be under {MAX_BODY} bytes")
            asked = json.loads(body)
            messages = check_messages(asked)
            face = version(asked.get("version", VERSIONS[0]["id"]))
            past = check_past(asked.get("past"), performer.context)
            portrait = check_portrait(asked.get("portrait"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if face["kind"] == "moving":
            reply = chat.act(performer, face["id"], messages, past, MAX_NEW_TOKENS, portrait)
        else:
            reply = events(chat.reply, messages, MAX_NEW_TOKENS)
        return StreamingResponse(lines(reply), media_type="application/x-ndjson")

    async def sit(request: Request) -> StreamingResponse:
        body = await request.body()
        try:
            asked = json.loads(body) if len(body) <= MAX_BODY else None
            asked = asked if isinstance(asked, dict) else {}
            face, portrait = (
                version(asked.get("version", "")),
                check_portrait(asked.get("portrait")),
            )
            if portrait is None or not face.get("portrait"):
                raise ValueError("expected a version that takes a portrait, and the portrait")
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        quiet = performer.sit(face["id"], portrait)
        return StreamingResponse(lines(quiet), media_type="application/x-ndjson")

    opening = {"opening": base64.b64encode(performer.opening).decode()}

    async def wake(request: Request) -> JSONResponse:
        return JSONResponse(opening)  # reaching here means the model is loaded

    # Not decorators: with `from __future__ import annotations`, FastAPI could not
    # resolve a `Request` that is only imported for the type checker.
    api.router.add_route("/chat", answer, methods=["POST"])
    api.router.add_route("/sit", sit, methods=["POST"])
    api.router.add_route("/wake", wake, methods=["POST"])
    return api


if modal is not None:  # pragma: no cover - needs a Modal account
    app = modal.App(APP_NAME)

    @app.cls(
        image=modal_app.with_package(modal_app.base_image.pip_install("fastapi>=0.115")),
        gpu=modal_app.GPU,
        memory=8192,
        volumes={MOUNT: modal_app.volume},
        max_containers=1,
        scaledown_window=IDLE_SECONDS,
        timeout=300,
        retries=0,
        # Imports and weights are restored from memory instead of loaded again.
        enable_memory_snapshot=True,
    )
    class Live:
        @modal.enter(snap=True)
        def load(self) -> None:  # there is no GPU yet while the snapshot is taken
            from bitmap_face.express.chat import Chat
            from bitmap_face.express.perform import VERSIONS, Performer

            head = Path(HEADS) / VERSIONS[0]["head"]
            self.chat = Chat.load(head, dtype="float16", device="cpu")
            self.performer = Performer.load(Path(FACES))

        @modal.enter(snap=False)
        def start(self) -> None:
            from bitmap_face.express.perform import VERSIONS

            self.chat.host.to("cuda")
            self.performer.to("cuda")
            # The first pass through the GPU is slow; spend it before anyone waits on it.
            hi = [{"role": "user", "content": "hi"}]
            for _ in self.chat.reply(hi, max_new_tokens=2):
                pass
            for _ in self.performer.perform(
                VERSIONS[-1]["id"], self.chat.host, hi, iter(["hi"]), rest=0
            ):
                pass

        @modal.method()
        def check(self) -> dict[str, dict]:
            """How each version's reply to one message ended, and how long its start took."""
            from bitmap_face.express.chat import MAX_NEW_TOKENS, events
            from bitmap_face.express.perform import VERSIONS

            found = {}
            ask = [{"role": "user", "content": "I finally got the job!"}]
            for v in VERSIONS:
                if v["kind"] == "moving":
                    reply = self.chat.act(self.performer, v["id"], ask)
                else:
                    reply = events(self.chat.reply, ask, MAX_NEW_TOKENS)
                began = time.time()
                next(reply)
                first = round(time.time() - began, 2)
                found[v["id"]] = {"first": first, **next(e for e in reply if "done" in e)}
            return found

        @modal.asgi_app(requires_proxy_auth=True)
        def web(self):
            return service(self.chat, self.performer)
