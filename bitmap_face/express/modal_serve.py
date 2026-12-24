"""
The live chat's model, on Modal: Qwen and the face head behind a private URL.

    modal volume put bitmap-face-states HEAD.pt heads/NAME.pt    # then name it in HEAD below
    modal deploy bitmap_face/express/modal_serve.py              # prints the URL
    modal workspace proxy-tokens create --name bitmap-face-chat  # the caller's key
    modal workspace proxy-tokens allow TOKEN_ID main             # if it says "invalid credentials"

Run it from the repository root, with the client `modal_app.py` describes. The
caller is `app/`'s server, which keeps the key; a browser never sees this URL.

    POST /chat   {messages} -> one JSON object a line, as `chat.events` writes them
    POST /wake   returns once the model is loaded; sent while somebody is typing

**Waking.** About 36 s from nothing, and 21 s from a memory snapshot, which Modal
takes by itself after a deploy (one measurement each, on a T4).

**Cost.** Nothing runs until a request arrives, and Modal turns away a request
without the key. There is never more than one GPU, and it is let go IDLE_SECONDS
after the last request. That wait is billed: shorter is cheaper, longer means
fewer slow first messages.

**Changing the head.** Upload it under a new name, change HEAD and deploy. Do not
overwrite the old file: Modal skips a deploy whose code has not changed, and the
memory snapshot would go on answering with the head it was taken with. The heads
already on the volume are `practice-1200` and `goemotions-full`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from bitmap_face.express import modal_app
from bitmap_face.express.modal_app import MOUNT, modal

APP_NAME = "bitmap-face-chat"
HEAD = f"{MOUNT}/heads/goemotions-full.pt"
IDLE_SECONDS = 120


def lines(events: Iterator[dict]) -> Iterator[bytes]:
    """Events as newline-delimited JSON."""
    for event in events:
        yield json.dumps(event, separators=(",", ":")).encode() + b"\n"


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

            self.chat = Chat.load(Path(HEAD), dtype="float16", device="cpu")

        @modal.enter(snap=False)
        def start(self) -> None:
            self.chat.host.to("cuda")
            # The first pass through the GPU is slow; spend it before anyone waits on it.
            for _ in self.chat.reply([{"role": "user", "content": "hi"}], max_new_tokens=2):
                pass

        @modal.asgi_app(requires_proxy_auth=True)
        def web(self):
            from fastapi import FastAPI, HTTPException, Request
            from fastapi.responses import Response, StreamingResponse

            from bitmap_face.express.chat import MAX_BODY, MAX_NEW_TOKENS, check_messages, events

            api = FastAPI(openapi_url=None)

            async def chat(request: Request) -> StreamingResponse:
                body = await request.body()
                try:
                    if len(body) > MAX_BODY:
                        raise ValueError(f"the conversation must be under {MAX_BODY} bytes")
                    messages = check_messages(json.loads(body))
                except ValueError as e:
                    raise HTTPException(400, str(e)) from e
                return StreamingResponse(
                    lines(events(self.chat.reply, messages, MAX_NEW_TOKENS)),
                    media_type="application/x-ndjson",
                )

            async def wake(request: Request) -> Response:
                return Response(status_code=204)  # reaching here means the model is loaded

            # Not decorators: with `from __future__ import annotations`, FastAPI could
            # not resolve a `Request` that is only imported inside this method.
            api.router.add_route("/chat", chat, methods=["POST"])
            api.router.add_route("/wake", wake, methods=["POST"])
            return api
