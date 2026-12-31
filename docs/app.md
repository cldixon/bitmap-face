# The website

```
browser ──> app/server (Bun, on Railway) ──> bitmap_face/express/modal_serve.py (GPU, on Modal)
```

The server keeps the Modal key, so the browser never sees it. The GPU sleeps two minutes after the last
message, and the first message after that waits about half a minute.

Anyone can see the pages, the clips and the dataset examples. Chat and Annotations ask for a password, and the
server refuses their requests without it. After ten wrong passwords from one address, or 300 from everywhere,
nobody there can try for 15 minutes.

Colours, type, components and icons all come from one package,
[`app/packages/design`](../app/packages/design/README.md).

## Run it

```sh
cd app && bun install
bun run dev:server     # needs the variables listed in server/index.ts, e.g. in app/.env
bun run dev            # http://localhost:5173, in a second terminal
bun test && bun run check
```

TypeScript stays at version 6, because 7 can't check Svelte files under Bun yet
([oven-sh/bun#39747](https://github.com/oven-sh/bun/issues/39747)).

## Deploy it

**The website** deploys itself from `main` when a push touches a path in the Railway service's watch
patterns: `app/`, `web/face32/`, the decoder in `data/face32/`, `bitmap_face/express/versions.json` and
`.dockerignore`. If the Dockerfile starts copying something else, add it there. The service needs:

- `RAILWAY_DOCKERFILE_PATH=app/Dockerfile`
- `RAILWAY_RUN_UID=0`, to write to its volume
- the variables listed in `app/server/index.ts`

**The models** are deployed to Modal by hand, as `bitmap_face/express/modal_serve.py` describes. A change
that needs both goes to Modal first. The versions on offer are in `bitmap_face/express/versions.json`. Keep
the `dot-` ids, because saved clips and answers go by them.

## Send and fetch data

Annotations, dataset examples and pre-drawn clips live on the Railway volume. They partly come from
non-commercial recordings, so keep them out of this repository.
The site shows dataset examples to anyone, so a new source needs its credit and licence in
`app/src/lib/datasets.ts`.

```sh
export FACE_CHAT_URL=https://...  ANNOTATIONS_KEY=...
python -m bitmap_face.annotations push lines.jsonl
python -m bitmap_face.annotations pull answers.jsonl            # for training
python -m bitmap_face.annotations pull test.jsonl --set test    # only for comparing models, never for training
python -m bitmap_face.datasets examples.json                    # dataset examples and clips
```

To ask a new kind of question, add a mode to `app/src/lib/tasks.ts` and its buttons to
`app/src/Annotate.svelte`. A clip pushed with `"asked": false` is kept but makes no question. When a dataset changes, update `app/src/lib/datasets.ts`. The lines
that an empty chat offers are in `app/src/lib/starters.ts`.
