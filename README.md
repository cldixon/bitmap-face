# Expressing Machines

**A language model with a face, drawn live in 32 × 32 black and white pixels.**

![Eight small black and white faces, among them a robot, an astronaut and a frog](docs/cast.png)

A face says a lot that words leave out. This project asks whether a model can learn to do that with
1,024 pixels, in the spirit of Susan Kare's icons for the early Macintosh.

Try it at [expressingmachines.cldixon.dev](https://expressingmachines.cldixon.dev). Chatting needs a password.

## How it works

```
your message ──> Qwen3.5-2B ──> the reply
                     │
                     └─ hidden states ──> Bit ──> a face, 15 times a second
```

Qwen writes the reply. **Bit**, a second and much smaller network, reads Qwen's hidden states and its own
last eight seconds of drawing, and draws the next face pixel by pixel. Nobody animates it or tells it when
to smile, blink or look away. It learned that from recordings of people in conversation, redrawn as small
faces. The pictures above are starting portraits: give Bit one, and it acts as that character.

## The models

| | What changed |
| --- | --- |
| **Bit 1** | Draws every pixel itself, but too slowly to chat |
| **Bit 1.1** | Fast enough to chat live |
| **Bit 2** | Takes on a character from a single picture |
| **Bit 2.1** | Fewer stray pixels and jitters. The newest |

Before Bit came Faces 1 to 3.2, which chose moods and movements for a separate decoder to draw. The chat
still offers them. In code and file names, Bit is often called `dot`, its old name.

**What still needs work:** Bit's mouth doesn't follow the words well yet, stray pixels still appear, and what
is said only weakly shapes the expression.

## Find your way around

| | |
| --- | --- |
| [`app/`](app) | The website: Bun and Svelte. Its look is in [`packages/design`](app/packages/design) |
| [`bitmap_face/direct/`](bitmap_face/direct) | Bit. Its training code is on the branches [`direct-head`](https://github.com/cldixon/expressing-machines/tree/direct-head) (Bit 1) and [`dot-2`](https://github.com/cldixon/expressing-machines/tree/dot-2) (Bit 2) |
| [`bitmap_face/express/`](bitmap_face/express) | Runs Qwen and the faces together, live on [Modal](https://modal.com) |
| [`bitmap_face/motion/`](bitmap_face/motion), [`wide/`](bitmap_face/wide), [`face32/`](bitmap_face/face32) | The earlier Faces |
| [`docs/app.md`](docs/app.md) | Running and deploying the website, and collecting annotations |

Much of the rest is from an earlier experiment, which asked language models to write faces as text.

## Run the tests

With [uv](https://docs.astral.sh/uv/) and [Bun](https://bun.sh):

```sh
uv run --group face --group express pytest
cd app && bun install && bun test
```

## Data and weights

Bit learned mostly from [Seamless Interaction](https://github.com/facebookresearch/seamless_interaction),
which is licensed for non-commercial use (CC BY-NC 4.0). Its weights and training data are therefore not in
this repository. The website's Datasets page lists every source.
