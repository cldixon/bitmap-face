# bitmap-face

Can a language model work natively in a 1-bit bitmap format?

A 16 x 10 Macintosh face has two equally valid written forms — a grid of filled
and empty cells, and rows of hex — and both are text, so any model can emit
either. The open question is whether it holds both at once. This asks for a face
in both forms and checks them against each other.

Three outcomes, all worth recording:

| Result | Reading |
| --- | --- |
| Grid reads as a face, hex agrees | It works in this space |
| Grid reads as a face, hex disagrees | It can draw but not encode — the step done by hand in 1983 |
| Neither | It does not work in this space |

Experiments only. The interactive editors live in the blog repo; this produces
the data those posts draw on.

## Running

Needs an Anthropic API key:

```sh
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
set -a; . ./.env; set +a
```

```sh
bitface expressions                         # the standard set
bitface draw happy                          # one face, one call — the atomic unit
bitface draw happy --target transcribe
bitface run --model claude-opus-5 --replicates 3
bitface run --references 0                  # blind: no examples at all
bitface suite --model claude-sonnet-5 --effort medium -n 2 \
        --references 4 --reference-set shapes --no-copy
bitface export --to ../website/src/data/face-runs
bun run panel                               # control panel at :4400
```

Every run writes a complete record to `data/runs/`, malformed and missing faces
included — keeping only the successes would throw away the most interesting
material and would bias the corpus toward whichever faces were copied most
closely from the references.

## The axes

| Flag | What it varies |
| --- | --- |
| `--model` | Haiku 4.5, Sonnet 5, Opus 5 |
| `--target` | `both` · `grid_only` · `hex_only` · `transcribe` |
| `--batch` | `all` (one call for the set) or `one` (a call each) |
| `--references` | ROM faces shown as examples; `0` is the blind control |
| `--context` | prior faces shown when drawing one at a time |
| `--effort` | `low`…`max`; unavailable on Haiku 4.5 |
| `--replicates` | independent runs of the same cell |

The four targets answer different questions. **`both`** asks for the grid and the
hex together and measures whether they agree — consistency inside one
generation. **`grid_only`** is the control: does being asked for hex at all
degrade the drawing? **`hex_only`** asks whether it can compose directly in the
encoded form, with no grid to work from. **`transcribe`** hands it a grid from
the ROM and asks only for the hex — transcription is deterministic on our side,
so there is exact ground truth, which separates *can it encode* from *can it
encode while also composing a face*.

## What the record holds

```jsonc
{
  "run":   { "model": …, "references": 6, "input_tokens": …, "well_formed": 8, "agreed": 8 },
  "faces": [{
    "expression":     "laughing",
    "grid":           ["················", …],  // 10 rows, as drawn
    "hex":            ["0000", …],              // 10 rows, as the model wrote them
    "hex_from_grid":  ["0000", …],              // what a correct conversion gives
    "faults":         [],                       // per-row, named
    "well_formed":    true,
    "agrees":         true,
    "differing_rows": []
  }]
}
```

## Findings so far

Superseded. The numbers below came from runs where each model invented its own
expressions, so they were never comparable face to face — Sonnet drew *Laughing*
and *Crying* while Haiku drew *love* and *cool*, and part of "Haiku did worse"
was "Haiku attempted harder faces". Those runs have been dropped; the standard
expression set exists to fix exactly this.

What survived and is worth re-testing:

- Sonnet 5 with references produced 80 rows of hex that all matched their own
  grids. Opus 5 matched that at a third of the output tokens.
- Blind, Sonnet's failures were all the same error: `····█······█····`
  written `0808` when it is `0810` — it loses count crossing the middle of the
  row, which is the error a person doing this by hand makes. Pinned as a test in
  `tests/test_bitmap.py`.
- Haiku's failures were a different species: whole rows unrelated to its own
  grid, not near misses.
- Haiku swung between 3/4 and 1/7 agreement on the same condition, so single
  runs prove very little. Hence `--replicates`.


## 32 x 32: a face vocabulary and a 16-number latent

The experiments above ask whether a language model can *draw* a face as text.
`bitmap_face/face32/` starts on a different question: what is the smallest
continuous space every face we care about lives in? If it is small, a head
bolted onto a language model can emit a handful of numbers per token instead of
1,024 pixels, and a decoder draws the face fast enough to animate beside the
text.

**Why 32 x 32.** It is the classic Mac icon size, and the room it adds over
16 x 10 is exactly the room expression needs: brows that slope, lids that press
or droop, a mouth that can be open, toothy or lopsided, and visible intensity
between "a little sad" and "crying". At 16 x 10 most of those collapse to the
same few pixels. Rows are 32 bits, so the hex form is eight digits a row and
`bitmap.py` handles it unchanged.

**The vocabulary** is procedural. `parts.py` draws a face from 26 knobs (eye
openness, gaze, lid tilt, brow slope, mouth curve, teeth, tears and so on);
`emotions.py` names 23 expressions as anchor points in that knob space, from the
basic-emotion families plus the conversational states a face beside a chat
needs most (thinking, confused, skeptical, bored, embarrassed). Intensity is the
line from neutral to the anchor. The 93 keyframes are committed in both written
forms in `data/face32/vocabulary.jsonl`. The style lives in the space of 32 x 32
Mac icons without reproducing any particular one; nothing is traced.

**The autoencoder** is a small convolutional VAE (16-number latent, ~0.7M
decoder parameters) trained on 40,000 faces sampled around the keyframes --
blends of two expressions, glances, blinks -- because a live face spends most
of its time *between* named expressions. A light KL term keeps the space packed
so straight lines between faces decode to motion rather than glitches, and a
tiny readout predicts the knobs from the latent so the next stage can check
what a latent says without decoding it.

```sh
uv sync --group face                      # adds torch + numpy
python -m bitmap_face.face32.vocab        # rewrite data/face32/vocabulary.jsonl
python -m bitmap_face.face32.train        # CPU, ~13 min on 4 cores
python -m bitmap_face.face32.preview      # data/face32/preview.html
```

`data/face32/metrics.json` holds the numbers from the committed checkpoint
(`autoencoder.pt`), and `preview.html` shows playback through the latent,
interpolations, every keyframe beside its reconstruction, and each latent
dimension swept on its own.

## A live face in the browser

`web/face32/` is the runtime: anything that can name an expression can drive a
face, and the decoder runs in the tab.

```
weights, intensity  --knobs_for-->  26 knobs  --mapper-->  16 numbers  --decoder-->  32 x 32 bits
```

**Mixing happens in knob space.** A face head will predict an expression
mixture and an intensity, and "half way to happy" is only a real half-strength
face where intensity was defined: on the committed checkpoint the latent
midpoint between neutral and an anchor decodes about 23 pixels away from it.
`targets.py` blends the named anchors (`knobs_for`) and a small MLP (`Mapper`)
turns the 26 knobs into the latent without drawing anything. A linear map is
not enough (R^2 0.76), so the mapper sees each knob together with a few sines
and cosines of it and a flag for the 0.5 line the renderer's switches flip at.
The latent stays the wire format: a server can send 16 numbers a frame, or a
mixture and let the page do the rest.

**Blinks, glances and easing are the player's**, not the model's.
`player.js` eases between targets along knob space, blinks every few seconds,
and glances about while a face is held. A target sent as a latent is shown
exactly; overlays are applied through the latent-to-knobs readout and carried
back as a difference.

```sh
uv sync --group face
python -m bitmap_face.face32.targets       # train the mapper: ~5 min on 4 shared cores
python -m bitmap_face.face32.export_web    # data/face32/decoder.{bin,json} + test fixture
bun run panel                              # then http://localhost:4400/face32/
bun test web/face32                        # JS decoder against Python, no server needed
```

Any static server at the repo root works too (`python -m http.server`, then
`/web/face32/`). The page has a slider per expression, an intensity slider, and
a typed timeline -- rows of `expression, intensity, seconds`, where an
expression can be a mixture such as `thinking:2 + worried:1`.

Measured on the committed files (`data/face32/mapper_metrics.json`, and the
tests print the rest):

| | |
| --- | --- |
| JS decode vs Python, 93 keyframes | identical, every pixel |
| JS decode vs Python, 200 random latents | 204,799 of 204,800 pixels (float16 weights) |
| JS decode time | about 1 ms a frame (WebAssembly SIMD); 6.6 ms in the plain-JS fallback |
| `decoder.bin` | 1.42 MB, float16 |
| knobs -> mapper -> decoder vs the true render | 2.61 wrong pixels a face, 2,000 held-out mixtures |
| ... the same faces through the encoder instead | 0.71 (the floor the autoencoder sets) |

The decoder is written twice in `decoder.js`: a WebAssembly SIMD kernel
(`kernel.wat`, a kilobyte, committed as base64) and plain loops that do the
same float32 arithmetic in the same order. They agree to the last bit, so the
fallback is also the reference. The mapper is only trusted near the vocabulary:
knobs drawn uniformly at random are faces the autoencoder never saw and cannot
draw from any latent (about 51 wrong pixels through its own encoder).

## Labels and a text baseline

`bitmap_face/express/` is the layer between the faces and a model that chooses
among them. The plan is a small head on a frozen language model that predicts,
per token, a mixture over a short list of states plus an intensity. This is
what it will be trained on and what it has to beat.

**Teaching labels.** The 23 face32 expressions are a drawing vocabulary; as
labels they ask a labeller to choose between two strengths of one state, treat
a wink as a mood, and leave out the states a chat face sits in most.
`labels.py` puts 23 teaching labels on top of them without editing them: each
is a path through knob space, a mixture of existing anchors at each stop.
happy/laughing, sad/crying, angry/furious and worried/afraid become `joy`,
`sadness`, `anger` and `fear` with the strong face at the top of the intensity
scale; `attentive`, `curious`, `amused` and `sympathetic` are new mixtures; and
`wink` is a cue, a four-token gesture over whatever the state is.

**Tracks.** `track(spans, n_tokens, lookahead)` turns labelled spans into one
26-knob target per token. Targets run `lookahead` tokens ahead of the text, so
the face starts toward a span exactly that many tokens before its first word,
and a slew limit keeps every knob within 0.25 of its previous value.
`token_targets` gives the class, intensity and cue the head itself trains on.

**GoEmotions** (58k Reddit comments, Apache 2.0) is the free supervision: all
28 of its labels map to a teaching label and a prior intensity. Six teaching
labels have no GoEmotions source -- `attentive`, `thinking`, `pained`,
`determined`, `bored`, `sleepy` -- and need a teacher model, which is what
`teacher.py` is for: a prompt that asks for spans over numbered words in one
strict JSON shape, and a parser that rejects anything else. It calls nothing.

**The floor.** Hashed word and character n-grams, tf-idf, one logistic
regression per label; official train split, scored on official dev:

| Labels | Macro-F1 | Micro-F1 | Always "neutral" (macro / micro) |
| --- | --- | --- | --- |
| GoEmotions, 28 | 0.486 | 0.543 | 0.018 / 0.299 |
| Teaching labels GoEmotions reaches, 17 | 0.500 | 0.580 | 0.029 / 0.304 |

A probe on hidden states has to beat the second row. Per-label scores, the
class distribution and the config are in `data/express/baseline.json`.

```sh
uv sync --group express                   # adds numpy + scikit-learn
python -m bitmap_face.express.data        # fetch GoEmotions into data/express/cache/ (gitignored)
python -m bitmap_face.express.baseline    # CPU, ~6 min; rewrites data/express/baseline.json
```

## The face head

`bitmap_face/express/` also holds the model the last two sections were for: a
small head that rides beside a frozen language model, reads its hidden states,
and says, per token, which face to make.

```
text --host (frozen)--> hidden states of a few layers, per token
     --head-----------> mixture over 23 labels, intensity, cue
     --labels.knobs_from_mixture--> 26 knobs --mapper--> 16 numbers --> the browser
```

**Hosts** (`host.py`). A host tokenizes with character offsets and returns the
hidden states of chosen layers. `TinyHost` is a small causal transformer with
random weights and a tokenizer that needs no files: for tests and CPU runs.
`HFHost` wraps a Hugging Face causal LM (the target is a ~2B Qwen); it takes
the repo id as an argument and imports `transformers` only when built.

**The head** (`head.py`). Each layer is standardised and scaled to unit RMS, a learned softmax
mixes the layers, a linear layer projects to 256, and a two-layer GRU feeds
three linear outputs. A GRU rather than a small transformer because the host
has already paid for attention; what is left is holding a state across a span
and turning when the text turns, and a recurrent cell streams that with a
fixed-size state: `step()` is the same arithmetic as the batch forward.
1.32 M parameters on three 2,048-wide layers; the constructor refuses more
than 2 M. `FaceStream.push(states)` is the realtime loop: one token's states
in, that token's knobs and latent out.

**Training** (`cache.py`, `train.py`). The host is frozen, so its states are
computed once and cached in float16 -- about 4 GB per million tokens per
2,048-wide layer, which is why only a few layers are cached, with an optional
fixed random projection (`--reduce`) for when that is still too much. The loss
is cross-entropy on the label mixture, squared error on intensity (not where
the target is neutral), cross-entropy on the cue, and a smoothness term on
consecutive tokens whose target did not change. Look-ahead lives in the
targets: `labels.token_targets` asks the head at token t about the text at
t + 4.

**A planted signal** (`planted.py`) is the pipeline's self-check: texts where a
marker word names each span four tokens before it starts, so a causal head can
be exactly right and a wrong one cannot hide behind a hard dataset.

Measured on 4 CPU cores:

| | |
| --- | --- |
| Planted signal, held-out token accuracy, look-ahead 4 / 0 | 98.6% / 98.8% (at the tokens where the target turns: 97.9% / 98.2%) |
| Streaming `step()` vs batch forward, 40 tokens | largest difference 7e-8 |
| One epoch, 9,000 cached GoEmotions comments, TinyHost 3 x 256 | 8.8 s |
| One epoch, 10,000 synthetic texts at the target shape, 3 x 2,048 | 16.8 s |
| Head parameters, TinyHost 3 x 256 / target 3 x 2,048 | 862,495 / 1,321,247 |

**GoEmotions behind a random host.** Comment-level labels broadcast to every
token, 90% of official train, scored on official dev by the baseline's
convention (`data/express/head_tinyhost.json`):

| 17 reachable teaching labels | Macro-F1 | Micro-F1 |
| --- | --- | --- |
| Always "neutral" | 0.029 | 0.304 |
| Head on TinyHost (random weights), last token | 0.397 | 0.516 |
| ... the same head, mean over tokens | 0.359 | 0.502 |
| n-gram baseline | 0.500 | 0.580 |

This measures the pipeline, not the idea. A random host's states record which
tokens went by, not what they mean, so the head is a recurrent classifier over
hashed word identities seen through a random network: it should land well
above always-neutral and below n-grams, and it does. Whether a trained model's
hidden states beat the n-gram row is the experiment this was built for, and it
has not been run yet. Two things also differ from the baseline's protocol: the head is not
refitted on all of train after its threshold is chosen, and its output is one
softmax mixture rather than a probability per label.

**With a real model.** `Qwen/Qwen3.5-2B` now goes through the whole path, on a
CPU and on a Modal T4. These runs are dummies, sized to show that the parts
connect; dev is only the first 64 or 200 comments, so none of the scores belong
in the table above:

| Qwen3.5-2B, layers 8, 16, 24 | Macro-F1 | Micro-F1 |
| --- | --- | --- |
| 64 comments, one step, 64 dev (Modal) | 0.145 | 0.159 |
| 1,200 comments, 6 epochs, 200 dev, states as they come | 0.112 | 0.187 |
| ... the same, states standardised | 0.272 | 0.422 |

The last two rows are the one thing learned. A third to a half of the energy in
a Qwen state is the same at every token, and a head fed that made one face for
good news and bad alike. The head now standardises each dimension by its
statistics over the training tokens. The TinyHost numbers above were measured
before that change. Whether Qwen beats the n-gram row needs the full run.

**Talking to it** (`chat.py`). A message goes through the chat template, the host
writes a reply, and each token's hidden states -- the ones already computed to
choose the next token -- go through `FaceStream` to the browser. The head starts
at the reply's first token and does not read the user's message.

```sh
uv sync --group face --group express --group host   # torch, scikit-learn, transformers
python -m bitmap_face.express.train goemotions --host hf:Qwen/Qwen3.5-2B \
    --limit 1200 --dev-limit 200 --epochs 6 --dropout 0.3 --class-balance 0.5 \
    --batch-size 32 --save data/express/cache/head_qwen.pt   # a CPU and ~14 GB of memory
python -m bitmap_face.express.chat --head data/express/cache/head_qwen.pt
                                            # then http://127.0.0.1:4401/face32/chat.html
modal run bitmap_face/express/modal_app.py --model Qwen/Qwen3.5-2B \
    --limit 64 --dev-limit 64 --epochs 1 --message "..."     # ~2 min, a few cents

python -m bitmap_face.express.train planted --epochs 8 --batch-size 16 --lr 3e-3   # ~20 s
python -m bitmap_face.express.train goemotions --host tiny:256x4 --layers 0 2 4 \
    --epochs 6 --dropout 0.3 --class-balance 0.5 \
    --save data/express/cache/head_tinyhost.pt   # ~5 min; rewrites head_tinyhost.json
python -m bitmap_face.express.demo --planted --out web/face32/tracks/planted.json
bun run panel                               # then http://localhost:4400/face32/track.html
```

`web/face32/track.html` plays an exported track: the text appears a token at a
time and each token's knobs go to the same `FacePlayer` as everything else.
Committed tracks: the planted one, where the face can be seen turning on the
marker four tokens before the underlined span; the GoEmotions head reading a
sentence behind a random host; and three replies written by Qwen, with the
1,200-comment head reading them.

## The chat app

`app/` is the live chat as a private web app, for trying the face from a phone.
It is separate from the panel in `web/`: Bun, TypeScript and Svelte, sharing only
the face decoder and player in `web/face32/`.

```
phone  --password-->  app/server (Bun, on Railway)  --Modal key-->  modal_serve.py (T4)
       <--each token's text and 26 knobs, streamed back through both--
```

The model runs live for every message. Its GPU sleeps two minutes after the last
one, so an idle app costs nothing on Modal and the first message after a break
waits about half a minute. Typing the first letter starts the wake-up.

```sh
cd app && bun install
bun run dev:server     # needs the variables listed in server/index.ts, e.g. in app/.env
bun run dev            # http://localhost:5173, in a second terminal
bun test && bun run check
```

`bitmap_face/express/modal_serve.py` says how to deploy the model. For the app,
point a Railway service at this repository with the variable
`RAILWAY_DOCKERFILE_PATH=app/Dockerfile` and the ones in `server/index.ts`.

## Layout

```
bitmap_face/schema.py       what an experiment produces — read this first
bitmap_face/expressions.py  the standard expression set
bitmap_face/bitmap.py       the two forms and the conversion — no model in the loop
bitmap_face/reference.py    16 Happy Mac faces from the ROM
bitmap_face/chassis.py      the Mac the faces sit inside; compositing is ours
bitmap_face/templates/      the prompt, as jinja2 markdown partials
bitmap_face/prompts.py      assembles the templates; response schemas
bitmap_face/outcome.py      the five states an attempt can reach
bitmap_face/run.py          the experiment
bitmap_face/export.py       run records -> a compact index
web/                        the control panel: vanilla JS, no dependencies
bitmap_face/face32/         32 x 32 vocabulary, autoencoder, preview (see above)
bitmap_face/express/        teaching labels, GoEmotions, text baseline, teacher prompt (see above)
                            ... and the face head: hosts, head, state cache, trainer, chat, Modal app
app/                        the chat app: Bun server, Svelte page (see above)
web/face32/                 the live face: JS decoder, player, demo page (see above)
tests/                      the conversion is the instrument, so it is tested first
data/runs/                  run records
```

A **suite** is the unit of comparison: one model at one effort with one
reference setting, swept across all four targets, in *n* replicates. The
targets chain — `grid_only` runs first, and the grids it produces are what
`transcribe` is asked to encode, so that cell asks "can you encode the thing you
just drew" rather than "can you encode someone else's face". If nothing came out
well formed, `transcribe` is skipped rather than asked about nothing.

The panel reads suites two ways: **one suite, every expression** (expressions
down, the four targets across) and **one expression, every suite** (models down,
the four targets across). Both use the same cell, so a face means the same thing
in either. It reports rather than scores — two of the four targets have no
second form to check against by construction, and `outcome.py` keeps "broke the
format" and "the two forms contradict each other" as the separate findings they
are.

`schema.py` is the contract. The runner writes it, the exporter and the panel
read it, and the panel's `web/bitmap.js` mirrors `bitmap.py` deliberately —
if a third copy appears, that is the moment to make it a shared package rather
than a mirror.

The reference faces are transcribed from Big Mess o' Wires,
[Hacking the Happy Mac](https://www.bigmessowires.com/2015/02/05/hacking-the-happy-mac/).
Faces only — the surrounding chassis is Apple's artwork and is not included.

## Directed faces: a target face for every token

`bitmap_face/directed/` holds text with the face written into it, for training a
head that outputs the face itself rather than an emotion label. A score marks
the word each face goes up on, so timing and anticipation are part of the data:

```
{lens} Let's look at the loop. ... {skeptical:100} which is... {idea} oh.
```

Faces are the 93 keyframes plus the drawings in `drawings.py`, which add what
the 26 knobs cannot (glasses, a light bulb, a finger at the lips). Intensity 25
is accepted but mostly reads as a blank face, so the sample does not use it.

```sh
uv sync --group face
python -m bitmap_face.directed.score                      # sample.txt -> sample.jsonl, faces.jsonl
python -m bitmap_face.directed.review --out review.html   # a page to watch it on
```

`Score.for_tokens` puts the faces on any tokenizer's tokens.

## A wider face space

`bitmap_face/wide` is a tokenizer for 32 x 32 faces: a picture becomes fifteen codes
of 256, and a decoder draws it back. Each code belongs to one part of the face
(head, pose, eyes, brows, mouth, wear, extras), so parts can be swapped by swapping codes.

```sh
python -m bitmap_face.wide.train                                # CPU, no data to download
python -m bitmap_face.wide.evaluate data/wide/tokenizer.pt      # unseen faces and motion
python -m bitmap_face.wide.export_web                           # the browser decoder
python -m bitmap_face.wide.review --out page                    # a page to judge it on
bun test web/wide
```

The checkpoint (60 MB) is not in git. `data/wide/metrics.json` holds its scores. It was
trained in two runs, the second started from the first's decoder. In wrong pixels out
of 1,024: 28 on new faces, 31 on pairings of parts kept out of training, and 115 on the
hand-made drawings, where picking the closest existing face scores 90.

Motion that starts as knobs skips the encoder (`wide/tokens.py`). On 40 half-minute clips
of tracked people, faces come back 1.9 pixels off on average (half of the frames are exact),
and 639 of 647 blinks survive.

## Words that move the face

`bitmap_face/motion/` animates a face from its own recent past. `words.py` and
`mood.py` let what is being said drive it:

```
words --Qwen3.5-2B (frozen), layer 16--> a state per word
      --mood.Reader--> mood: seven numbers, smile, brows, eyes, mouth, over about a second
      --MotionModel--> the next face's codes
```

Feeding the states straight into the motion model did not help: the last face
says far more about the next one than the words do. Words predict something
slower, so the two halves are learned apart and meet at the mood, which can also
be scaled or set by hand.

On 256 clips of 20 seconds of people held out of training, the correlation
between the generated face's average smile and the person's:

| What sets the face | Smile |
| --- | --- |
| Mood read from their words | 0.50 |
| Motion model alone | 0.32 |
| Mood read only from who talks when | 0.13 |
| Their recorded mood (how well a mood is acted out) | 0.98 |

The gain over the motion model alone is 0.17 (95% interval 0.03 to 0.32).
Frowns do not improve, and written angry lines come out smiling: the recordings
are friendly conversations. Head movement is not tied to words. The recordings
are of real people and are not in this repository.

**Strong feelings.** An experiment on top: when the GoEmotions head is sure a
sentence is angry or sad, a drawn pose for that feeling replaces the mood read
from words, except for the mouth's opening (`mood.strong`, `mood.felt`).

| | |
| --- | --- |
| 15 new angry / 15 new sad / 20 other sentences: any pose | 13 / 12 / 0 |
| 4,000 sentences of recorded talk: any pose | 3.4% |
| Smile in the second half of four test replies, sad / angry, before | 0.09 / 0.61 |
| ... after | -0.34 / -0.28 |
| Smile correlation with real people, measured on the moods, before / after, at full strength | 0.51 / 0.48 |

The last row is the price: real people do grin through complaints. A posed face
also moves its head and mouth less.
