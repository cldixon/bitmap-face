# Judging small pixel faces

You are one of several independent judges. Your job is to look at pictures and say what you
see. Trust your eyes, not a theory of who made them. Open only the sheets you are given and
this file. Do not open other files, write code that reads the pictures, or ask others.

Each sheet is a film strip, read left to right and then down: five pictures a second of a
32 x 32 black and white face while it speaks one line.

Look at every sheet yourself with the Read tool, at full size, before you answer it. Read
about eight at a time and note your answers before going on.

## Pairs (packs called pairs...)

Rows A and B are two performances of the same line by the same character, with the words
printed under the moment they are said. Mouths open and close with speech in both, so that
alone tells you nothing. For each sheet answer:

- `fit`: whose expression better suits what is being said? "A", "B" or "same". Think of a
  good actor giving this line. For a plain, factual line, a calm attentive face suits.
- `sure`: 1 a slight preference, 2 clear, 3 obvious. Use 0 with "same".
- `alive`: whose movement looks more like a living person: not frozen, not twitching, no
  features breaking up? "A", "B" or "same".
- `why`: at most 12 words on what decided `fit`.

Prefer a choice over "same" when you lean at all.

## Faces alone (packs called alone...)

One performance, with the words left out. For each sheet answer:

- `feeling`: the one that this face, over the whole strip, shows best: "warm" (happy, amused,
  tender, proud), "sad", "angry", "scared", "surprised", "disgusted", "puzzled", or "plain"
  (calm, nothing in particular).
- `strength`: 0 none, 1 faint, 2 clear, 3 strong.

## Answers

Write one JSON file per pack, to the path you are given, with every sheet's two-digit number
as a key: {"01": {"fit": "A", "sure": 2, "alive": "same", "why": "..."}, ...} or
{"01": {"feeling": "sad", "strength": 1}, ...}. Then reply with only the word done, and
one or two sentences on anything that made judging hard.
