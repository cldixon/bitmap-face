"""
What the face should show, and when: labels, free training data, and a floor.

`face32/` answers "what faces exist" -- 23 named expressions as anchors in a
26-knob space. This package answers "which one, at which token". The plan is a
small head reading a frozen language model's hidden states and predicting, per
token, a mixture over a short list of states plus an intensity. Before that
head exists three things have to:

    labels.py    the teaching label set (a mapping layer over face32, which it
                 never edits), the span schema, GoEmotions -> face, and
                 `track`: spans -> per-token knob targets that lead the text
    data.py      GoEmotions, fetched from the official source and cached
                 outside git
    baseline.py  hashed n-grams + logistic regression: the number a
                 hidden-state probe has to beat to be worth its hidden states
    teacher.py   the prompt a teacher model is asked for span labels with, and
                 the parser that refuses to trust what comes back

Nothing above needs torch, and nothing above calls a model. The head itself
does, and lives beside them:

    host.py      what a host is; TinyHost (random, for tests and CPUs) and
                 HFHost (a Hugging Face causal LM, imported lazily)
    head.py      layer mix -> projection -> causal GRU -> label, intensity, cue;
                 a streaming step; outputs -> knobs -> the 16-number latent
    cache.py     run a host over texts once, keep chosen layers in float16
    planted.py   texts with the answer written into the token stream
    train.py     train the head on a cache; scored like baseline.py
    demo.py      a head-driven track as JSON for web/face32/track.html
    modal_app.py the real run, on a GPU elsewhere; written, never run
"""
