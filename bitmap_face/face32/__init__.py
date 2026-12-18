"""
32 x 32 faces: a procedural vocabulary and a small autoencoder over it.

This is the first step toward a model that *expresses* through a face in real
time. The 16 x 10 experiments in the rest of this package ask whether a language
model can draw a face as text. This asks a different question: what is the
smallest continuous space that every face we care about lives in? A head on a
language model can then emit 16 numbers per token instead of 1,024 pixels, and
a decoder turns those numbers back into a bitmap.

    canvas.py       1-bit raster primitives: dull, deterministic, no model
    parts.py        FaceParams -> 32 x 32 bitmap; every feature is a knob
    emotions.py     named expressions as anchor points in parameter space
    vocab.py        the vocabulary (keyframes) and the training set
    autoencoder.py  the model: 32 x 32 bits <-> 16-number latent
    train.py        CPU training, minutes not hours
    preview.py      a static page of decoded faces and interpolations
    targets.py      expression mixture -> knobs -> latent: what a face head will emit
    export_web.py   the decoder and mapper as files a browser can run (web/face32/)
"""

SIZE = 32
LATENT = 16
