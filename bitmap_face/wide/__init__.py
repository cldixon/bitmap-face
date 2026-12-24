"""
A wide space of 32 x 32 faces, and a tokenizer over it.

`face32` learns the neighbourhood of 23 named expressions on one head. This
package asks for much more -- any head, any eyes, props, asymmetry, a pose --
and turns each face into a few small tokens a language model can emit.

    space.py     a face as knobs and choices in seven groups, and how to draw one
    sample.py    random faces, blends and swaps: the training set, endless
    motion.py    short performances (blink, nod, gasp ...) as sequences of faces
    model.py     the tokenizer: 32 x 32 bits <-> 15 codes of 256
    tokens.py    knobs over time -> codes, for motion that never was a picture
    train.py     CPU training
    evaluate.py  faces it was not shown, motion, and what the codes mean
    review.py    a page to see and play with the result
"""
