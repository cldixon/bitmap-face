"""
Directed faces: text with a target 32 x 32 face for every token.

GoEmotions gives one label to a whole comment, and the face is then whatever 26
hand-designed knobs make of that label. This package holds the other kind of
data: a teacher reads a reply and directs the face through it, choosing which
face is up and on which word it changes. The target is the face itself, so a
model trained on it can be asked for pixels.
"""
