"""
Which version's faces fit what they are saying? A blind comparison.

    replies.json   48 written replies no model may train on: many feelings, and plain talk
    stage.py       lays them out in time once, so every version plays the same scenes
    enter.py       lets a version act them out, into entries/NAME.npz
    sheets.py      draws pairs of performances side by side, with the versions hidden
    score.py       judges' answers -> how often each version wins, and how sure that is

The stage holds faces from recordings of real people (CC BY-NC) and stays out of this
repository.
"""

import json
from pathlib import Path

REPLIES = json.loads((Path(__file__).parent / "replies.json").read_text())
