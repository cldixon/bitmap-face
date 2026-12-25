import base64
import json

import pytest

from bitmap_face.annotations import batches, row


def test_a_row_carries_its_frames_as_text():
    clip = {"id": "a/0", "made_by": "m", "frames": bytes(128), "seed": 3}
    made = row("a", "train", "s", "Hi", "Not bad.", [0.1, 0.4], 15, [clip])
    assert base64.b64decode(made["clips"][0]["frames"]) == bytes(128)
    assert made["clips"][0]["seed"] == 3
    assert "feeling" not in made


def test_every_word_needs_a_time():
    with pytest.raises(ValueError, match="2 words but 1 times"):
        row("a", "train", "s", "Hi", "Not bad.", [0.1], 15, [])


def test_batches_keep_every_row_and_stay_small():
    rows = [json.dumps({"id": i, "x": "é" * 20}) for i in range(10)]
    made = list(batches([*rows, "\n"], size=300))
    assert len(made) > 1 and all(len(b) <= 300 for b in made)
    assert [r["id"] for b in made for r in json.loads(b)] == list(range(10))
    assert list(batches(["{}"], size=1)) == [b"[{}]"]
