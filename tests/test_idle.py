import base64

import numpy as np

from bitmap_face.idle import pack, portraits


def take(*numbers):
    return np.array([[n] * 128 for n in numbers], np.uint8)


def test_portraits_are_the_chats():
    found = portraits()
    assert "round-face" in found and len(found) == 16
    assert {len(p) for p in found.values()} == {128}


def test_every_take_ends_where_another_moment_goes_on():
    packed = pack([take(0, 1, 2, 0, 5), take(0, 3, 3, 4)])
    first = [base64.b64decode(p)[0] for p in packed["pictures"]]
    assert [[first[p] for p in t] for t in packed["takes"]] == [[0, 1, 2, 0], [0, 3, 3]]


def test_a_take_that_never_comes_back_is_only_its_start():
    assert pack([take(0, 1, 2)])["takes"] == [[0]]
