"""
New faces, for moments the 93 keyframes have no answer to.

The knobs in `face32.parts` can bend a face but cannot give it anything: no
glasses, no finger at the lips, no light bulb. Each drawing here starts from
that same head, so it sits beside the keyframes without looking like a
different character, and replaces eyes or mouth with hand-placed pixels.

A stamp is rows of text: `#` is ink, `.` clears to paper, a space leaves what
is underneath alone. Stamps are placed by their top-left pixel.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bitmap_face.face32 import SIZE, parts
from bitmap_face.face32.canvas import Canvas
from bitmap_face.face32.parts import NEUTRAL, FaceParams


@dataclass(frozen=True)
class Drawing:
    name: str
    #: What it shows and when to reach for it, written for whoever directs.
    description: str
    bits: np.ndarray  # (32, 32) uint8


_DRAWINGS: list[tuple[str, str, Callable[[], Canvas]]] = []


def _drawing(name: str, description: str):
    def register(fn: Callable[[], Canvas]) -> Callable[[], Canvas]:
        _DRAWINGS.append((name, description, fn))
        return fn

    return register


def _face(p: FaceParams = NEUTRAL, *, eyes="lr", brows="lr", mouth=True) -> Canvas:
    """The usual head with only the asked-for features on it."""
    cv = Canvas(SIZE)
    parts.head(cv)
    for side, key in ((-1, "l"), (1, "r")):
        if key in eyes:
            parts._eye(cv, p, side)
        if key in brows:
            parts._brow(cv, p, side)
    if mouth:
        parts._mouth(cv, p)
    parts._extras(cv, p)
    return cv


def _small(p: FaceParams, **kw) -> Canvas:
    """
    A smaller head in the bottom left, leaving the top right free for a prop.

    Features are drawn at full size and moved, not scaled: a scaled one-pixel
    line is a broken line.
    """
    full = _face(p, **kw)
    outline = Canvas(SIZE)
    parts.head(outline)
    features = full.px & ~outline.px
    cv = Canvas(SIZE)
    disc = cv.ellipse_mask(12.0, 19.0, 12.2, 12.2)
    cv.fill(parts._boundary(disc))
    moved = np.zeros_like(features)
    moved[2:, :-3] = features[:-2, 3:]
    cv.fill((moved == 1) & disc)
    return cv


def _stamp(cv: Canvas, x: int, y: int, art: str) -> None:
    for dy, row in enumerate(art.strip("\n").split("\n")):
        for dx, c in enumerate(row):
            if c in "#.":
                cv.set(x + dx, y + dy, int(c == "#"))


STAR = """
   #
   #
  ###
#######
 #####
 #####
##   ##
"""
HEART = """
 ## ##
#######
#######
#######
 #####
  ###
   #
"""
CROSS = """
#   #
 # #
  #
 # #
#   #
"""


@_drawing("stars", "stars for eyes and an open grin; dazzled, or thrilled for someone")
def _stars() -> Canvas:
    p = NEUTRAL.with_(mouth_curve=1.0, mouth_open=0.6, mouth_width=0.75, teeth=1.0)
    cv = _face(p, eyes="", brows="")
    _stamp(cv, 6, 9, STAR)
    _stamp(cv, 19, 9, STAR)
    return cv


@_drawing("hearts", "hearts for eyes; in love with the thing being talked about")
def _hearts() -> Canvas:
    p = NEUTRAL.with_(mouth_curve=1.0, mouth_width=0.55)
    cv = _face(p, eyes="", brows="")
    _stamp(cv, 6, 10, HEART)
    _stamp(cv, 19, 10, HEART)
    return cv


@_drawing("shades", "dark glasses and a half smile; playing it cool, mock swagger")
def _shades() -> Canvas:
    p = NEUTRAL.with_(mouth_curve=0.5, mouth_skew=0.7, mouth_width=0.45)
    cv = _face(p, eyes="", brows="")
    _stamp(
        cv,
        2,
        11,
        """
############################
 ############  ############
 ##.#########  ##.#########
 #.##########  #.##########
  ##########    ##########
   ########      ########
""",
    )
    return cv


@_drawing("specs", "round reading glasses, level mouth; explaining something with care")
def _specs() -> Canvas:
    p = NEUTRAL.with_(mouth_curve=0.35, mouth_width=0.35, brow_raise_l=0.9, brow_raise_r=0.9)
    cv = _face(p, eyes="")
    for x in (5, 18):
        _stamp(
            cv,
            x,
            10,
            """
  #####
 #.....#
#.......#
#...##..#
#...##..#
#...##..#
#.......#
 #.....#
  #####
""",
        )
    _stamp(cv, 14, 13, "####")
    _stamp(cv, 1, 13, "####")
    _stamp(cv, 27, 13, "####")
    return cv


@_drawing("chin", "looking up, chin resting on a hand; working something out slowly")
def _chin() -> Canvas:
    p = NEUTRAL.with_(
        eye_style=1.0, eye_size=0.5, eye_open_l=1.0, eye_open_r=1.0, gaze_x=0.9, gaze_y=-0.9,
        brow_raise_l=0.8, brow_raise_r=0.2,
    )  # fmt: skip
    cv = _face(p, mouth=False)
    _stamp(cv, 14, 21, "######")
    _stamp(
        cv,
        8,
        23,
        """
 ###
#...#
#...#########
#............#
#.....#######
#.....#....#
#.....######
#.....#...#
##....####
""",
    )
    return cv


@_drawing("idea", "a light bulb comes on; the answer has just arrived")
def _idea() -> Canvas:
    p = NEUTRAL.with_(
        eye_open_l=1.0, eye_open_r=1.0, mouth_curve=0.9, mouth_open=0.3, mouth_width=0.45,
        gaze_x=0.8, gaze_y=-0.8,
    )  # fmt: skip
    cv = _small(p, brows="")
    _stamp(
        cv,
        20,
        0,
        """
#         #
   #####
  #.....#
 #.......#
 #.......#
 #.#...#.#
 #..#.#..#
  #.#.#.#
   #####
   #...#
   #####
    ###
""",
    )
    return cv


@_drawing("shh", "a finger at the lips; a secret, or a hush before something")
def _shh() -> Canvas:
    p = NEUTRAL.with_(
        eye_style=1.0, eye_size=0.5, eye_open_l=0.95, eye_open_r=0.95, gaze_x=0.9,
        brow_raise_l=0.6, brow_raise_r=0.6,
    )  # fmt: skip
    cv = _face(p, mouth=False)
    _stamp(cv, 10, 22, "############")
    _stamp(
        cv,
        13,
        18,
        """
 ###
#...#
#...#
#...#
#...#
#...####
#...#...#
#...#...###
#...####...#
#.......#..#
#........###
#.........#
#.........#
#.........#
""",
    )
    return cv


@_drawing("dizzy", "crosses for eyes, wobbling mouth; overwhelmed, or done in")
def _dizzy() -> Canvas:
    cv = _face(eyes="", brows="", mouth=False)
    _stamp(cv, 7, 12, CROSS)
    _stamp(cv, 20, 12, CROSS)
    _stamp(
        cv,
        9,
        22,
        """
 ##   ##   ##
#  # #  # #  #
    #    #
""",
    )
    return cv


@_drawing("whistle", "eyes elsewhere, whistling a note; innocent, nothing to see here")
def _whistle() -> Canvas:
    p = NEUTRAL.with_(
        eye_style=1.0, eye_size=0.4, eye_open_l=1.0, eye_open_r=1.0, gaze_x=-0.9, gaze_y=-0.9
    )
    cv = _small(p, mouth=False, brows="")
    _stamp(
        cv,
        13,
        23,
        """
 ##
#..#
#..#
 ##
""",
    )
    _stamp(
        cv,
        22,
        1,
        """
   ######
   ######
   #    #
   #    #
   #    #
 ###  ###
#### ####
 ##   ##
""",
    )
    return cv


@_drawing("zzz", "fast asleep, Zs drifting off; bedtime, or bored past saving")
def _zzz() -> Canvas:
    p = NEUTRAL.with_(eye_open_l=0, eye_open_r=0, closed_curve=-1.0)
    cv = _small(p, brows="", mouth=False)
    _stamp(
        cv,
        11,
        24,
        """
 ##
#..#
 ##
""",
    )
    _stamp(
        cv,
        24,
        0,
        """
#######
     #
    #
   #
  #
 #
#######
""",
    )
    _stamp(
        cv,
        18,
        3,
        """
####
  #
 #
####
""",
    )
    return cv


@_drawing("misty", "a small smile and one tear; moved, or sad and grateful at once")
def _misty() -> Canvas:
    p = NEUTRAL.with_(
        mouth_curve=0.7, mouth_width=0.45, brow_tilt=-1.0, brow_raise_l=0.4, brow_raise_r=0.4,
        eye_open_l=0.6, eye_open_r=0.6, lid_tilt=-0.4,
    )  # fmt: skip
    cv = _face(p)
    _stamp(
        cv,
        22,
        17,
        """
  #
 #.#
#...#
#...#
 ###
""",
    )
    return cv


@_drawing("cheeky", "one eye shut and the tongue out; teasing, just kidding")
def _cheeky() -> Canvas:
    p = NEUTRAL.with_(
        eye_open_r=0.0, closed_curve=1.0, brow_raise_l=0.7, brow_raise_r=0.0, eye_open_l=1.0
    )
    cv = _face(p, mouth=False)
    _stamp(
        cv,
        8,
        20,
        """
#              #
 ##          ##
   ##########
      #..#..#
      #..#..#
      #.....#
       #####
""",
    )
    return cv


@_drawing("party", "a party hat and a big grin; congratulations, birthdays, it's done")
def _party() -> Canvas:
    p = NEUTRAL.with_(
        eye_open_l=0, eye_open_r=0, closed_curve=1.0, mouth_curve=1.0, mouth_open=0.35,
        mouth_width=0.75,
    )  # fmt: skip
    cv = _small(p, brows="")
    cv.px = np.roll(cv.px, 4, axis=1)  # the hat stands up straight, so centre the head
    _stamp(
        cv,
        9,
        0,
        """
      # #
       #
      ###
      #.#
     ##..#
     #.###
    ###...#
    #....##
   #...###.#
   #.###...#
  ###.......#
###############
""",
    )
    return cv


@_drawing("yikes", "wide eyes and a clenched grid of teeth; oh dear, awkward, that's bad")
def _yikes() -> Canvas:
    p = NEUTRAL.with_(
        eye_open_l=1.0, eye_open_r=1.0, eye_size=0.8, eye_style=1.0, pupil=0.0,
        brow_raise_l=0.6, brow_raise_r=0.6, brow_tilt=-0.5,
    )  # fmt: skip
    cv = _face(p, mouth=False)
    _stamp(
        cv,
        8,
        21,
        """
 ##############
#..#..#..#..#..#
#..#..#..#..#..#
################
#..#..#..#..#..#
 ##############
""",
    )
    return cv


@_drawing("exhale", "eyes shut, a puff of breath; relief, or a deep breath together")
def _exhale() -> Canvas:
    p = NEUTRAL.with_(
        eye_open_l=0, eye_open_r=0, closed_curve=-0.8, brow_raise_l=0.3, brow_raise_r=0.3,
        brow_tilt=-0.4,
    )  # fmt: skip
    cv = _face(p, mouth=False)
    _stamp(
        cv,
        10,
        20,
        """
 ##
#..#    ####
#..#
 ##   #######

        ####
""",
    )
    return cv


@_drawing("lens", "one eye huge behind a magnifying glass; looking closely, hunting a bug")
def _lens() -> Canvas:
    p = NEUTRAL.with_(brow_raise_l=-0.2, eye_open_l=0.6, mouth_width=0.2, mouth_curve=-0.1)
    cv = _face(p, eyes="l", brows="l", mouth=False)
    _stamp(cv, 9, 24, "######")
    _stamp(
        cv,
        14,
        6,
        """
    ######
  ##......##
 #..........#
 #...####...#
#...#....#...#
#..#..##..#..#
#..#.####.#..#
#..#.####.#..#
#..#..##..#..#
#...#....#...#
 #...####...#
 #..........#
  ##......###
    ######.###
          #####
           #####
            ####
             ##
""",
    )
    return cv


DRAWINGS: tuple[Drawing, ...] = tuple(Drawing(n, d, fn().px) for n, d, fn in _DRAWINGS)
BY_NAME: dict[str, Drawing] = {d.name: d for d in DRAWINGS}
