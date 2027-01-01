"""Part of step 4: find labels such as 1=3, which mean one story that is as tall as three.

Halls, stables and workshops often have them. The two short strokes of the = are easy to tell
from other ink, and show which way the label runs. So each side can be cut out, turned level, and
read like any other story number.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

# Lengths are in pixels, and angles in radians.
STROKE_LENGTHS = (7, 30)
STROKE_AREAS = (14, 170)
MIN_STROKE_STRETCH = 2.4  # length over thickness, both as standard deviations
MAX_STROKE_THICKNESS = 2.6
MAX_STROKE_ANGLE = 0.35  # between the two
MAX_LENGTH_RATIO = 1.67
MAX_STROKE_SHIFT = 6  # of one along the other
STROKE_GAPS = (4, 15)  # from middle to middle

SIDE_REACH = (13, 48)  # from the middle of the = to the middle of a digit
MAX_SIDE_OFFSET = 9  # how far above or below the = a digit may be
MIN_DIGIT_LENGTH, MAX_DIGIT_LENGTH = 14, 75
MIN_DIGIT_AREA = 40
SIDE_EDGE = (5, 62)  # the strip next to the = that is cut out as its left or right side
SIDE_HALF_HEIGHT = 24
STRIP_SHAPE = (2 * SIDE_HALF_HEIGHT, 2 * SIDE_EDGE[1])  # rows and columns

PIPE_REACH = 60  # pipes are drawn as long double dashed lines
MAX_PIPE_OFFSET = 12
MAX_PIPE_ANGLE = 0.45
MAX_PIECE_GAP = 7  # between the digits, the B and the ½ of one number
MAX_PIECE_HEIGHT = 40
STACK_REACH = (13, 34)  # wall thicknesses such as 12" are stacked above each other
STACKED_LENGTHS = (12, 30)


@dataclass
class _Stroke:
    mark: int  # its number among the connected pieces of ink
    middle: np.ndarray
    angle: float
    length: float


@dataclass
class EqualsSign:
    middle: np.ndarray  # (x, y)
    angle: float  # of the label, clockwise from left to right
    strokes: tuple[int, int]


def _angle_between(one: float, other: float) -> float:
    return (one - other + np.pi / 2) % np.pi - np.pi / 2


def find_strokes(marks: np.ndarray, stats: np.ndarray, middles: np.ndarray) -> list[_Stroke]:
    length = stats[:, 2:4].max(axis=1)
    area = stats[:, 4]
    right_size = (length >= STROKE_LENGTHS[0]) & (length <= STROKE_LENGTHS[1])
    right_size &= (area >= STROKE_AREAS[0]) & (area <= STROKE_AREAS[1])
    strokes = []
    for mark in np.flatnonzero(right_size):
        x, y, width, height = stats[mark, :4]
        points = np.argwhere(marks[y : y + height, x : x + width] == mark)[:, ::-1].astype(float)
        spread, directions = np.linalg.eigh(np.cov(points.T))
        thickness, stretch = np.sqrt(np.maximum(spread, 0))
        if stretch > MIN_STROKE_STRETCH * max(thickness, 0.5) and thickness < MAX_STROKE_THICKNESS:
            along = directions[:, 1]
            angle = float(np.arctan2(along[1], along[0]))
            # A line's spread is its length divided by the square root of 12.
            strokes.append(_Stroke(mark, middles[mark], angle, stretch * np.sqrt(12)))
    return strokes


def _offset(place: np.ndarray, middle: np.ndarray, angle: float) -> tuple[float, float]:
    """How far a place is along a direction, and across it."""
    x, y = place - middle
    return x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)


def _pair_up(one: _Stroke, other: _Stroke) -> EqualsSign | None:
    """Two strokes as an equals sign, if they lie like one."""
    turn = _angle_between(one.angle, other.angle)
    longer, shorter = max(one.length, other.length), min(one.length, other.length)
    if abs(turn) > MAX_STROKE_ANGLE or longer > MAX_LENGTH_RATIO * shorter:
        return None
    angle = one.angle - turn / 2
    shift, gap = _offset(other.middle, one.middle, angle)
    if abs(shift) > MAX_STROKE_SHIFT or not STROKE_GAPS[0] < abs(gap) < STROKE_GAPS[1]:
        return None
    return EqualsSign((one.middle + other.middle) / 2, angle, (one.mark, other.mark))


def _is_part_of_pipe(sign: EqualsSign, strokes: list[_Stroke]) -> bool:
    """Whether another stroke nearby carries on in the same direction."""
    for stroke in strokes:
        along, across = _offset(stroke.middle, sign.middle, sign.angle)
        in_line = SIDE_REACH[0] < abs(along) < PIPE_REACH and abs(across) < MAX_PIPE_OFFSET
        if in_line and abs(_angle_between(stroke.angle, sign.angle)) < MAX_PIPE_ANGLE:
            return True
    return False


def _is_between_digits(sign: EqualsSign, digits: list[tuple[np.ndarray, int]]) -> bool:
    """Takes the middle and length of each digit nearby. Digits above or below it rule it out."""
    sides = set()
    for middle, length in digits:
        along, across = _offset(middle, sign.middle, sign.angle)
        if abs(across) < MAX_SIDE_OFFSET and abs(along) > SIDE_REACH[0]:
            sides.add(along > 0)
        is_above_or_below = STACK_REACH[0] < abs(across) < STACK_REACH[1] and abs(along) < 14
        if is_above_or_below and STACKED_LENGTHS[0] <= length <= STACKED_LENGTHS[1]:
            return False
    return len(sides) == 2


def find_equals_signs(
    marks: np.ndarray, stats: np.ndarray, middles: np.ndarray
) -> list[EqualsSign]:
    """Takes what `cv2.connectedComponentsWithStats` says about the ink in a picture."""
    strokes = find_strokes(marks, stats, middles)
    length, area = stats[:, 2:4].max(axis=1), stats[:, 4]
    digits = np.flatnonzero(
        (length >= MIN_DIGIT_LENGTH) & (length <= MAX_DIGIT_LENGTH) & (area >= MIN_DIGIT_AREA)
    )
    if len(strokes) < 2 or not len(digits):
        return []
    near_strokes = cKDTree([stroke.middle for stroke in strokes])
    near_digits = cKDTree(middles[digits])
    signs = []
    for one, other in sorted(near_strokes.query_pairs(np.hypot(STROKE_GAPS[1], MAX_STROKE_SHIFT))):
        sign = _pair_up(strokes[one], strokes[other])
        if sign is None:
            continue
        others = [strokes[i] for i in near_strokes.query_ball_point(sign.middle, PIPE_REACH)]
        if _is_part_of_pipe(sign, others):
            continue
        nearby = digits[near_digits.query_ball_point(sign.middle, SIDE_REACH[1])]
        nearby = [digit for digit in nearby if digit not in sign.strokes]
        if _is_between_digits(sign, [(middles[digit], length[digit]) for digit in nearby]):
            signs.append(sign)
    return signs


def level_strip(darkness: np.ndarray, sign: EqualsSign) -> np.ndarray:
    """Cut out the label with its strokes level. It may be upside down."""
    x, y = (float(value) for value in sign.middle)
    reach = SIDE_EDGE[1]
    to_level = cv2.getRotationMatrix2D((x, y), np.degrees(sign.angle), 1)
    to_level[:, 2] += (reach - x, SIDE_HALF_HEIGHT - y)
    return cv2.warpAffine(darkness, to_level, STRIP_SHAPE[::-1])


def is_upside_down(angle: float, sheet_turn: float) -> bool:
    """Lettering runs to the right on its own sheet, or else up it.

    `angle` is the label's, in degrees clockwise. `sheet_turn` is in degrees counterclockwise.
    """
    on_sheet = (angle + sheet_turn + 180) % 360 - 180
    return not -120 < on_sheet < 60


def split_sides(strip: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """What is left and right of the =, each in the middle of a square."""
    reach = SIDE_EDGE[1]
    left = strip[:, : reach - SIDE_EDGE[0]]
    right = strip[:, reach + SIDE_EDGE[0] :]
    return _nearest_number(left, True, size), _nearest_number(right, False, size)


def _nearest_number(strip: np.ndarray, at_right: bool, size: int) -> np.ndarray:
    """The ink in a strip that belongs to the number next to the =, centered in a square."""
    ink = (strip > 0.25).astype(np.uint8)
    count, marks, stats, middles = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(count, bool)
    edge = None
    nearest_first = np.argsort(-middles[:, 0] if at_right else middles[:, 0], kind="stable")
    for mark in nearest_first:
        x, _, width, height, area = stats[mark]
        near = strip.shape[1] - (x + width) if at_right else x
        far = near + width
        level = abs(middles[mark, 1] - SIDE_HALF_HEIGHT) < 16
        if mark == 0 or area < 8 or not level:
            continue
        if edge is None:
            # The stubs of the strokes, or the wall the label stands beside.
            if near > 30 or height < 12:
                continue
        elif near - edge > MAX_PIECE_GAP:
            break
        elif height > MAX_PIECE_HEIGHT or height > 3 * width:
            break  # the building's own wall
        keep[mark] = True
        edge = max(edge or 0, far)
    number = np.where(keep[marks], strip, 0)
    square = np.zeros((size, size), np.float32)
    rows, columns = np.nonzero(number)
    if len(rows):
        y, x = (rows.min() + rows.max() + 1) // 2, (columns.min() + columns.max() + 1) // 2
        top, left = size // 2 - y, size // 2 - x
        square[rows + top, columns + left] = number[rows, columns]
    return square
