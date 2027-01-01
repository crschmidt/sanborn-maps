"""Part of step 2: find the large X drawn across each stable, which is not a wall.

Two walls can cross in the middle of a building too. But the four ends of an X are the corners of
the building, so there is a wall between each end and the next. Between the ends of two crossing
walls there is only open floor. The strokes are also clean lines of about the same length,
unlike rows of letters or wall ticks.
"""

from __future__ import annotations

import cv2
import numpy as np

from .images import as_bytes, square

# Lengths are in pixels. At 5 cm per pixel, 20 pixels is one meter on the ground.
MIN_STROKE = 80
MAX_STROKE_GAP = 25  # a story number, or a faint spot
MIDDLE = (0.3, 0.7)  # where along both strokes they cross
MIN_ANGLE_SINE = 0.35  # between the strokes, which is about 20 degrees
MAX_LENGTH_RATIO = 1.5  # of the longer stroke to the shorter
MIN_STROKE_INK = 0.8  # share of a stroke
BESIDE = 7  # how far to either side of a stroke there should be no ink
MAX_INK_BESIDE = 0.3
WALL_REACH = 15  # how far a wall may be from the line between two ends, on both sides together
MIN_WALLED = 0.8  # share of a side
MIN_WALLED_SIDES = 3  # the fourth may open onto the next building
STROKE_WIDTH = 9
WALL_WIDTH = 2 * WALL_REACH - 1  # left alone between the ends, where the walls are


def find_crosses(ink: np.ndarray, min_stroke: int = MIN_STROKE) -> np.ndarray:
    """A mask over the strokes of every large X, each at least `min_stroke` long."""
    drawn = np.zeros(ink.shape, np.uint8)
    found = cv2.HoughLinesP(
        as_bytes(ink),
        1,
        np.pi / 360,
        min_stroke // 2,
        minLineLength=min_stroke,
        maxLineGap=MAX_STROKE_GAP,
    )
    if found is None:
        return drawn > 0
    at_ink = cv2.dilate(as_bytes(ink), square(3)) > 0
    near_ink = cv2.dilate(as_bytes(ink), square(WALL_REACH)) > 0
    lines = np.array(
        [line for line in found.reshape(-1, 2, 2).astype(float) if _is_clean(ink, at_ink, *line)]
    ).reshape(-1, 2, 2)
    for one, other in _crossing_pairs(lines):
        corners = [lines[one, 0], lines[other, 0], lines[one, 1], lines[other, 1]]
        walled = [
            _share_inked(near_ink, start, end) > MIN_WALLED
            for start, end in zip(corners, corners[1:] + corners[:1])
        ]
        if sum(walled) >= MIN_WALLED_SIDES:
            cross = np.zeros(ink.shape, np.uint8)
            for start, end in lines[[one, other]].round().astype(int).tolist():
                cv2.line(cross, start, end, color=1, thickness=STROKE_WIDTH)
            walls = np.round(corners).astype(np.int32)
            cv2.polylines(cross, [walls], isClosed=True, color=0, thickness=WALL_WIDTH)
            drawn |= cross
    return drawn > 0


def _is_clean(ink: np.ndarray, at_ink: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    """Whether a line is inked all along, with little other ink beside it."""
    if _share_inked(at_ink, start, end) < MIN_STROKE_INK:
        return False
    step = (end - start) / np.hypot(*(end - start))
    sideways = np.array([-step[1], step[0]]) * BESIDE
    return all(
        _share_inked(ink, start + side, end + side) < MAX_INK_BESIDE
        for side in (sideways, -sideways)
    )


def _crossing_pairs(lines: np.ndarray) -> np.ndarray:
    """The pairs of lines that cross near the middle of both."""
    starts, steps = lines[:, 0], lines[:, 1] - lines[:, 0]
    lengths = np.hypot(*steps.T)
    pairs = []
    for one in range(len(lines) - 1):
        others = slice(one + 1, None)
        apart = starts[others] - starts[one]
        turn = steps[one, 0] * steps[others, 1] - steps[one, 1] * steps[others, 0]
        # A thick line is often found several times over, each at a slightly different angle.
        is_alike = np.abs(np.log(lengths[others] / lengths[one])) < np.log(MAX_LENGTH_RATIO)
        is_clear = np.abs(turn) > MIN_ANGLE_SINE * lengths[one] * lengths[others]
        turn = np.where(is_clear, turn, np.inf)
        along_one = (apart[:, 0] * steps[others, 1] - apart[:, 1] * steps[others, 0]) / turn
        along_other = (apart[:, 0] * steps[one, 1] - apart[:, 1] * steps[one, 0]) / turn
        low, high = np.minimum(along_one, along_other), np.maximum(along_one, along_other)
        for other in np.flatnonzero(is_clear & is_alike & (low > MIDDLE[0]) & (high < MIDDLE[1])):
            pairs.append((one, one + 1 + other))
    return np.array(pairs, int).reshape(-1, 2)


def _share_inked(ink: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """How much of the line between two points is on ink."""
    steps = max(int(np.hypot(*(end - start)) / 3), 2)
    columns, rows = np.linspace(start, end, steps).round().astype(int).T
    height, width = ink.shape
    return float(ink[rows.clip(0, height - 1), columns.clip(0, width - 1)].mean())
