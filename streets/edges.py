"""Find what bounds a street on the joined map: lot lines, curbs, walls and painted buildings.

A lot line on the scans is thin and often broken, so a fill that starts in the street would run
through its gaps and into the yards. Here every straight stroke counts, however faint or short it
is, and strokes that lie on one line are joined across small gaps. Lettering, house numbers and the
dashes of water pipes are too short to count.
"""

from __future__ import annotations

from functools import cache

import cv2
import numpy as np

PIXEL = 0.1  # meters for each pixel of the pictures that come in here
COARSE = 2  # the barrier that goes out has pixels this many times larger
STROKE = 2.9  # meters: the shortest straight stroke that can be part of an edge
GAP = 2.2  # meters: the widest gap to join. No street is narrower than this.
DIRECTIONS = 30
INK = 13  # how much darker than its surroundings a stroke is, in gray levels
LETTER = 1.0, 11.0  # meters: the narrowest side and the longest side of a letter
BOLD = 1.9  # pixels from the middle of a bold stroke to its edge
PAINT = 9  # how far from the paper's color paint is, in Lab units


@cache
def _stroke(length: int, direction: int) -> np.ndarray:
    """A one-pixel line through the middle of a square."""
    angle = np.pi * direction / DIRECTIONS
    size = length // 2 * 2 + 1
    square, middle = np.zeros((size, size), np.uint8), size // 2
    along = np.linspace(-middle, middle, 4 * size)
    square[
        np.round(middle - along * np.sin(angle)).astype(int),
        np.round(middle + along * np.cos(angle)).astype(int),
    ] = 1
    return square


def find_ink(picture: np.ndarray, limit: float = INK) -> np.ndarray:
    """1 where a pixel is darker than its surroundings."""
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return (cv2.GaussianBlur(gray, (0, 0), 8) - gray > limit).astype(np.uint8)


def find_paint(picture: np.ndarray) -> np.ndarray:
    """1 where the paper is painted. ``picture`` should be mostly bare paper."""
    lab = cv2.cvtColor(cv2.GaussianBlur(picture, (0, 0), 2), cv2.COLOR_RGB2LAB).astype(np.float32)
    sample = lab[::9, ::9][picture[::9, ::9].any(axis=2)]
    if not len(sample):
        return np.zeros(picture.shape[:2], np.uint8)
    # Paper is the most common bright color. A median would fail where most of the ground is built.
    bright = sample[sample[:, 0] >= np.percentile(sample[:, 0], 60)]
    paper = np.median(bright, axis=0)
    color = np.hypot(lab[..., 1] - paper[1], lab[..., 2] - paper[2])
    paint = ((color > PAINT) & picture.any(axis=2)).astype(np.uint8)
    return cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def join_strokes(ink: np.ndarray, stroke: float = STROKE, gap: float = GAP) -> np.ndarray:
    """Keep the straight strokes, and join those on one line across gaps."""
    thick = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    joined = np.zeros_like(ink)
    for direction in range(DIRECTIONS):
        strokes = cv2.morphologyEx(thick, cv2.MORPH_OPEN, _stroke(round(stroke / PIXEL), direction))
        bridged = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, _stroke(round(gap / PIXEL), direction))
        np.maximum(joined, bridged, out=joined)
    return joined


def drop_letters(ink: np.ndarray) -> np.ndarray:
    """Take out free-standing bold letters, before strokes of neighboring ones can join."""
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    bold = np.zeros(len(boxes), bool)
    bold[np.unique(labels[cv2.distanceTransform(ink, cv2.DIST_L2, 3) > BOLD])] = True
    sides = np.sort(boxes[:, 2:4] * PIXEL, axis=1)
    letter = bold & (sides[:, 0] > LETTER[0]) & (sides[:, 1] < LETTER[1])
    for number in np.flatnonzero(letter):
        x, y, width, height, _ = boxes[number]
        rows, columns = np.nonzero(labels[y : y + height, x : x + width] == number)
        _, size, _ = cv2.minAreaRect(np.column_stack([columns, rows]).astype(np.float32))
        letter[number] = min(size) * PIXEL > LETTER[0]
    letter[0] = False
    return np.where(letter[labels], 0, ink).astype(np.uint8)


def find_barriers(picture: np.ndarray) -> np.ndarray:
    """Where no street can go, ``COARSE`` times smaller than the picture. Ink is 1, paint 2."""
    barrier = np.maximum(join_strokes(drop_letters(find_ink(picture))), 2 * find_paint(picture))
    height, width = (side // COARSE * COARSE for side in barrier.shape)
    blocks = barrier[:height, :width].reshape(height // COARSE, COARSE, width // COARSE, COARSE)
    return blocks.max(axis=(1, 3))
