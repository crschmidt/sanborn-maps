"""Find hydrants: solid round dots in the streets, each with a small letter next to it.

The map draws other solid things. Roof symbols are less than half as wide. Upright boilers are as
large, but stand in painted buildings. Thick letters, sheet numbers, compass needles and
horizontal boilers can hold a disk of this size too, but there is more ink right around it.
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .ink import Marks

SMALLEST_DISK = 20  # a dot has to hold a disk this wide, in scan pixels
WIDTHS = (24, 56)
MAX_OVAL = 1.35
ROUND_AREA = (0.8, 1.2)  # the dot's area, over that of a circle as wide
RING = (4, 9)  # from the edge of the dot. Only pipes cross it.
MAX_RING_INK = 0.75
AROUND = 16  # from the edge of the dot, where there should be no paint
MAX_PAINT_AROUND = 0.9
MAX_RED = 35  # fire alarm boxes are red

CROP = 140  # scan pixels: the dot with its letter


class Dot(NamedTuple):
    x: float
    y: float
    radius: float
    ring_ink: float  # share of the ring that is ink
    paint: float  # share of the surroundings that is painted


def find_dots(scan: np.ndarray, marks: Marks) -> list[Dot]:
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SMALLEST_DISK, SMALLEST_DISK))
    solid = cv2.morphologyEx(marks.solid, cv2.MORPH_OPEN, disk)
    count, _, stats, middles = cv2.connectedComponentsWithStats(solid)
    dots = []
    for index in range(1, count):
        width, height, area = stats[index, 2:5]
        if not all(WIDTHS[0] <= size <= WIDTHS[1] for size in (width, height)):
            continue
        radius = (width + height) / 4
        if max(width, height) > MAX_OVAL * min(width, height):
            continue
        if not ROUND_AREA[0] < area / (np.pi * radius**2) < ROUND_AREA[1]:
            continue
        dot = _look_around(marks, *middles[index], radius)
        if dot.ring_ink < MAX_RING_INK and dot.paint < MAX_PAINT_AROUND and not _is_red(scan, dot):
            dots.append(dot)
    return dots


def _look_around(marks: Marks, x: float, y: float, radius: float) -> Dot:
    reach = int(radius + AROUND) + 2
    left, top = max(int(x) - reach, 0), max(int(y) - reach, 0)
    ink = marks.solid[top : int(y) + reach, left : int(x) + reach]
    rows, columns = np.ogrid[top : top + ink.shape[0], left : left + ink.shape[1]]
    away = np.hypot(columns - x, rows - y) - radius
    ring_ink = ink[(away > RING[0]) & (away < RING[1])].mean()
    close = np.argwhere((away > RING[0]) & (away < AROUND))[:, ::-1] + [left, top]
    return Dot(float(x), float(y), radius, float(ring_ink), float(marks.is_painted(close).mean()))


def _is_red(scan: np.ndarray, dot: Dot) -> bool:
    half = max(int(dot.radius * 0.6), 1)
    x, y = int(dot.x), int(dot.y)
    red, green, _ = scan[y - half : y + half, x - half : x + half].reshape(-1, 3).mean(axis=0)
    return red - green > MAX_RED


def crop_dot(scan: np.ndarray, dot: Dot) -> np.ndarray:
    """A gray square around a dot, as it stands on the scan."""
    gray = cv2.cvtColor(cv2.getRectSubPix(scan, (CROP, CROP), (dot.x, dot.y)), cv2.COLOR_RGB2GRAY)
    return gray
