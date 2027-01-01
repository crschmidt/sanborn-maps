"""Find fire alarm boxes on a scanned sheet: numbers in circles with a thick black outline.

They are printed at the same size on every sheet, whatever the sheet's scale, so this works in scan
pixels. Most are in a street and filled with red. Some are inside a building, and then the
building's own color fills them. So what they all share is the outline, which is whole, round and
thick. Sprinklers and tanks have round outlines too, but thin ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SHRUNK = 2  # work on a copy this many times smaller than the scan
RADII = np.arange(14, 25)  # of the middle of the outline, in pixels of the smaller copy
ROUGH = 2  # the first look is at a copy that is smaller again by this much
ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
INK_BLUR = 25  # pixels of the smaller copy: ink is darker than the area this far around it
INK_DARKER = 90  # how much darker than its surroundings solid ink is, from 0 to 255. Dark red
# paint can be 60 darker than paper.

# The limits below only drop what is surely not a box. `is_box` makes the real decision.
MIN_ROUGH_OUTLINE = 0.7
SAME_PX = 50  # circles whose middles are closer than this are one circle, found twice


@dataclass(frozen=True)
class Circle:
    """A round outline on a scan, in scan pixels."""

    x: float
    y: float
    radius: float  # to the middle of the outline
    outline: float  # the share of the outline that is inked
    thickness: float  # of the outline
    wobble: float  # how far the outline strays from a circle. A square's strays by 4 or more
    red: float  # how much redder than the paper the inside is, in Lab units
    red_around: float  # the same, just outside the outline


def find_ink(small: np.ndarray) -> np.ndarray:
    """How inked each pixel is, from 0 to 1. Red and blue paint count as bare paper.

    The red channel hardly darkens in red paint, so it tells a black outline from its filling.
    """
    red = small[..., 0].astype(np.float32)
    background = cv2.medianBlur(small[..., 0], 2 * INK_BLUR + 1).astype(np.float32)
    return np.clip((background - red) / INK_DARKER, 0, 1)


def find_redness(small: np.ndarray) -> np.ndarray:
    """How much redder than the paper each pixel is, in Lab units."""
    lab_a = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 1]
    return cv2.medianBlur(lab_a, 5).astype(np.float32) - np.median(lab_a[::8, ::8])


def _ring(radius: float, width: float) -> np.ndarray:
    """A filter that averages over a ring."""
    reach = int(radius + width) + 1
    y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    ring = (np.abs(np.hypot(x, y) - radius) <= width / 2).astype(np.float32)
    return ring / ring.sum()


def _sample(picture: np.ndarray, x: float, y: float, radii: np.ndarray) -> np.ndarray:
    """The picture around a point: a row for each radius, a column for each angle."""
    radii = np.asarray(radii, np.float32)[:, None]
    columns = (x + radii * np.cos(ANGLES)).astype(np.float32)
    rows = (y + radii * np.sin(ANGLES)).astype(np.float32)
    return cv2.remap(picture, columns, rows, cv2.INTER_LINEAR)


def _measure(ink: np.ndarray, red: np.ndarray, x: float, y: float, radius: float) -> Circle:
    """Fit the circle more closely, then measure it."""

    def inked(place: tuple[float, float, float]) -> float:
        return float(_sample(ink, place[0], place[1], [place[2] - 0.5, place[2] + 0.5]).mean())

    best = (float(x), float(y), float(radius))
    for step in (1.0, 0.5, 0.25):
        for _ in range(4):
            tries = [
                (best[0] + dx * step, best[1] + dy * step, best[2] + dr * step)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dr in (-1, 0, 1)
            ]
            better = max(tries, key=inked)
            if inked(better) <= inked(best):
                break
            best = better
    x, y, radius = best
    # A pen's wobble may put the outline a little nearer or farther at some angles.
    near = _sample(ink, x, y, np.arange(radius - 2, radius + 2.1, 0.5))
    across = _sample(ink, x, y, np.arange(radius - 5, radius + 5.1, 0.5))
    steps = np.arange(-6, 6.1, 0.5)[:, None]
    dark = _sample(ink, x, y, radius + steps[:, 0]) ** 2 + 1e-6
    strays = (dark * steps).sum(axis=0) / dark.sum(axis=0)
    inside = _sample(red, x, y, np.arange(2, radius - 3))
    around = _sample(red, x, y, np.arange(radius + 5, radius + 9))
    return Circle(
        x=round(float((x + 0.5) * SHRUNK - 0.5), 1),
        y=round(float((y + 0.5) * SHRUNK - 0.5), 1),
        radius=round(radius * SHRUNK, 1),
        outline=round(float((near.max(axis=0) > 0.6).mean()), 3),
        thickness=round(float(np.median((across > 0.5).sum(axis=0))) / 2 * SHRUNK, 1),
        wobble=round(float(strays.std()) * SHRUNK, 1),
        red=round(float(np.median(inside)), 1),
        red_around=round(float(np.median(around)), 1),
    )


def find_circles(scan: np.ndarray) -> list[Circle]:
    """Everything on a scan that is a little like a fire alarm box, best first."""
    small = cv2.resize(scan, None, fx=1 / SHRUNK, fy=1 / SHRUNK, interpolation=cv2.INTER_AREA)
    ink, red = find_ink(small), find_redness(small)
    rough_ink = cv2.resize(ink, None, fx=1 / ROUGH, fy=1 / ROUGH, interpolation=cv2.INTER_AREA)

    best = np.zeros(rough_ink.shape, np.float32)
    best_radius = np.full(rough_ink.shape, RADII.mean())
    for radius in RADII[::ROUGH]:
        outline = cv2.filter2D(rough_ink, -1, _ring(radius / ROUGH, 1.5))
        better = outline > best
        best[better], best_radius[better] = outline[better], radius

    spacing = np.ones((RADII[0] + 1,) * 2)  # two boxes can't be closer than this
    peaks = (best > MIN_ROUGH_OUTLINE) & (best == cv2.dilate(best, spacing))
    # Solid ink gives patches of equal peaks. One of each will do.
    _, _, _, middles = cv2.connectedComponentsWithStats(
        cv2.dilate(peaks.astype(np.uint8), np.ones((3, 3), np.uint8))
    )
    circles = []
    for x, y in middles[1:]:
        radius = best_radius[round(y), round(x)]
        x, y = (x + 0.5) * ROUGH - 0.5, (y + 0.5) * ROUGH - 0.5
        circles.append(_measure(ink, red, x, y, radius))
    return drop_repeats(circles)


def likeness(circle: Circle) -> float:
    """How much a circle is like a box: a whole, thick, round outline, and red only inside."""
    redder = min(max((circle.red - circle.red_around) / 12, 0), 1)
    thick = min(circle.thickness / 10, 1)
    return circle.outline + thick + redder - 0.1 * circle.wobble


def drop_repeats(circles: list[Circle]) -> list[Circle]:
    """Keep the best of the circles that share a place. Best first."""
    kept: list[Circle] = []
    for circle in sorted(circles, key=likeness, reverse=True):
        if all(np.hypot(circle.x - k.x, circle.y - k.y) > SAME_PX for k in kept):
            kept.append(circle)
    return kept
