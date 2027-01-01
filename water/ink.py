"""Ink and paint on a scanned sheet, at full size.

All of this works in scan pixels. Sheets drawn at half scale need nothing special: their hydrants
and dashes are as large on paper as those on any other sheet.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from georeference.sheets import PAINT_COLOR, find_paint

# Ink is this much darker than its surroundings, from 0 to 255.
SOLID_DARKER, SOLID_AROUND = 35, 61
SOLID_BRIGHTEST = 165
# Thin lines that nearly touch need a tighter look.
FINE_DARKER, FINE_AROUND = 25, 13

PAINT_SHRUNK = 4
PAINT_BLUR, INK_IN_PAINT = 0.5, 5  # shrunken pixels
PAINT_AROUND = 13  # shrunken pixels


@dataclass(frozen=True)
class Marks:
    """What is drawn on a sheet. Anything but 0 is ink or paint."""

    solid: np.ndarray  # dots and letters keep their full width
    fine: np.ndarray  # the two lines of a pipe stay apart
    paint: np.ndarray  # smaller by PAINT_SHRUNK

    def is_painted(self, points: np.ndarray) -> np.ndarray:
        """Whether each (x, y) point is on a painted building.

        Dark ink can pass for a speck of paint, so what counts is most of the ground around it.
        """
        around = cv2.blur((self.paint > 0).astype(np.float32), (PAINT_AROUND, PAINT_AROUND))
        x, y = (np.asarray(points).reshape(-1, 2) / PAINT_SHRUNK).astype(int).T
        height, width = self.paint.shape
        return around[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)] > 0.5


def find_marks(
    scan: np.ndarray,
    usable: np.ndarray,
    paint_color: float = PAINT_COLOR,
    paper_color: tuple[float, float] | None = None,
) -> Marks:
    """``usable`` is 0 on the parts of the page that show other ground, or none.

    The colors are the atlas's own, as in `georeference.sheets.find_paint`.
    """
    gray = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY)
    wide = cv2.blur(gray, (SOLID_AROUND, SOLID_AROUND))
    solid = (gray < np.minimum(SOLID_BRIGHTEST, cv2.subtract(wide, SOLID_DARKER))) & (usable > 0)
    near = cv2.blur(gray, (FINE_AROUND, FINE_AROUND))
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.7)
    fine = (gray < cv2.subtract(wide, FINE_DARKER)) & (smooth < cv2.subtract(near, FINE_DARKER))
    fine &= usable > 0
    shrink = 1 / PAINT_SHRUNK
    small = cv2.resize(scan, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    paint = find_paint(small, PAINT_BLUR, INK_IN_PAINT, paint_color, paper_color)
    return Marks(solid.astype(np.uint8), fine.astype(np.uint8), paint)
