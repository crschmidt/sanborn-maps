"""Contact sheets: many small, numbered map crops on one image, for checking by eye."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .city import Box, City
from .shapes import ring_points

LABEL_HEIGHT_PX = 15
GAP_PX = 4
OUTLINE_COLOR = (0, 60, 210)
JPEG_QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 88]


def save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), JPEG_QUALITY)


def square_around(x: float, y: float, width: int) -> Box:
    left, top = int(x - width / 2), int(y - width / 2)
    return Box(left, top, left + width, top + width)


def crop_around(city: City, x: float, y: float, width: int, size: int) -> np.ndarray:
    """A square of map `width` map pixels across, drawn `size` pixels across."""
    return _resized(city.read_map(square_around(x, y, width)), size)


def crop_of_part(city: City, outline: Polygon, size: int) -> np.ndarray:
    """One building part with its outline drawn and everything around it faded."""
    left, top, right, bottom = outline.bounds
    width = int(max(right - left + 24, bottom - top + 24, 90))
    box = square_around((left + right) / 2, (top + bottom) / 2, width)
    image = city.read_map(box).copy()
    rings = [(ring - (box.left, box.top)).astype(np.int32) for ring in ring_points(outline)]
    inside = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(inside, rings, 1)
    image[inside == 0] = (image[inside == 0] * 0.35 + 255 * 0.65).astype(np.uint8)
    cv2.polylines(image, rings, True, OUTLINE_COLOR, max(1, width // size))
    return _resized(image, size)


def _resized(image: np.ndarray, size: int) -> np.ndarray:
    shrinking = len(image) > size
    method = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=method)


def contact_sheet(crops: list[np.ndarray], columns: int, first_number: int = 0) -> np.ndarray:
    """Lay out equal square crops in rows, each with its number above it."""
    size = len(crops[0])
    rows = -(-len(crops) // columns)
    row_height, column_width = size + LABEL_HEIGHT_PX, size + GAP_PX
    sheet = np.full((rows * row_height, columns * column_width, 3), 255, np.uint8)
    for index, crop in enumerate(crops):
        y, x = index // columns * row_height, index % columns * column_width
        sheet[y + LABEL_HEIGHT_PX : y + row_height, x : x + size] = crop
        label = str(first_number + index)
        cv2.putText(sheet, label, (x + 2, y + 11), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet
