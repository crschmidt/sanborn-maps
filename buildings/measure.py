"""Step 3: check how each outline looks on the map, to tell buildings from stains and water.

A real building has an inked outline. Water tint and paper stains don't.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
from shapely.geometry import Polygon

from .city import Box, City, load_pickle, save_pickle
from .colors import brightness_shift
from .images import as_bytes, square
from .trace import load_traced_parts, traced_chunks

INK_DARKNESS = 135
INK_REACH_PX = 13  # ink within about 6 pixels of the outline counts
CHECK_EVERY_PX = 4
WINDOW_MARGIN_PX = 12
MIN_COLOR_BRIGHTNESS = 130  # leaves ink out of the color measurement
PROCESSES = 4


@dataclass
class Appearance:
    inked_share: float  # of the outline
    red: float  # the red channel of the part's typical color: high for pale blues


def _appearance_path(city: City):
    return city.work / "appearance.pkl"


def load_appearances(city: City) -> dict[tuple[int, int], Appearance]:
    """How each traced part looks, keyed by its chunk and its place in that chunk's list."""
    return load_pickle(_appearance_path(city))


def _inked_share(outline: Polygon, ink: np.ndarray, corner: tuple[int, int]) -> float:
    edge = outline.exterior
    count = max(int(edge.length / CHECK_EVERY_PX), 8)
    shares = np.linspace(0, 1, count, endpoint=False)
    points = [edge.interpolate(share, normalized=True).coords[0] for share in shares]
    x, y = (np.array(points).astype(int) - corner).T
    return float(ink[y, x].mean())


def _typical_red(outline: Polygon, image: np.ndarray, corner: tuple[int, int]) -> float:
    left, top, right, bottom = (int(value) for value in outline.bounds)
    x, y = corner
    crop = image[top - y : bottom - y + 1, left - x : right - x + 1]
    inside = np.zeros(crop.shape[:2], np.uint8)
    points = (np.array(outline.exterior.coords) - (left, top)).astype(np.int32)
    cv2.fillPoly(inside, [points], 1)
    colored = (inside > 0) & (crop.mean(axis=2) > MIN_COLOR_BRIGHTNESS)
    if colored.sum() <= 30:
        return 0.0
    sample = crop[colored][::7]
    return float(np.median(sample[:, 0]))


def _measure_chunk(city: City, chunk: int) -> dict[tuple[int, int], Appearance]:
    cv2.setNumThreads(1)
    parts = load_traced_parts(city, chunk)
    if not parts:
        return {}
    box = Box.around([part.outline for part in parts], WINDOW_MARGIN_PX)
    corner = (box.left, box.top)
    image = city.read_map(box)
    brightness = image.mean(axis=2) + brightness_shift(image, city.colors)
    ink = cv2.dilate(as_bytes(brightness < INK_DARKNESS), square(INK_REACH_PX))
    return {
        (chunk, index): Appearance(
            _inked_share(part.outline, ink, corner), _typical_red(part.outline, image, corner)
        )
        for index, part in enumerate(parts)
    }


def measure_city(city: City) -> None:
    appearances = {}
    with Pool(PROCESSES) as pool:
        for found in pool.imap_unordered(partial(_measure_chunk, city), traced_chunks(city)):
            appearances.update(found)
    save_pickle(appearances, _appearance_path(city))
    print(f"measured {len(appearances)} parts")
