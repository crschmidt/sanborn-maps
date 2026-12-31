"""Step 4: cut out every cluster of ink that might be a story number.

Most clusters are something else: letters, wall ticks, stove pipes, roof symbols. The reader in
`reader.py` decides which are numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Polygon

from .city import Box, City
from .colors import brightness_shift
from .images import as_bytes, disk, distance_to_edge, square
from .shapes import ring_points
from .trace import load_traced_parts, traced_chunks

CROP_PX = 84  # about 4 meters on the ground, enough for the largest story numbers
INK_DARKNESS = 128
WALL_CLEARANCE_PX = 4  # ink this close to the part's own wall is probably the wall
MIN_MARK_AREA = 8
MAX_MARK_LENGTH = 62  # longer than any single digit
JOIN_REACH_PX = 7  # marks this close together make one number, such as 2 and ½ and B
MIN_FIGURE_LENGTH = 17
MIN_FIGURE_AREA = 45
WINDOW_MARGIN_PX = 4
STORED_SCALE = 200  # crops run from 0 to 1 but are stored as whole numbers up to this
PROCESSES = 4


@dataclass
class Figures:
    """Possible story numbers. All arrays have one entry per cluster of ink."""

    part: np.ndarray  # the part's place in its chunk's list
    center: np.ndarray  # (x, y) in map pixels
    wall_distance: np.ndarray  # pixels from the part's nearest wall
    part_area: np.ndarray  # square pixels
    crops: np.ndarray  # how dark each pixel is, 0 to STORED_SCALE

    @classmethod
    def load(cls, city: City, chunk: int) -> Figures:
        with np.load(_figures_path(city, chunk)) as file:
            return cls(**file)

    def save(self, city: City, chunk: int) -> None:
        np.savez_compressed(_figures_path(city, chunk), **vars(self))


def _figures_path(city: City, chunk: int):
    return city.work / "figures" / f"{chunk}.npz"


@dataclass
class _Figure:
    center: tuple[float, float]
    wall_distance: float
    part_area: float
    crop: np.ndarray


def _find_figures(
    brightness: np.ndarray, corner: tuple[int, int], outline: Polygon
) -> list[_Figure]:
    """Find the clusters of ink inside one part. `corner` is where the picture lies on the map."""
    rings = [points - corner for points in ring_points(outline)]
    left, top = np.maximum(np.floor(rings[0].min(axis=0)).astype(int) - 2, 0)
    right, bottom = np.ceil(rings[0].max(axis=0)).astype(int) + 3
    view = brightness[top:bottom, left:right]
    if min(view.shape) < 8:
        return []
    inside = np.zeros(view.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(ring - (left, top)).astype(np.int32) for ring in rings], 1)
    # A border of zeros makes the image's own edge count as a wall.
    padded = np.pad(inside, 1)
    clear_of_wall = cv2.erode(padded, square(3), iterations=WALL_CLEARANCE_PX)[1:-1, 1:-1] > 0
    wall_distance = distance_to_edge(padded)[1:-1, 1:-1]

    marks = _small_marks((view < INK_DARKNESS) & clear_of_wall)
    darkness = np.where(marks, np.clip((165 - view) / 110, 0, 1), 0).astype(np.float32)
    clusters, count = ndi.label(cv2.dilate(as_bytes(marks), disk(JOIN_REACH_PX)), np.ones((3, 3)))
    clusters = np.where(marks, clusters, 0)

    figures = []
    for cluster, where in enumerate(ndi.find_objects(clusters, count), start=1):
        if where is None:
            continue
        pixels = clusters[where] == cluster
        length = max(pixels.shape)
        if not MIN_FIGURE_LENGTH <= length <= CROP_PX or pixels.sum() < MIN_FIGURE_AREA:
            continue
        rows, columns = where
        x = (columns.start + columns.stop) / 2
        y = (rows.start + rows.stop) / 2
        figures.append(
            _Figure(
                center=(x + left + corner[0], y + top + corner[1]),
                wall_distance=float(wall_distance[int(y), int(x)]),
                part_area=float(inside.sum()),
                crop=_centered_crop(np.where(pixels, darkness[where], 0), where, int(x), int(y)),
            )
        )
    return figures


def _small_marks(ink: np.ndarray) -> np.ndarray:
    """Drop specks, and lines too long to be part of a digit."""
    marks, count = ndi.label(ink, np.ones((3, 3)))
    keep = np.zeros(count + 1, bool)
    for mark, where in enumerate(ndi.find_objects(marks), start=1):
        pixels = marks[where] == mark
        keep[mark] = pixels.sum() >= MIN_MARK_AREA and max(pixels.shape) <= MAX_MARK_LENGTH
    return keep[marks]


def _centered_crop(darkness: np.ndarray, where: tuple[slice, slice], x: int, y: int) -> np.ndarray:
    """Put a cluster in the middle of an empty square. It is never larger than the square."""
    crop = np.zeros((CROP_PX, CROP_PX), np.float32)
    top = where[0].start - y + CROP_PX // 2
    left = where[1].start - x + CROP_PX // 2
    height, width = darkness.shape
    crop[top : top + height, left : left + width] = darkness
    return crop


def _find_chunk_figures(city: City, chunk: int) -> int:
    cv2.setNumThreads(1)
    outlines = [part.outline for part in load_traced_parts(city, chunk)]
    found: list[tuple[int, _Figure]] = []
    if outlines:
        box = Box.around(outlines, WINDOW_MARGIN_PX)
        image = city.read_map(box)
        brightness = image.astype(np.float32).mean(axis=2) + brightness_shift(image, city.colors)
        for part, outline in enumerate(outlines):
            for figure in _find_figures(brightness, (box.left, box.top), outline):
                found.append((part, figure))
    figures = [figure for _, figure in found]
    crops = [(figure.crop * STORED_SCALE).astype(np.uint8) for figure in figures]
    Figures(
        part=np.array([part for part, _ in found], int),
        center=np.array([figure.center for figure in figures], np.float32).reshape(-1, 2),
        wall_distance=np.array([figure.wall_distance for figure in figures], np.float32),
        part_area=np.array([figure.part_area for figure in figures], np.float32),
        crops=np.array(crops, np.uint8).reshape(-1, CROP_PX, CROP_PX),
    ).save(city, chunk)
    return len(found)


def find_city_figures(city: City) -> None:
    (city.work / "figures").mkdir(exist_ok=True)
    chunks = [chunk for chunk in traced_chunks(city) if not _figures_path(city, chunk).exists()]
    with Pool(PROCESSES) as pool:
        count = sum(pool.imap_unordered(partial(_find_chunk_figures, city), chunks))
    print(f"found {count} clusters of ink")
