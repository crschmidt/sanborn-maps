"""Part of step 7: tell the front of a building from its rear, where each has its own number.

On a slope, a house may have three stories on the street and four at the back. The map then
writes both numbers, each at its own end. The one at the front counts here, as the map's printed
heights are also those of the front.
"""

from __future__ import annotations

import cv2
import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from .images import distance_to_edge
from .shapes import ring_points
from .stories import Stories

MIN_APART_M = 4.5  # two readings closer than this may be of the same number
MAX_FROM_WALL_M = 3.5  # a number farther inside may be part of a note
STREET_WIDTH_M = 8  # open ground this wide, that leads out of the neighborhood
NEIGHBORHOOD_M = 75  # how far to look around each number
CELL_M = 0.5
MIN_NEARER_M = 2  # to the street, for one of the numbers to be at the front


def are_front_and_rear(
    one: tuple[float, float], other: tuple[float, float], outline: Polygon, pixel_m: float
) -> bool:
    """Whether two numbers in a part, given by place, are at different ends of it."""
    places = Point(one), Point(other)
    if places[0].distance(places[1]) * pixel_m < MIN_APART_M:
        return False
    return all(outline.exterior.distance(p) * pixel_m < MAX_FROM_WALL_M for p in places)


def choose_front(
    numbers: list[tuple[str, tuple[float, float]]], tree: shapely.STRtree, pixel_m: float
) -> str:
    """Which of two numbers is at the front. `tree` holds the outlines of all building parts."""
    nearer, farther = sorted(
        (_meters_to_street(place, tree, pixel_m), number) for number, place in numbers
    )
    if farther[0] - nearer[0] >= MIN_NEARER_M:
        return nearer[1]
    # Both are near open ground. A house on a slope has one more story at the back. A larger
    # difference is that of a building and its low rear wing.
    low, high = sorted((nearer[1], farther[1]), key=lambda text: Stories.parse(text).count)
    return low if Stories.parse(high).count - Stories.parse(low).count <= 1 else high


def _meters_to_street(place: tuple[float, float], tree: shapely.STRtree, pixel_m: float) -> float:
    cell = CELL_M / pixel_m
    reach = round(NEIGHBORHOOD_M / CELL_M)
    corner = np.array(place) - reach * cell
    window = shapely.box(*corner, *(corner + 2 * reach * cell))
    is_open = np.ones((2 * reach, 2 * reach), np.uint8)
    for outline in tree.geometries[tree.query(window, "intersects")]:
        rings = [np.round((ring - corner) / cell).astype(np.int32) for ring in ring_points(outline)]
        cv2.fillPoly(is_open, rings, 0)
    wide = distance_to_edge(is_open) * CELL_M > STREET_WIDTH_M / 2
    # A yard is closed in by buildings, but a street goes on past the edge of the window.
    _, areas = cv2.connectedComponents(wide.astype(np.uint8))
    at_edge = np.unique(np.r_[areas[0], areas[-1], areas[:, 0], areas[:, -1]])
    is_street = np.isin(areas, at_edge[at_edge > 0])
    if not is_street.any():
        return NEIGHBORHOOD_M
    return float(distance_to_edge(~is_street)[reach, reach]) * CELL_M
