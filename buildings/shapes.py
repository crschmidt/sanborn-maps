"""Small helpers for shapely polygons, and for sorting things into connected groups."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon


def largest_polygon(shape) -> Polygon:
    """The biggest piece of a shape that an operation may have broken up."""
    if shape.is_empty:
        return Polygon()
    return max(getattr(shape, "geoms", [shape]), key=lambda piece: piece.area)


def ring_points(polygon: Polygon) -> list[np.ndarray]:
    """Corner points of the outer edge, then of each hole."""
    return [np.array(ring.coords) for ring in [polygon.exterior, *polygon.interiors]]


class DisjointSets:
    """Union-find: join numbered items together, then ask which group each is in."""

    def __init__(self, count: int):
        self._parent = list(range(count))

    def find(self, item: int) -> int:
        """The item that stands for the whole group."""
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def join(self, item: int, into: int) -> None:
        self._parent[self.find(item)] = self.find(into)
