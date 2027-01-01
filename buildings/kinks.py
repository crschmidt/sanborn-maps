"""Take small kinks out of walls that are otherwise straight.

Ink that touches a wall, such as a letter or the end of a lot line, can leave a notch in its
outline. `walls` keeps any notch deeper than its limit, because raising that limit would flatten
real details too. Here the shape decides. A kink is small, and the wall runs on in the same line
after it, or ends at a corner. Bays and porches stick out further, or have a flat front.

Parts that touch share their corner points, so a point is always moved or dropped in all of them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

Point = tuple[float, float]

# Lengths are in pixels. At 5 cm per pixel, 20 pixels is one meter on the ground.
MAX_DEPTH_PX = 10.0
MAX_LENGTH_PX = 50.0  # of a kink, along the wall
MAX_FLAT_FRONT_PX = 22.0  # a bump with a longer straight front is a real one
MAX_POINTS = 5  # inside one kink
MIN_WALL_PX = 30.0  # the longer wall beside a kink
MIN_OTHER_WALL_PX = 12.0
MAX_TURN_SINE = 0.1  # the walls on both sides may differ by about 6 degrees
MAX_WALL_OFFSET_PX = 3.0  # how far the second wall may stand from the line of the first
MIN_CORNER_ANGLE_SINE = 0.5
MAX_CORNER_MOVE_PX = 12.0
NEARBY_PX = 2.0


@dataclass
class Kink:
    """Points to drop, and where the corner after them should go if the kink runs up to one."""

    dropped: list[Point]
    corner: Point | None = None
    new_corner: Point | None = None


def remove_kinks(outlines: Sequence[Polygon]) -> tuple[list[Polygon], int]:
    """The outlines without their kinks, and how many kinks there were."""
    owners, neighbors = _shared_points(outlines)
    free = {point for point, others in neighbors.items() if len(others) == 2}
    tree = shapely.STRtree(outlines)
    replaced: dict[Point, Point | None] = {}
    touched: set[Point] = set()
    count = 0
    for index, outline in enumerate(outlines):
        for ring in [outline.exterior, *outline.interiors]:
            points = list(ring.coords)[:-1]
            for path, kink in _find_kinks(points, free):
                if touched.intersection(path):
                    continue
                if _crowds_a_neighbor(path, kink, index, owners, tree):
                    continue
                touched.update(path)
                replaced.update(dict.fromkeys(kink.dropped))
                if kink.corner is not None:
                    replaced[kink.corner] = kink.new_corner
                count += 1

    changed = {index for point in replaced for index in owners[point]}
    result = list(outlines)
    for index in changed:
        new = _rebuild(outlines[index], replaced)
        if new is not None:
            result[index] = new
    return result, count


def _shared_points(outlines: Sequence[Polygon]):
    """Which outlines use each corner point, and which points it is joined to."""
    owners: dict[Point, set[int]] = defaultdict(set)
    neighbors: dict[Point, set[Point]] = defaultdict(set)
    for index, outline in enumerate(outlines):
        for ring in [outline.exterior, *outline.interiors]:
            points = list(ring.coords)
            for one, other in zip(points, points[1:]):
                owners[one].add(index)
                neighbors[one].add(other)
                neighbors[other].add(one)
    return owners, neighbors


def _find_kinks(points: list[Point], free: set[Point]):
    """Yield each kink with all the points from the wall before it to the wall after it."""
    size = len(points)
    for way in (1, -1):  # a kink that ends at a corner is only seen from its other end
        ring = points[::way]
        for start in range(size):
            for inside in range(1, min(MAX_POINTS, size - 4) + 1):
                path = [ring[(start + step) % size] for step in range(inside + 4)]
                if not free.issuperset(path[2:-2]):
                    break
                kink = _as_kink(path, free)
                if kink:
                    yield path, kink
                    break


def _as_kink(path: list[Point], free: set[Point]) -> Kink | None:
    """`path` is a wall (two points), the points of a possible kink, and another wall."""
    at = np.array(path)
    wall, other = at[1] - at[0], at[-1] - at[-2]
    wall_length, other_length = np.hypot(*wall), np.hypot(*other)
    if max(wall_length, other_length) < MIN_WALL_PX:
        return None
    if min(wall_length, other_length) < MIN_OTHER_WALL_PX:
        return None
    sides = np.hypot(*np.diff(at[1:-1], axis=0).T)
    if sides.max() > MAX_LENGTH_PX:
        return None
    sine = (wall[0] * other[1] - wall[1] * other[0]) / (wall_length * other_length)
    if abs(sine) < MAX_TURN_SINE and wall @ other > 0:
        return _kink_in_wall(path, at, wall, other)
    if abs(sine) > MIN_CORNER_ANGLE_SINE and wall_length >= MIN_WALL_PX and path[-2] in free:
        return _kink_at_corner(path, at, wall / wall_length, other)
    return None


def _kink_in_wall(path, at, wall, other) -> Kink | None:
    longer, base = (wall, at[1]) if np.hypot(*wall) >= np.hypot(*other) else (other, at[-2])
    along, depth = _measure(at[1:-1] - base, longer / np.hypot(*longer))
    if abs(depth[-1] - depth[0]) > MAX_WALL_OFFSET_PX or not 0 < along[-1] - along[0]:
        return None
    if along[-1] - along[0] > MAX_LENGTH_PX or np.abs(depth).max() > MAX_DEPTH_PX:
        return None
    return None if _has_flat_front(along, depth) else Kink(path[2:-2])


def _kink_at_corner(path, at, direction, other) -> Kink | None:
    along, depth = _measure(at[1:-1] - at[1], direction)
    if np.abs(depth).max() > MAX_DEPTH_PX or not 0 < along[-1] <= MAX_LENGTH_PX:
        return None
    steps = np.diff(depth)
    if not (steps.min() < -2 and steps.max() > 2) or _has_flat_front(along, depth):
        return None  # a single step in or out may well be real
    if min(depth.max(), -depth.min()) > MAX_WALL_OFFSET_PX:
        return None  # a jog across the line of the wall, such as the corner of a bay
    offset = at[-2] - at[1]
    crossing = direction[0] * other[1] - direction[1] * other[0]
    corner = at[1] + direction * (offset[0] * other[1] - offset[1] * other[0]) / crossing
    if np.hypot(*(corner - at[-2])) > MAX_CORNER_MOVE_PX or (corner - at[1]) @ direction <= 0:
        return None
    return Kink(path[2:-2], path[-2], (float(corner[0]), float(corner[1])))


def _measure(offsets: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return offsets @ direction, offsets @ np.array([-direction[1], direction[0]])


def _has_flat_front(along: np.ndarray, depth: np.ndarray) -> bool:
    """Whether a side that runs along the wall, but apart from it, is long enough to be real."""
    lengths, rises = np.diff(along), np.abs(np.diff(depth))
    apart = np.minimum(np.abs(depth[:-1]), np.abs(depth[1:])) > MAX_WALL_OFFSET_PX
    return bool((apart & (lengths > MAX_FLAT_FRONT_PX) & (rises < 0.25 * lengths)).any())


def _crowds_a_neighbor(path, kink: Kink, index, owners, tree) -> bool:
    """Whether a part that doesn't share the kink's points lies where the wall would move."""
    end = kink.new_corner or path[-2]
    patch = LineString([*path[1:-1], end, path[1]]).buffer(NEARBY_PX)
    moved = [*kink.dropped, *([kink.corner] if kink.corner else [])]
    return any(
        other != index and not all(other in owners[point] for point in moved)
        for other in tree.query(patch, predicate="intersects").tolist()
    )


def _rebuild(outline: Polygon, replaced: dict[Point, Point | None]) -> Polygon | None:
    rings = []
    for ring in [outline.exterior, *outline.interiors]:
        points = [replaced.get(point, point) for point in list(ring.coords)[:-1]]
        points = [point for point in points if point is not None]
        if len(points) < 3:
            return None
        rings.append(points)
    new = Polygon(rings[0], rings[1:])
    return new if new.is_valid else None
