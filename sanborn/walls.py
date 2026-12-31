"""Turn the pixel edges of building parts into straight walls and sharp corners.

Neighboring parts share walls. If each part were straightened alone, the shared walls would no
longer meet. So the outlines are first cut into arcs wherever three areas meet. Each arc is
straightened once, and the parts are then rebuilt from the straightened arcs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize

from .shapes import largest_polygon

# Lengths are in pixels. At 5 cm per pixel, 20 pixels is one meter on the ground.
SIMPLIFY_PX = 5.0  # how far a straightened wall may stray from the pixel edge
FALLBACK_SIMPLIFY_PX = 6
MIN_WALL_PX = 17.0  # shorter edges are kept as drawn or treated as a rounded-off corner
MAX_CORNER_MOVE_PX = 16.0
MIN_CORNER_ANGLE_SINE = 0.35  # walls closer to parallel than this don't make a clear corner
TRIM_SHARE = 0.18  # ignored at each end of a wall, where scanning rounds the corner

MIN_FACE_OVERLAP = 0.45
MAX_AREA_CHANGE_SHARE = 0.12  # a part that changes by more than this keeps its simple outline
MIN_AREA_CHANGE_ALLOWED_PX = 260


@dataclass
class Line:
    """An endless straight line."""

    center: np.ndarray
    direction: np.ndarray


@dataclass
class Edge:
    """One side of an outline, from corner to corner."""

    start: np.ndarray
    end: np.ndarray
    line: Line | None  # the best straight line through its middle, if it is long enough to say

    @property
    def is_wall(self) -> bool:
        return self.line is not None and np.hypot(*(self.end - self.start)) >= MIN_WALL_PX


def straighten(outlines: dict[int, Polygon]) -> dict[int, Polygon]:
    """Straighten a set of outlines that touch each other, keeping their shared walls shared."""
    numbers = list(outlines)
    originals = np.array([outlines[number] for number in numbers], object)
    faces = np.array(list(polygonize(shapely.unary_union(_straightened_arcs(originals)))), object)
    if len(faces) == 0:
        return {number: outlines[number].simplify(FALLBACK_SIMPLIFY_PX) for number in numbers}

    faces_of = _assign_faces(faces, originals)
    result = {}
    for index, number in enumerate(numbers):
        original = originals[index]
        straight = None
        if index in faces_of:
            straight = largest_polygon(shapely.unary_union(faces_of[index]))
        if straight is None or not _is_close(straight, original):
            straight = original.simplify(FALLBACK_SIMPLIFY_PX)
        result[number] = straight
    return result


def _straightened_arcs(outlines: np.ndarray) -> list[LineString]:
    edges = shapely.unary_union(shapely.boundary(outlines))
    merged = linemerge(edges) if edges.geom_type != "LineString" else edges
    arcs = []
    for arc in getattr(merged, "geoms", [merged]):
        points = np.array(arc.coords)
        is_loop = bool((points[0] == points[-1]).all())
        straight = _straighten_arc(points, is_loop)
        line = LineString(straight)
        usable = len(straight) > 1 and line.is_simple
        arcs.append(line if usable else arc.simplify(FALLBACK_SIMPLIFY_PX))
    return arcs


def _assign_faces(faces: np.ndarray, originals: np.ndarray) -> dict[int, list[Polygon]]:
    """Match each rebuilt area to the original outline it overlaps most."""
    face_index, original_index = shapely.STRtree(originals).query(faces, predicate="intersects")
    overlaps = shapely.area(shapely.intersection(faces[face_index], originals[original_index]))
    best: dict[int, tuple[float, int]] = {}
    for face, original, overlap in zip(face_index, original_index, overlaps):
        if overlap > best.get(face, (0, 0))[0]:
            best[face] = (overlap, original)
    matched: dict[int, list[Polygon]] = {}
    for face, (overlap, original) in best.items():
        if overlap > MIN_FACE_OVERLAP * faces[face].area:
            matched.setdefault(original, []).append(faces[face])
    return matched


def _is_close(straight: Polygon, original: Polygon) -> bool:
    if not straight.is_valid:
        return False
    change = shapely.area(shapely.symmetric_difference(straight, original))
    return change <= max(MAX_AREA_CHANGE_SHARE * original.area, MIN_AREA_CHANGE_ALLOWED_PX)


def _straighten_arc(points: np.ndarray, is_loop: bool) -> np.ndarray:
    """Replace a jagged run of pixel edges with straight walls and the corners between them."""
    path = _smooth(points)
    if is_loop:
        path = _start_at_far_corner(path)
    corners = np.array(LineString(path).simplify(SIMPLIFY_PX, preserve_topology=False).coords)
    if len(corners) < 3 or (is_loop and len(corners) < 5):
        return corners if len(corners) > 1 else points
    return _sharpen_corners(_fit_edges(path, corners), is_loop)


def _smooth(points: np.ndarray) -> np.ndarray:
    """Even out the pixel steps: a point every 2 pixels or so, each averaged with its neighbors."""
    line = LineString(points)
    steps = max(int(line.length / 2), 4)
    path = shapely.get_coordinates(line.interpolate(np.linspace(0, line.length, steps + 1)))
    path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return path


def _start_at_far_corner(loop: np.ndarray) -> np.ndarray:
    """Start a loop at the point farthest from its middle, which is sure to be a real corner."""
    start = np.argmax(((loop - loop.mean(axis=0)) ** 2).sum(axis=1))
    return np.vstack([loop[start:-1], loop[: start + 1]])


def _fit_edges(path: np.ndarray, corners: np.ndarray) -> list[Edge]:
    """Fit a line through the path between each pair of corners."""
    positions = [0]
    for corner in corners[1:-1]:
        after = positions[-1] + 1
        positions.append(after + int(np.argmin(((path[after:] - corner) ** 2).sum(axis=1))))
    positions.append(len(path) - 1)

    edges = []
    for first, last in zip(positions, positions[1:]):
        steps = last - first
        trim = max(int(steps * TRIM_SHARE), 1 if steps > 4 else 0)
        middle = path[first + trim : last - trim + 1]
        line = _fit_line(middle) if steps - 2 * trim >= 3 else None
        edges.append(Edge(path[first], path[last], line))
    return edges


def _fit_line(points: np.ndarray) -> Line:
    """The line that fits most of the points, giving less weight to the ones far from it."""
    weights = np.ones(len(points))
    for _ in range(4):
        center = (points * weights[:, None]).sum(axis=0) / weights.sum()
        offsets = points - center
        _, axes = np.linalg.eigh((offsets * weights[:, None]).T @ offsets)
        direction = axes[:, 1]
        distances = np.abs(offsets @ np.array([-direction[1], direction[0]]))
        weights = 1 / np.maximum(distances, 1.0) ** 1.5
    return Line(center, direction)


def _corner_between(before: Edge, after: Edge, drawn_corner: np.ndarray) -> np.ndarray | None:
    """Where two walls would meet, unless that is unclear or far from where the map has it."""
    one, other = before.line, after.line
    sine = one.direction[0] * other.direction[1] - one.direction[1] * other.direction[0]
    if abs(sine) < MIN_CORNER_ANGLE_SINE:
        return None
    offset = other.center - one.center
    along = (offset[0] * other.direction[1] - offset[1] * other.direction[0]) / sine
    corner = one.center + one.direction * along
    return corner if np.hypot(*(corner - drawn_corner)) < MAX_CORNER_MOVE_PX else None


def _sharpen_corners(edges: list[Edge], is_loop: bool) -> np.ndarray:
    """List the corners again, moving each to where the walls beside it would meet."""
    count = len(edges)
    corners = [] if is_loop else [edges[0].start]
    skipped = set()
    # Corner n lies between edge n - 1 and edge n. In a loop, corner 0 follows the last edge.
    for index in range(0 if is_loop else 1, count):
        if index in skipped:
            continue
        before, after = edges[index - 1], edges[index]
        if before.is_wall and after.is_wall:
            corner = _corner_between(before, after, after.start)
            corners.append(after.start if corner is None else corner)
            continue

        # A short edge between two walls is usually a corner that the scan rounded off.
        next_index = (index + 1) % count
        has_next = is_loop or index + 1 < count
        next_is_other_wall = edges[next_index].is_wall and next_index != (index - 1) % count
        if before.is_wall and has_next and next_is_other_wall:
            corner = _corner_between(before, edges[next_index], (after.start + after.end) / 2)
            if corner is not None:
                corners.append(corner)
                skipped.add(next_index)
                continue
        corners.append(after.start)

    if is_loop:
        if 0 in skipped and len(corners) > 3:
            corners = corners[1:]  # the last rounded corner took the place of the first one
        corners.append(corners[0])
    else:
        corners.append(edges[-1].end)
    return np.array(corners)
