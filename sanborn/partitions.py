"""Work out which ink is a wall between building parts, and close the gaps in broken walls.

The map draws a wall inside a building as a solid line, or as a dashed one where there is an
opening. The same ink also draws story numbers, names and roof symbols. Three ideas tell them
apart:

* Ink that is long, or that reaches the building's outline, is a wall.
* A short straight stroke might be a dash. It only counts if a chain of dashes, each pointing at
  the next, leads to a wall.
* Where a wall has a gap, its two loose ends point at each other, so they can be joined up.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .images import as_bytes, disk
from .shapes import DisjointSets

# Lengths are in pixels. At 5 cm per pixel, 20 pixels is one meter on the ground.
MIN_WALL_LENGTH = 75  # ink this long is a wall wherever it is
MIN_WALL_LENGTH_AT_OUTLINE = 25
MIN_OUTLINE_CONTACT = 10  # pixels of ink on the outline
MIN_DASH_LENGTH = 9
MIN_DASH_AREA = 12
MAX_DASH_THICKNESS = 1.75  # standard deviation across the stroke
MIN_DASH_STRETCH = 3.2  # length over thickness, both as standard deviations

END_PATH_LENGTH = 22  # how far to follow a line back from its end to see where it points
MIN_END_PATH_LENGTH = 7
MAX_END_PATH_BEND = 1.8

MAX_GAP = 190
MAX_GAP_OFFSET = 14  # how far to the side of its aim a line may land
MIN_GAP_IN_BUILDING = 0.97
MAX_GAP_OVER_WALLS = 0.05

LAST_STEP_RANGE = range(5, 30)  # how far a leftover end may reach to touch a wall


@dataclass
class InkPieces:
    """The separate connected pieces of ink in and around the buildings."""

    labels: np.ndarray  # the number of the piece at each pixel, or 0
    slices: list[tuple[slice, slice]]  # where piece n is, at index n - 1
    is_wall: np.ndarray
    is_dash: np.ndarray

    def pixels(self, piece: int) -> tuple[tuple[slice, slice], np.ndarray]:
        where = self.slices[piece - 1]
        return where, self.labels[where] == piece


@dataclass
class LooseEnds:
    """The ends of ink lines. All arrays have one entry per end. Points are (row, column)."""

    points: np.ndarray
    directions: np.ndarray  # unit vectors pointing off the end of the line
    path_lengths: np.ndarray  # pixels of straight line behind the end, up to END_PATH_LENGTH
    pieces: np.ndarray  # the ink piece each end belongs to

    def __len__(self) -> int:
        return len(self.points)


def find_partitions(
    ink: np.ndarray, buildings: np.ndarray, extra_walls: Sequence[Sequence[Sequence[int]]] = ()
) -> np.ndarray:
    """A 0/1 image of the walls inside and around the buildings.

    `extra_walls` are lines of (x, y) points drawn by hand where the map's own ink isn't enough.
    """
    pieces = _sort_ink(ink, buildings)
    solid_walls = pieces.is_wall[pieces.labels]
    line_ink = solid_walls | pieces.is_dash[pieces.labels]
    ends = _find_loose_ends(line_ink, buildings, pieces.labels)
    joins = _match_ends(ends, buildings, solid_walls)

    chains = DisjointSets(len(pieces.is_wall))
    for first, second in joins:
        chains.join(int(ends.pieces[first]), into=int(ends.pieces[second]))
    chains_with_a_wall = {chains.find(int(piece)) for piece in np.flatnonzero(pieces.is_wall)}

    def leads_to_wall(piece: int) -> bool:
        return chains.find(int(piece)) in chains_with_a_wall

    walls = as_bytes(solid_walls)
    for dash in np.flatnonzero(pieces.is_dash):
        if leads_to_wall(dash):
            where, pixels = pieces.pixels(dash)
            walls[where][pixels] = 1
    for first, second in joins:
        if leads_to_wall(ends.pieces[first]):
            _draw_line(walls, ends.points[first], ends.points[second])
    joined = {end for join in joins for end in join}
    for end in range(len(ends)):
        if end not in joined and leads_to_wall(ends.pieces[end]):
            _extend_to_wall(walls, ends.points[end], ends.directions[end], buildings, solid_walls)
    for line in extra_walls:
        cv2.polylines(walls, [np.array(line, np.int32)], isClosed=False, color=1, thickness=5)
    return walls


def _draw_line(walls: np.ndarray, start: np.ndarray, end: np.ndarray) -> None:
    """Draw between two (row, column) points. OpenCV wants them the other way round."""
    start_xy = int(start[1]), int(start[0])
    end_xy = int(end[1]), int(end[0])
    cv2.line(walls, start_xy, end_xy, color=1, thickness=3)


def _sort_ink(ink: np.ndarray, buildings: np.ndarray) -> InkPieces:
    """Split the ink into connected pieces and pick out the walls and the possible dashes."""
    footprint = as_bytes(buildings)
    nearby = cv2.dilate(footprint, disk(9)) > 0
    outline = nearby & ~(cv2.erode(footprint, disk(7)) > 0)
    labels, count = ndi.label(ink & nearby, np.ones((3, 3)))
    slices = ndi.find_objects(labels)
    contact = np.bincount(labels[outline], minlength=count + 1)
    area = np.bincount(labels.ravel(), minlength=count + 1)

    pieces = InkPieces(labels, slices, np.zeros(count + 1, bool), np.zeros(count + 1, bool))
    for piece, (rows, columns) in enumerate(slices, start=1):
        length = np.hypot(rows.stop - rows.start, columns.stop - columns.start)
        at_outline = contact[piece] > MIN_OUTLINE_CONTACT
        if length > MIN_WALL_LENGTH or (at_outline and length > MIN_WALL_LENGTH_AT_OUTLINE):
            pieces.is_wall[piece] = True
        elif length >= MIN_DASH_LENGTH and area[piece] > MIN_DASH_AREA:
            pieces.is_dash[piece] = _is_straight_stroke(pieces.pixels(piece)[1])
    return pieces


def _is_straight_stroke(pixels: np.ndarray) -> bool:
    rows, columns = np.nonzero(pixels)
    # The eigenvalues of the covariance are the spread across the stroke and along it, squared.
    across, along = np.linalg.eigvalsh(np.cov(np.c_[columns, rows].T))
    thin = np.sqrt(max(across, 0)) < MAX_DASH_THICKNESS
    return thin and np.sqrt(along) > MIN_DASH_STRETCH * np.sqrt(max(across, 0.1))


def _find_loose_ends(
    line_ink: np.ndarray, buildings: np.ndarray, piece_labels: np.ndarray
) -> LooseEnds:
    """Find where lines stop inside a building, and which way each was heading."""
    skeleton = skeletonize(line_ink)
    neighbors = ndi.convolve(skeleton.astype(int), np.ones((3, 3)), mode="constant") - 1
    well_inside = cv2.erode(as_bytes(buildings), disk(5)) > 0
    points, directions, lengths, pieces = [], [], [], []
    for row, column in zip(*np.nonzero(skeleton & (neighbors == 1) & well_inside)):
        path = _follow_line(skeleton, row, column)
        if len(path) < MIN_END_PATH_LENGTH:
            continue
        direction = path[0] - path[-1]
        direction /= np.hypot(*direction)
        sideways = np.array([-direction[1], direction[0]])
        if np.abs((path - path.mean(axis=0)) @ sideways).max() > MAX_END_PATH_BEND:
            continue
        points.append((row, column))
        directions.append(direction)
        lengths.append(len(path))
        pieces.append(piece_labels[row, column])
    return LooseEnds(
        np.array(points, float).reshape(-1, 2),
        np.array(directions, float).reshape(-1, 2),
        np.array(lengths, int),
        np.array(pieces, int),
    )


def _follow_line(skeleton: np.ndarray, row: int, column: int) -> np.ndarray:
    """Walk along a one-pixel-wide line from its end until it forks, stops or is long enough."""
    height, width = skeleton.shape
    path = [(row, column)]
    seen = {(row, column)}
    while len(path) < END_PATH_LENGTH:
        row, column = path[-1]
        onward = [
            (r, c)
            for r in range(max(row - 1, 0), min(row + 2, height))
            for c in range(max(column - 1, 0), min(column + 2, width))
            if skeleton[r, c] and (r, c) not in seen
        ]
        if not onward or (len(onward) > 1 and len(path) > 1):
            break
        path.append(onward[0])
        seen.add(onward[0])
    return np.array(path, float)


def _max_angle(gap: float, path_length: int) -> float:
    """How many degrees a line may point away from the end it is joined to.

    Lines may be off by more across a short gap. A longer gap needs a longer straight line on
    both sides to trust its direction at all.
    """
    if gap < 25:
        return 20
    if gap < 75 and path_length >= 9:
        return 13
    if path_length >= (12 if gap < 75 else 21):
        return 5
    return 0


def _match_ends(
    ends: LooseEnds, buildings: np.ndarray, solid_walls: np.ndarray
) -> list[tuple[int, int]]:
    """Pair up loose ends that point at each other across a gap, best pairs first."""
    candidates = []
    for first in range(len(ends)):
        offsets = ends.points - ends.points[first]
        gaps = np.hypot(*offsets.T)
        for second in np.flatnonzero((gaps > 2) & (gaps < MAX_GAP)):
            if second <= first:
                continue
            gap = gaps[second]
            across = offsets[second] / gap
            aim = [across @ ends.directions[first], -across @ ends.directions[second]]
            angles = np.degrees(np.arccos(np.clip(aim, -1, 1)))
            miss = max(np.sin(np.radians(angles)) * gap)
            path_length = min(ends.path_lengths[first], ends.path_lengths[second])
            if (
                max(angles) < _max_angle(gap, path_length)
                and miss < MAX_GAP_OFFSET
                and _gap_is_clear(ends.points[first], ends.points[second], buildings, solid_walls)
            ):
                candidates.append((gap + 4 * max(angles), first, int(second)))

    used: set[int] = set()
    joins = []
    for _, first, second in sorted(candidates):
        if first not in used and second not in used:
            used |= {first, second}
            joins.append((first, second))
    return joins


def _gap_is_clear(
    start: np.ndarray, end: np.ndarray, buildings: np.ndarray, solid_walls: np.ndarray
) -> bool:
    """Whether a straight line between two ends stays in the building and crosses no wall."""
    gap = np.hypot(*(end - start))
    if gap <= 8:
        return True
    rows, columns = np.linspace(start, end, int(gap)).astype(int).T
    middle = slice(3, -3)  # the ends themselves are allowed to touch a wall
    return (
        buildings[rows, columns].mean() > MIN_GAP_IN_BUILDING
        and solid_walls[rows[middle], columns[middle]].mean() < MAX_GAP_OVER_WALLS
    )


def _extend_to_wall(
    walls: np.ndarray,
    point: np.ndarray,
    direction: np.ndarray,
    buildings: np.ndarray,
    solid_walls: np.ndarray,
) -> None:
    """Carry a line on in its own direction if that soon reaches a wall or the outline."""
    height, width = walls.shape
    for step in LAST_STEP_RANGE:
        row, column = (int(value) for value in point + direction * step)
        if not (0 <= row < height and 0 <= column < width):
            return
        if not buildings[row, column] or solid_walls[row, column]:
            _draw_line(walls, point, np.array([row, column]))
            return
