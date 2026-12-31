"""Match the edges of blocks and lots on a sheet to the edges of today's parcels.

Lots change less than houses do, so this places sheets where few buildings still stand. Lines
only count where a parcel edge runs in the same direction, which keeps rows of similar lots from
matching in the wrong place.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .ground import Grid, Placement
from .matches import LOT, Match
from .reference import Reference
from .sheets import Sheet

PIXEL = 0.2  # meters, for finding and drawing lines
COARSE = 0.4  # meters, for comparing them, which is much faster and still close enough
DIRECTIONS = 8  # that lines are sorted into, over half a turn

# On the sheet, in fine pixels
LEAST_INK = 0.25  # how dark a line has to be, up to 1
PAINT_MARGIN = 9  # pixels; ink this close to paint is probably a building's wall
LINE = 41  # pixels; shorter lines are left out, because they are mostly lettering

# On the ground
SHORTEST_EDGE = 3.0  # meters
SOFTNESS = 3.0  # pixels that a line may be off and still count for more than half
LOT_WEIGHT = 0.35  # edges between two lots, compared with edges of a block

# Matching, in coarse pixels
WINDOW = 300
STEP = 150
LEAST_DRAWN = 1500  # pixels of lines in a window
CLEARLY_BETTER = 0.05  # than the next best place, in the share of lines that match


def _line_picture(direction: int) -> np.ndarray:
    """A short line through the middle of a small picture."""
    angle = np.pi * direction / DIRECTIONS
    reach = LINE // 2 * np.array([np.cos(angle), np.sin(angle)])
    start, end = (np.round(LINE // 2 + sign * reach).astype(int).tolist() for sign in (-1, 1))
    return cv2.line(np.zeros((LINE, LINE), np.uint8), start, end, 1)


def _lines_on_sheet(sheet: Sheet, placement: Placement, grid: Grid) -> list[np.ndarray]:
    """The long lines on a sheet, one picture for each direction."""
    ink = (sheet.lay(sheet.ink, placement, grid) > LEAST_INK).astype(np.uint8)
    paint = (sheet.lay(sheet.paint, placement, grid) > 0.5).astype(np.uint8)
    ink[cv2.dilate(paint, np.ones((PAINT_MARGIN, PAINT_MARGIN), np.uint8)) > 0] = 0
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    return [
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, _line_picture(direction)).astype(np.float32)
        for direction in range(DIRECTIONS)
    ]


def _edges_on_ground(rings: list[np.ndarray], grid: Grid) -> list[np.ndarray]:
    """Soft pictures of the edges of some rings, one for each direction."""
    pictures = [np.zeros((grid.height, grid.width), np.float32) for _ in range(DIRECTIONS)]
    west, south, east, north = grid.bounds
    for ring in rings:
        if (ring.max(axis=0) < [west, south]).any() or (ring.min(axis=0) > [east, north]).any():
            continue
        points = grid.to_pixels(ring)
        for start, end in zip(points[:-1], points[1:]):
            across, down = end - start
            if np.hypot(across, down) * grid.pixel < SHORTEST_EDGE:
                continue
            direction = np.arctan2(down, across) / np.pi * DIRECTIONS
            # An edge between two directions goes with both.
            for near in {int(np.floor(direction)), int(np.ceil(direction))}:
                ends = (np.round(point).astype(int).tolist() for point in (start, end))
                cv2.line(pictures[near % DIRECTIONS], *ends, 1)
    peak = 1 / (SOFTNESS * math.sqrt(2 * math.pi))  # of a line that is one pixel wide, once blurred
    return [
        np.minimum(cv2.GaussianBlur(picture, (0, 0), SOFTNESS) / peak, 1) for picture in pictures
    ]


def _shrink(picture: np.ndarray, grid: Grid) -> np.ndarray:
    return cv2.resize(picture, (grid.width, grid.height), interpolation=cv2.INTER_AREA)


def _find_shift(lines: list[np.ndarray], edges: list[np.ndarray], radius: int) -> np.ndarray | None:
    """How far to move a window's lines, in pixels, to put them on the edges. None if unclear."""
    drawn = sum(float(picture.sum()) for picture in lines)
    if drawn < LEAST_DRAWN:
        return None
    scores = sum(
        cv2.matchTemplate(there, here, cv2.TM_CCORR)
        for here, there in zip(lines, edges)
        if here.any()
    )
    scores = scores / drawn
    row, column = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[row, column]
    if min(row, column) < 2 or max(row, column) > 2 * radius - 2:
        return None
    around = 8  # pixels
    elsewhere = scores.copy()
    elsewhere[
        max(0, row - around) : row + around + 1, max(0, column - around) : column + around + 1
    ] = 0
    if elsewhere.max() > best - CLEARLY_BETTER:
        return None
    return np.array([column - radius, row - radius])


def match_lots(
    sheet: Sheet,
    placement: Placement,
    reference: Reference,
    radius: float,
) -> list[Match]:
    """Match a sheet's lines to parcel edges up to ``radius`` meters away."""
    if not reference.parcels:
        return []
    reach = round(radius / COARSE)
    coarse = Grid.covering(placement.to_ground(sheet.corners), COARSE, radius + 2)
    finer = round(COARSE / PIXEL)
    fine = Grid(coarse.west, coarse.north, PIXEL, finer * coarse.width, finer * coarse.height)
    lines = [_shrink(picture, coarse) for picture in _lines_on_sheet(sheet, placement, fine)]
    lots = [ring for parcel in reference.parcels for ring in parcel]
    block_edges = _edges_on_ground(reference.blocks, fine)
    lot_edges = _edges_on_ground(lots, fine)
    edges = [
        _shrink(block + LOT_WEIGHT * lot, coarse) for block, lot in zip(block_edges, lot_edges)
    ]
    matches = []
    for top in range(reach, coarse.height - WINDOW - reach + 1, STEP):
        for left in range(reach, coarse.width - WINDOW - reach + 1, STEP):
            inside = np.s_[top : top + WINDOW, left : left + WINDOW]
            around = np.s_[top - reach : top + WINDOW + reach, left - reach : left + WINDOW + reach]
            shift = _find_shift(
                [picture[inside] for picture in lines],
                [picture[around] for picture in edges],
                reach,
            )
            if shift is not None:
                middle = np.array([left, top]) + (WINDOW - 1) / 2
                scan = placement.to_scan(coarse.to_ground(middle))
                matches.append(Match(LOT, sheet.name, scan, coarse.to_ground(middle + shift)))
    return matches
