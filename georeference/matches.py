"""Find the same thing in two places: on a sheet and on the ground, or on two sheets."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from .atlas import Atlas
from .ground import Grid, Placement
from .reference import Reference
from .sheets import WORKERS, Sheet

PIXEL = 0.2  # meters

BUILDING = "building"  # painted buildings on a sheet, and today's buildings, found or by hand
NEIGHBOR = "neighbor"  # the same ink on two sheets
CORNER = "corner"  # a street corner pointed out by hand
JOIN = "join"  # the same place on two sheets, pointed out by hand


@dataclass(frozen=True)
class Match:
    """A point on a sheet that belongs at a ground point, or at a point on a neighboring sheet."""

    kind: str
    sheet: str
    scan: np.ndarray
    ground: np.ndarray | None = None
    neighbor: str | None = None
    neighbor_scan: np.ndarray | None = None


class Position(Protocol):
    """Anything that can say where a sheet's points are on the ground."""

    def to_ground(self, scan: np.ndarray) -> np.ndarray: ...


def distance(match: Match, positions: Mapping[str, Position]) -> float:
    """How far apart, in meters, the two ends of a match are."""
    here = positions[match.sheet].to_ground(match.scan)
    if match.neighbor:
        there = positions[match.neighbor].to_ground(match.neighbor_scan)
    else:
        there = match.ground
    return float(np.hypot(*(here - there)))


class _Window(NamedTuple):
    """How to cut pictures into windows, and what counts as a match. Sizes are in pixels."""

    size: int
    step: int
    least_drawn: float  # skip windows with less than this share drawn
    least_score: float  # correlation, up to 1


BUILDING_WINDOW = _Window(size=200, step=100, least_drawn=0.05, least_score=0.5)
NEIGHBOR_WINDOW = _Window(size=240, step=80, least_drawn=0.006, least_score=0.35)


def _peak_offset(before: float, peak: float, after: float) -> float:
    """Where a parabola through three values has its top, from the middle one."""
    curve = before - 2 * peak + after
    return (before - after) / (2 * curve) if curve else 0.0


def find_shift(
    template: np.ndarray, area: np.ndarray, radius: int, least_score: float
) -> np.ndarray | None:
    """How far to move a template, in pixels, to match an area that is ``radius`` wider all round.

    None if nothing matches, or if two places match about equally well.
    """
    if template.std() < 0.03 or area.std() < 0.03:
        return None
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    row, column = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[row, column]
    if best < least_score or min(row, column) < 2 or max(row, column) > 2 * radius - 2:
        return None
    elsewhere = scores.copy()
    elsewhere[max(0, row - 8) : row + 9, max(0, column - 8) : column + 9] = -1
    if elsewhere.max() > best - 0.05:
        return None
    right = _peak_offset(scores[row, column - 1], best, scores[row, column + 1])
    down = _peak_offset(scores[row - 1, column], best, scores[row + 1, column])
    return np.array([column - radius + right, row - radius + down])


def _match_pictures(
    template: np.ndarray, target: np.ndarray, usable: np.ndarray, radius: int, window: _Window
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Matching pixels in two pictures of the same ground."""
    pairs = []
    height, width = template.shape
    for top in range(radius, height - window.size - radius, window.step):
        for left in range(radius, width - window.size - radius, window.step):
            inside = np.s_[top : top + window.size, left : left + window.size]
            if usable[inside].mean() < 0.6 or template[inside].mean() < window.least_drawn:
                continue
            around = np.s_[
                top - radius : top + window.size + radius,
                left - radius : left + window.size + radius,
            ]
            shift = find_shift(template[inside], target[around], radius, window.least_score)
            if shift is not None:
                middle = np.array([left, top]) + (window.size - 1) / 2
                pairs.append((middle, middle + shift))
    return pairs


def _soften(picture: np.ndarray, pixels: float) -> np.ndarray:
    return cv2.GaussianBlur(picture, (0, 0), pixels)


def match_to_picture(
    sheet: Sheet, placement: Placement, target: np.ndarray, grid: Grid, radius: float
) -> list[Match]:
    """Match a sheet's buildings to a picture of buildings, up to ``radius`` meters away."""
    paint = _soften(sheet.lay(sheet.paint, placement, grid), 2)
    # Paint can be anywhere on the page, so an empty page counts as usable too.
    usable = np.ones_like(paint)
    pairs = _match_pictures(
        paint, _soften(target, 2), usable, round(radius / PIXEL), BUILDING_WINDOW
    )
    return [
        Match(BUILDING, sheet.name, placement.to_scan(grid.to_ground(here)), grid.to_ground(there))
        for here, there in pairs
    ]


def match_buildings(
    sheet: Sheet, placement: Placement, reference: Reference, radius: float
) -> list[Match]:
    grid = Grid.covering(placement.to_ground(sheet.corners), PIXEL, radius)
    target = reference.draw_buildings(grid).astype(np.float32)
    return match_to_picture(sheet, placement, target, grid, radius)


def match_neighbors(
    first: Sheet, second: Sheet, first_place: Placement, second_place: Placement, radius: float
) -> list[Match]:
    """Match the ink where two sheets overlap, such as a street that both draw."""
    corners = [first_place.to_ground(first.corners), second_place.to_ground(second.corners)]
    low = np.max([points.min(axis=0) for points in corners], axis=0)
    high = np.min([points.max(axis=0) for points in corners], axis=0)
    if (high - low < NEIGHBOR_WINDOW.size * PIXEL).any():
        return []
    grid = Grid.covering(np.array([low, high]), PIXEL, radius)
    usable = first.lay(first.page, first_place, grid) * second.lay(second.page, second_place, grid)
    pairs = _match_pictures(
        _soften(first.lay(first.ink, first_place, grid), 1.5),
        _soften(second.lay(second.ink, second_place, grid), 1.5),
        usable,
        round(radius / PIXEL),
        NEIGHBOR_WINDOW,
    )
    return [
        Match(
            NEIGHBOR,
            first.name,
            first_place.to_scan(grid.to_ground(here)),
            neighbor=second.name,
            neighbor_scan=second_place.to_scan(grid.to_ground(there)),
        )
        for here, there in pairs
    ]


def matches_by_hand(atlas: Atlas, reference: Reference) -> list[Match]:
    """The street corners, buildings and joins pointed out by hand."""
    corners = [
        Match(CORNER, name, np.array(corner.scan), reference.corner_ground(corner))
        for name in atlas.sheet_names()
        for corner in atlas.sheet_corners(name)
    ]
    buildings = [
        Match(BUILDING, name, np.array(point.scan), np.array(point.ground))
        for name in atlas.sheet_names()
        for point in atlas.sheet_buildings(name)
    ]
    joins = [
        Match(
            JOIN,
            join.sheets[0],
            np.array(join.scans[0]),
            neighbor=join.sheets[1],
            neighbor_scan=np.array(join.scans[1]),
        )
        for join in atlas.joins()
    ]
    return corners + buildings + joins


def match_all(
    sheets: dict[str, Sheet],
    placements: dict[str, Placement],
    reference: Reference,
    radius: float,
    neighbor_radius: float,
) -> list[Match]:
    """Every match to today's buildings and between neighboring sheets."""

    def to_buildings(name: str) -> list[Match]:
        return match_buildings(sheets[name], placements[name], reference, radius)

    def to_neighbor(pair: tuple[str, str]) -> list[Match]:
        first, second = pair
        return match_neighbors(
            sheets[first], sheets[second], placements[first], placements[second], neighbor_radius
        )

    with ThreadPoolExecutor(WORKERS) as workers:
        found = [*workers.map(to_buildings, sheets)]
        found += workers.map(to_neighbor, combinations(sheets, 2))
    return [match for matches in found for match in matches]


COLUMNS = ["kind", "sheet", "x", "y", "east", "north", "neighbor", "neighbor_x", "neighbor_y"]


def save_matches(path: Path, matches: list[Match]) -> None:
    def numbers(point: np.ndarray | None, digits: int) -> list[str]:
        return ["", ""] if point is None else [f"{value:.{digits}f}" for value in point]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for match in matches:
            writer.writerow(
                [match.kind, match.sheet, *numbers(match.scan, 1), *numbers(match.ground, 2)]
                + [match.neighbor or "", *numbers(match.neighbor_scan, 1)]
            )


def read_matches(path: Path) -> list[Match]:
    def point(row: dict[str, str], x: str, y: str) -> np.ndarray | None:
        return np.array([float(row[x]), float(row[y])]) if row[x] else None

    with path.open(encoding="utf-8", newline="") as file:
        return [
            Match(
                row["kind"],
                row["sheet"],
                np.array([float(row["x"]), float(row["y"])]),
                point(row, "east", "north"),
                row["neighbor"] or None,
                point(row, "neighbor_x", "neighbor_y"),
            )
            for row in csv.DictReader(file)
        ]
