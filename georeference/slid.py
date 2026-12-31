"""Find sheets that may have slid, for example by one house along a row of houses that look alike.

Such a sheet can still seem right to the fit. These checks look farther around than the fit does.
A sheet that is listed isn't always wrong, so look at it in the pictures.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import cv2
import numpy as np

from .bend import Bend
from .ground import Grid
from .matches import Match, match_neighbors
from .reference import Reference
from .sheets import WORKERS, Sheet

FAR = 4.0  # meters. Sheets that are right are nearly always closer than this.

PIXEL = 0.5  # meters
AROUND = 24.0  # meters to look around for a better place over today's buildings
STREET_COST = 0.7  # for buildings that land on a street, where landing on a building earns 1
CLEARLY_BETTER = 0.05  # the least difference between two scores that says something

NEIGHBOR_AROUND = 16.0  # meters to look around for the same ink on another sheet
FEWEST_MATCHES = 4
MOST_FAR = 0.45  # the share of matches with neighbors that may be far off


def find_slid_sheets(bend: Bend, sheets: dict[str, Sheet], reference: Reference) -> None:
    print("\nSheets that would fit today's buildings better somewhere else")
    with ThreadPoolExecutor(WORKERS) as workers:
        places = workers.map(lambda name: _better_place(sheets[name], bend, reference), sheets)
        better = {name: place for name, place in zip(sheets, places) if place}
    for name, (east, north, here, there) in better.items():
        print(
            f"{name:8}{east:+.1f} m east, {north:+.1f} m north: score {there:.2f}, not {here:.2f}"
        )
    if not better:
        print("none")

    print("\nSheets that don't line up with their neighbors")
    disagreeing = _disagreeing_neighbors(bend, sheets)
    for name, (share, neighbors) in disagreeing.items():
        print(f"{name:8}{share:.0%} of matches are far off, with {', '.join(neighbors)}")
    if not disagreeing:
        print("none")


def _better_place(
    sheet: Sheet, bend: Bend, reference: Reference
) -> tuple[float, float, float, float] | None:
    """How far east and north a sheet would fit clearly better, and its scores here and there.

    The score is the share of its buildings that cover today's, less those that are on streets.
    """
    placement = bend.placements[sheet.name]
    grid = Grid.covering(placement.to_ground(sheet.corners), PIXEL, AROUND)
    paint = sheet.lay(sheet.paint, placement, grid)
    buildings = reference.draw_buildings(grid).astype(np.float32)
    streets = reference.draw_streets(grid).astype(np.float32)
    worth = buildings - STREET_COST * streets * (1 - buildings)
    edge = round(AROUND / PIXEL)
    scores = cv2.matchTemplate(worth, paint[edge:-edge, edge:-edge], cv2.TM_CCORR) / paint.sum()
    row, column = np.unravel_index(scores.argmax(), scores.shape)
    near = round(FAR / PIXEL)
    here = scores[edge - near : edge + near + 1, edge - near : edge + near + 1].max()
    if scores.max() < here + CLEARLY_BETTER:
        return None
    return (column - edge) * PIXEL, (edge - row) * PIXEL, here, scores.max()


def _disagreeing_neighbors(
    bend: Bend, sheets: dict[str, Sheet]
) -> dict[str, tuple[float, list[str]]]:
    """The share of far matches, and which neighbors they are with, for sheets with too many."""

    def match_pair(pair: tuple[str, str]) -> list[Match]:
        first, second = pair
        places = bend.placements[first], bend.placements[second]
        return match_neighbors(sheets[first], sheets[second], *places, NEIGHBOR_AROUND)

    with ThreadPoolExecutor(WORKERS) as workers:
        pairs = [*workers.map(match_pair, combinations(sheets, 2))]
    positions = bend.positions()
    errors = defaultdict(list)
    for match in (match for matches in pairs for match in matches):
        here = positions[match.sheet].to_ground(match.scan)
        there = positions[match.neighbor].to_ground(match.neighbor_scan)
        error = np.hypot(*(here - there))
        errors[match.sheet].append((match.neighbor, error))
        errors[match.neighbor].append((match.sheet, error))
    found = {}
    for name in sheets:
        far = [neighbor for neighbor, error in errors[name] if error > FAR]
        if len(errors[name]) >= FEWEST_MATCHES and len(far) / len(errors[name]) > MOST_FAR:
            found[name] = len(far) / len(errors[name]), sorted(set(far))
    return found
