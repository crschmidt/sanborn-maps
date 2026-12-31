"""Measure how far off the placed sheets are.

No measurement uses its own answers: the first hides some buildings from the fit, the second
leaves out the parcels, and the third uses a map that the fit never sees. The last check looks for
sheets that slid.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.coords import disjoint_bounds
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from .atlas import Atlas
from .bend import Bend
from .fit import fit_placements
from .ground import Grid
from .lots import match_lots
from .matches import (
    BUILDING,
    LOT,
    PIXEL,
    Match,
    Position,
    distance,
    match_buildings,
    match_to_picture,
)
from .place import read_bend
from .reference import Reference
from .sheets import WORKERS, Sheet, find_paint, read_sheets
from .slid import find_slid_sheets

SEARCH_RADIUS = 10  # meters; wider than the fit's, so that bad errors aren't hidden
BLOCK = 120  # meters; buildings are hidden by whole blocks, because neighbors err alike
FOLDS = 6
NEAR = 50  # meters; lot lines this close to several buildings are held in place by them
SEVERAL = 4


def describe(errors: list[float]) -> str:
    if not errors:
        return "none"
    middle, most = np.percentile(errors, [50, 90])
    return f"{middle:4.1f} m, 9 in 10 within {most:4.1f} m ({len(errors)})"


def _errors(matches: list[Match], positions: Mapping[str, Position]) -> dict[str, list[float]]:
    errors: dict[str, list[float]] = {name: [] for name in positions}
    for match in matches:
        errors[match.sheet].append(distance(match, positions))
    return errors


def _print_errors(
    title: str, straight: dict[str, list[float]], bent: dict[str, list[float]]
) -> None:
    print(f"\n{title}\n{'sheet':8}{'straight':38}bent")
    for name in straight:
        if straight[name]:
            print(f"{name:8}{describe(straight[name]):38}{describe(bent[name])}")
    everything = [
        [error for errors in each.values() for error in errors] for each in (straight, bent)
    ]
    print(f"{'all':8}{describe(everything[0]):38}{describe(everything[1])}")


def _check_hidden_buildings(
    atlas: Atlas, bend: Bend, sheets: dict[str, Sheet], reference: Reference
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Hide each block in turn, place the sheets again, and see where its buildings land."""
    tests = [
        match
        for name, sheet in sheets.items()
        for match in match_buildings(sheet, bend.placements[name], reference, SEARCH_RADIUS)
    ]

    def block(match: Match) -> tuple[int, int]:
        east, north = match.ground // BLOCK
        return int(east), int(north)

    blocks = sorted({block(match) for match in tests})
    order = np.random.default_rng(1).permutation(len(blocks))
    straight: dict[str, list[float]] = {name: [] for name in sheets}
    bent: dict[str, list[float]] = {name: [] for name in sheets}
    for fold in range(FOLDS):
        hidden = {blocks[index] for index in order[fold::FOLDS]}
        kept = [
            match for match in bend.matches if match.kind != BUILDING or block(match) not in hidden
        ]
        placements = fit_placements(bend.placements, kept, atlas.relative_scales)
        test = [match for match in tests if block(match) in hidden]
        for errors, positions in (
            (straight, placements),
            (bent, Bend(placements, kept).positions()),
        ):
            for name, found in _errors(test, positions).items():
                errors[name] += found
    return straight, bent


def _check_lots(atlas: Atlas, bend: Bend, sheets: dict[str, Sheet], reference: Reference) -> None:
    """Fit the sheets without any parcels, and see how far their lot lines are from the parcels."""
    kept = [match for match in bend.matches if match.kind != LOT]
    placements = fit_placements(bend.placements, kept, atlas.relative_scales)
    positions = Bend(placements, kept).positions()

    def match_sheet(name: str) -> list[Match]:
        return match_lots(sheets[name], bend.placements[name], reference, SEARCH_RADIUS)

    _ = reference.blocks  # work these out once, before the workers all ask for them
    with ThreadPoolExecutor(WORKERS) as workers:
        lots = [match for matches in workers.map(match_sheet, sheets) for match in matches]
    _print_errors(
        "Lot lines and today's parcels, fitted without the parcels",
        _errors(lots, placements),
        _errors(lots, positions),
    )

    def is_held(lot: Match) -> bool:
        buildings = [m.ground for m in kept if m.kind == BUILDING and m.sheet == lot.sheet]
        if not buildings:
            return False
        distances = np.hypot(*(np.array(buildings) - lot.ground).T)
        return np.count_nonzero(distances < NEAR) >= SEVERAL

    held = [lot for lot in lots if is_held(lot)]
    if held:
        moves = [lot.ground - positions[lot.sheet].to_ground(lot.scan) for lot in held]
        east, north = np.median(moves, axis=0)
        print(f"near old houses: {describe([distance(lot, positions) for lot in held])}")
        print(f"there, the parcels lean {east:+.1f} m east, {north:+.1f} m north")


def _match_to_map(bend: Bend, sheets: dict[str, Sheet], url: str) -> list[Match]:
    """Match the sheets to the buildings that a finished map also draws."""

    def match_sheet(name: str) -> list[Match]:
        sheet, placement = sheets[name], bend.placements[name]
        grid = Grid.covering(placement.to_ground(sheet.corners), PIXEL, SEARCH_RADIUS)
        with rasterio.open(url) as finished:
            if disjoint_bounds(grid.bounds, finished.bounds):
                return []
            picture = finished.read(
                window=from_bounds(*grid.bounds, finished.transform),
                out_shape=(3, grid.height, grid.width),
                resampling=Resampling.average,
                boundless=True,
                fill_value=255,
            )
        paint = find_paint(np.moveaxis(picture, 0, 2).copy(), blur=0.5, ink_gap=5)
        return match_to_picture(
            sheet, placement, paint.astype(np.float32) / 255, grid, SEARCH_RADIUS
        )

    with ThreadPoolExecutor(WORKERS) as workers:
        return [match for matches in workers.map(match_sheet, sheets) for match in matches]


def check_atlas(atlas: Atlas) -> None:
    bend = read_bend(atlas)
    sheets = read_sheets(atlas)
    reference = Reference.load(atlas)
    scales = ", ".join(f"{name} {place.scale:.4f}" for name, place in bend.placements.items())
    print(f"meters for each scan pixel: {scales}")
    errors = _check_hidden_buildings(atlas, bend, sheets, reference)
    _print_errors("Today's buildings, hidden from the fit", *errors)
    if reference.parcels:
        _check_lots(atlas, bend, sheets, reference)
    if atlas.compare_with:
        matches = _match_to_map(bend, sheets, atlas.compare_with)
        errors = _errors(matches, bend.placements), _errors(matches, bend.positions())
        _print_errors("The same buildings on a finished map", *errors)
    find_slid_sheets(bend, sheets, reference)
