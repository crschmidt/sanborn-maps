"""Place an atlas's sheets, from the key map to the finished bend."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .atlas import Atlas
from .bend import Bend
from .fit import fit_placements
from .ground import Placement
from .lots import match_lots
from .matches import (
    Match,
    match_buildings,
    match_neighbors,
    matches_by_hand,
    read_matches,
    save_matches,
)
from .reference import Reference
from .search import find_sheets
from .sheets import WORKERS, Sheet, read_sheets


class Radii(NamedTuple):
    """How many meters around to look for matches of each kind.

    Lines and lettering can be looked for farther away than buildings, because they are less alike
    than rows of houses are.
    """

    buildings: float
    lots: float
    neighbors: float


# Match, fit and match again, looking less far each time.
RADII = (Radii(8, 12, 16), Radii(5, 8, 5), Radii(3, 5, 3))
BEND_RADII = Radii(8, 10, 8)


def find_atlas(atlas: Atlas, again: list[str]) -> None:
    """Find roughly where the sheets go. Keeps earlier results, except for sheets to do again.

    Sheets that are placed by hand are always done again. It is quick, and one of them may depend
    on another whose points have changed.
    """
    sheets = read_sheets(atlas)
    placed = read_placements(atlas.rough_file) if atlas.rough_file.exists() else {}
    placed = {
        name: place
        for name, place in placed.items()
        if name in sheets and name not in again and not atlas.is_by_hand(name)
    }
    placements = find_sheets(atlas, Reference.load(atlas), sheets, placed)
    save_placements(atlas.rough_file, placements)


def _match_all(
    sheets: dict[str, Sheet], placements: dict[str, Placement], reference: Reference, radii: Radii
) -> list[Match]:
    """Every match to today's buildings and parcels, and between neighboring sheets."""
    _ = reference.blocks  # work these out once, before the workers all ask for them

    def to_today(name: str) -> list[Match]:
        sheet, placement = sheets[name], placements[name]
        buildings = match_buildings(sheet, placement, reference, radii.buildings)
        return buildings + match_lots(sheet, placement, reference, radii.lots)

    def to_neighbor(pair: tuple[str, str]) -> list[Match]:
        first, second = pair
        return match_neighbors(
            sheets[first], sheets[second], placements[first], placements[second], radii.neighbors
        )

    with ThreadPoolExecutor(WORKERS) as workers:
        found = [*workers.map(to_today, sheets)]
        found += workers.map(to_neighbor, combinations(sheets, 2))
    return [match for matches in found for match in matches]


def fit_atlas(atlas: Atlas) -> None:
    """Match, fit and bend all the sheets, starting from their rough positions."""
    reference = Reference.load(atlas)
    sheets = read_sheets(atlas)
    placements = read_placements(atlas.rough_file)
    by_hand = matches_by_hand(atlas, reference)
    for radii in RADII:
        matches = _match_all(sheets, placements, reference, radii) + by_hand
        placements = fit_placements(placements, matches, atlas.relative_scales)
        print(f"looked {radii.buildings} m around: {len(matches)} matches", flush=True)
    matches = _match_all(sheets, placements, reference, BEND_RADII) + by_hand
    bend = Bend(placements, matches)
    print(f"bend: kept {len(bend.matches)} of {len(matches)} matches")
    save_placements(atlas.placements_file, placements)
    save_matches(atlas.matches_file, bend.matches)


def save_placements(path: Path, placements: dict[str, Placement]) -> None:
    rows = [
        f'  "{name}": {json.dumps([[float(f"{v:.9g}") for v in row] for row in place.matrix])}'
        for name, place in placements.items()
    ]
    path.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")


def read_placements(path: Path) -> dict[str, Placement]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {name: Placement(np.array(matrix)) for name, matrix in saved.items()}


def read_bend(atlas: Atlas) -> Bend:
    """The finished placements and bend, from the saved files."""
    return Bend(read_placements(atlas.placements_file), read_matches(atlas.matches_file))
