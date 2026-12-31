"""Place an atlas's sheets, from the key map to the finished bend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .atlas import Atlas
from .bend import Bend
from .fit import fit_placements
from .ground import Placement
from .matches import match_all, matches_by_hand, read_matches, save_matches
from .reference import Reference
from .search import find_sheets
from .sheets import read_sheets

# Match, fit and match again, looking less far each time: this many meters around for buildings,
# and for ink on neighboring sheets. Ink can be looked for farther away, because streets and
# lettering are less alike than rows of houses are.
RADII = ((8, 16), (5, 5), (3, 3))
BEND_RADIUS = 8


def find_atlas(atlas: Atlas, again: list[str]) -> None:
    """Find roughly where the sheets go. Keeps earlier results, except for sheets to do again."""
    sheets = read_sheets(atlas)
    placed = read_placements(atlas.rough_file) if atlas.rough_file.exists() else {}
    placed = {name: place for name, place in placed.items() if name in sheets and name not in again}
    placements = find_sheets(atlas, Reference.load(atlas), sheets, placed)
    save_placements(atlas.rough_file, placements)


def fit_atlas(atlas: Atlas) -> None:
    """Match, fit and bend all the sheets, starting from their rough positions."""
    reference = Reference.load(atlas)
    sheets = read_sheets(atlas)
    placements = read_placements(atlas.rough_file)
    by_hand = matches_by_hand(atlas, reference)
    for radius, neighbor_radius in RADII:
        matches = match_all(sheets, placements, reference, radius, neighbor_radius) + by_hand
        placements = fit_placements(placements, matches, atlas.relative_scales)
        print(f"looked {radius} m around: {len(matches)} matches", flush=True)
    matches = match_all(sheets, placements, reference, BEND_RADIUS, BEND_RADIUS) + by_hand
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
