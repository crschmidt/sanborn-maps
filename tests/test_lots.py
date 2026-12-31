"""Matching the lines on a sheet to today's parcels."""

import cv2
import numpy as np
import pytest

from georeference.ground import Placement
from georeference.lots import match_lots
from georeference.reference import Reference
from georeference.sheets import SHRUNK, Sheet

SCALE = 0.05
SIZE = (5600, 5600)  # scan pixels, which is 280 meters

# Two rows of lots on each side of a street, from the middle of the sheet
LOTS = [
    np.array([[x, y], [x + 30, y], [x + 30, y + 18], [x, y + 18], [x, y]], float)
    for x in (-75, -45, 15, 45)
    for y in (-54, -36, -18, 0, 18, 36)
]


def draw_sheet(rings, placement):
    ink = np.zeros((SIZE[1] // SHRUNK, SIZE[0] // SHRUNK), np.uint8)
    for ring in rings:
        points = np.round(placement.to_scan(ring) / SHRUNK).astype(np.int32)
        cv2.polylines(ink, [points], True, 255, 1)
    return Sheet("1", SIZE, np.zeros_like(ink), ink, np.full_like(ink, 255))


def test_lots_that_touch_make_one_block():
    blocks = Reference([], [], [[lot] for lot in LOTS]).blocks
    assert len(blocks) == 2
    assert np.ptp(blocks[0], axis=0) == pytest.approx([60, 108], abs=0.5)


def test_lines_on_a_sheet_are_found_on_the_parcels():
    placement = Placement.from_middle(np.array([0, 0]), 0, SCALE, np.array(SIZE) / 2)
    parcels = [[lot + [4, -3]] for lot in LOTS]
    matches = match_lots(draw_sheet(LOTS, placement), placement, Reference([], [], parcels), 8)
    assert matches
    for match in matches:
        moved = match.ground - placement.to_ground(match.scan)
        assert moved == pytest.approx([4, -3], abs=0.5)


def test_a_street_without_corners_is_not_a_match():
    """It could slide along itself, so it doesn't say where the sheet belongs."""
    placement = Placement.from_middle(np.array([0, 0]), 0, SCALE, np.array(SIZE) / 2)
    sides = [np.array([[x, -500], [x + 60, -500], [x + 60, 500], [x, 500]]) for x in (-70, 10)]
    parcels = [[np.vstack([side, side[:1]]).astype(float)] for side in sides]
    sheet = draw_sheet([parcel[0] for parcel in parcels], placement)
    assert match_lots(sheet, placement, Reference([], [], parcels), 8) == []
