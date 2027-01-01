"""Getting clusters of ink ready to read, and sorting out the answers."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping

from buildings.assemble import _most_telling
from buildings.figures import CROP_PX, _find_figures
from buildings.originals import find_sheet_turns, find_zooms
from buildings.reader import (
    UPRIGHT,
    Readings,
    _silence_needless_pale_ones,
    _silence_pieces,
    prepare_crops,
    turn_with_sheets,
)

CRS = "EPSG:26986"
WEST, NORTH = 233000, 903000


def test_each_place_gets_the_turn_and_zoom_of_its_sheet(tmp_path):
    def sheet(name, turn, scale, *bounds):
        geometry = transform_geom(CRS, "EPSG:4326", mapping(box(*bounds)))
        return {
            "type": "Feature",
            "properties": {"sheet": name, "turn": turn, "scale": scale},
            "geometry": geometry,
        }

    features = [
        sheet("1", -30, 0.0513, WEST, NORTH - 100, WEST + 100, NORTH),
        sheet("2", 12.5, 0.0998, WEST + 100, NORTH - 100, WEST + 200, NORTH),
    ]
    (tmp_path / "sheets.geojson").write_text(json.dumps({"features": features}))
    city = SimpleNamespace(
        folder=tmp_path,
        sheet_outlines="sheets.geojson",
        crs=CRS,
        origin_x=WEST,
        origin_y=NORTH,
        pixel_m=0.05,
    )
    centers = np.array([[1000, 1000], [3000, 500], [9000, 9000]])  # the last is on no sheet
    assert find_sheet_turns(city, centers).tolist() == [-30, 12.5, 0]
    assert find_zooms(city, centers).tolist() == [1, 2, 1]


def test_a_cluster_is_turned_back_to_how_its_sheet_was_drawn():
    upright = np.zeros((CROP_PX, CROP_PX), np.uint8)
    cv2.line(upright, (42, 20), (42, 42), 200, 5)  # points up from the middle
    # On the map, its sheet was turned 90 degrees counterclockwise, so it points left.
    on_map = np.rot90(upright).copy()
    back = turn_with_sheets(prepare_crops(on_map[None]), np.array([90.0]))
    assert torch.abs(back - prepare_crops(upright[None])).mean() < 0.02


def test_a_digit_cut_from_a_whole_number_is_ignored():
    whole = np.zeros((CROP_PX, CROP_PX), np.uint8)
    whole[30:55, 20:38] = whole[30:55, 45:60] = 200
    piece = np.zeros_like(whole)
    piece[30:55, 33:51] = 200  # the left half, now in the middle
    elsewhere = piece.copy()
    scores = np.zeros((3, len(UPRIGHT.classes)), np.float32)
    scores[:, UPRIGHT.classes.index("3")] = 1
    readings = Readings(
        chunk=np.zeros(3, int),
        part=np.array([0, 0, 1]),
        center=np.array([[100, 100], [87, 100], [87, 100]], np.float32),
        scores=scores,
    )
    _silence_pieces(readings, np.stack([whole, piece, elsewhere]), np.ones(3, int))
    assert readings.scores[:, 0].tolist() == [0, 1, 0]


def test_paler_ink_only_counts_where_no_number_was_found():
    readings = Readings(
        chunk=np.zeros(4, int),
        part=np.array([0, 0, 1, 1]),
        center=np.zeros((4, 2)),
        scores=np.array([[0.1, 0.9], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]),
    )
    _silence_needless_pale_ones(readings, pale=np.array([False, True, False, True]))
    assert readings.scores[:, 0].tolist() == [0.1, 1, 0.9, 0.1]


def test_a_basement_or_a_half_story_beats_plain_digits():
    assert _most_telling([(0.99, "5"), (0.8, "4B")]) == [(0.8, "4B")]
    assert _most_telling([(0.99, "2"), (0.9, "2.5")]) == [(0.9, "2.5")]
    assert _most_telling([(0.99, "5"), (0.3, "4B")]) == [(0.99, "5"), (0.3, "4B")]


def test_a_number_written_across_a_wall_is_whole_in_a_crowded_city():
    paper = np.full((300, 300), 230, np.float32)
    paper[100:130, 190:212] = 20  # part of it lies past the wall at 207
    building = box(50, 50, 207, 250)
    (cut,) = _find_figures(paper, (0, 0), building, crowded=False)
    (whole,) = _find_figures(paper, (0, 0), building, crowded=True)
    assert (whole.crop > 0).sum() == 30 * 22
    assert (cut.crop > 0).sum() < (whole.crop > 0).sum()


def test_a_number_is_cut_out_of_the_line_that_crosses_it():
    paper = np.full((400, 400), 230, np.float32)
    paper[120:150, 100:112] = 20
    cv2.line(paper, (60, 60), (340, 340), 20, 3)
    figures = _find_figures(paper, (0, 0), box(50, 50, 350, 350), crowded=True)
    assert any((figure.crop > 0.5).sum() > 150 for figure in figures)
