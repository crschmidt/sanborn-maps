"""Getting clusters of ink ready to read, and sorting out the answers."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from rasterio.warp import transform_geom
from shapely import STRtree
from shapely.geometry import box, mapping

from buildings.assemble import _beats_a_one, _front_first, _most_telling, _Number, _read_fronts
from buildings.buildings import BuildingPart, Source
from buildings.figures import CROP_PX, _find_crossing_figures, _find_figures
from buildings.materials import Material
from buildings.originals import find_sheet_turns, find_zooms
from buildings.reader import (
    UPRIGHT,
    Readings,
    _silence_doubtful,
    _silence_needless,
    _silence_pieces,
    prepare_crops,
    turn_with_sheets,
)
from buildings.stories import Stories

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
    _silence_needless(readings, np.array([False, True, False, True]))
    assert readings.scores[:, 0].tolist() == [0.1, 1, 0.9, 0.1]


def most_telling(*numbers):
    found = _most_telling([_Number(score, text, (0, 0)) for score, text in numbers])
    return [number.text for number in found]


def test_a_basement_or_a_half_story_beats_plain_digits():
    assert most_telling((0.99, "5"), (0.8, "4B")) == ["4B"]
    assert most_telling((0.99, "2"), (0.9, "2.5")) == ["2.5"]
    assert most_telling((0.99, "5"), (0.3, "4B")) == ["5", "4B"]


def test_a_doubtful_1_loses_to_a_fairly_likely_number_but_not_to_a_letter():
    crowded, other_city = SimpleNamespace(crowded=True), SimpleNamespace(crowded=False)

    def wins(city, text, score, one_score):
        return _beats_a_one(city, _Number(score, text, (0, 0)), one_score)

    assert wins(crowded, "2", 0.5, one_score=0.6)
    assert not wins(crowded, "2", 0.5, one_score=0.9)
    assert not wins(crowded, "5", 0.5, one_score=0.6)
    assert not wins(other_city, "2", 0.5, one_score=0.6)
    assert wins(other_city, "2", 0.7, one_score=0.9)


def test_the_front_number_counts_unless_the_other_is_a_letter():
    city = SimpleNamespace(pixel_m=0.05)
    house = box(4000, 4000, 4200, 4400)
    at_front, at_rear = (4040, 4360), (4040, 4040)

    def first(front, rear):
        numbers = [_Number(0.99, rear, at_rear), _Number(0.95, front, at_front)]
        return _front_first(city, house, numbers, STRtree([house]))[0].text

    assert first("3", "4") == "3"
    assert first("4B", "1B") == "4B"
    assert first("5", "3") == "3"  # the S of "flats"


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


def test_a_number_across_two_parts_is_whole_where_no_wall_lies_between():
    paper = np.full((300, 300), 230, np.float32)
    paper[100:130, 140:158] = 20
    parts = [box(50, 50, 150, 250), box(150, 50, 250, 250)]
    figures = _find_crossing_figures(paper, parts, pale=False)
    assert [part for part, _ in figures] == [0, 1]
    assert all((figure.crop > 0).sum() == 30 * 18 for _, figure in figures)
    assert [figure.second_choice for _, figure in figures] == [False, True]

    paper[:, 149:152] = 20  # a wall through it is another matter
    assert not _find_crossing_figures(paper, parts, pale=False)


def test_a_wall_keeps_numbers_on_both_sides_apart():
    paper = np.full((300, 300), 230, np.float32)
    paper[40:260, 149:152] = 20
    paper[100:130, 133:147] = paper[100:130, 153:167] = 20
    parts = [box(50, 50, 150, 250), box(150, 50, 250, 250)]
    figures = _find_crossing_figures(paper, parts, pale=False)
    assert [(part, (figure.crop > 0).sum()) for part, figure in figures] == [(0, 420), (1, 420)]


def test_a_cluster_by_a_wall_has_to_be_clear_and_not_a_1():
    scores = np.zeros((4, len(UPRIGHT.classes)))
    for row, (number, score) in enumerate([("4B", 0.9), ("1", 0.9), ("4B", 0.3), ("1", 0.9)]):
        scores[row, UPRIGHT.classes.index(number)] = score
    readings = Readings(np.zeros(4, int), np.zeros(4, int), np.zeros((4, 2)), scores)
    _silence_doubtful(readings, strict=np.array([True, True, True, False]))
    assert (readings.scores[:, 0] == 1).tolist() == [False, True, True, False]


def test_a_building_gets_the_number_on_its_stone_front():
    city = SimpleNamespace(pixel_m=0.05)

    def part(material, outline, stories=None):
        source = Source.NETWORK if stories else Source.GUESS
        return BuildingPart(material, outline, (0, 0), stories, source=source, confidence=0.9)

    front = part(Material.STONE, box(0, 0, 40, 200), Stories.parse("4B"))
    behind = part(Material.BRICK, box(40, 0, 500, 200))
    next_door = part(Material.BRICK, box(0, 200, 500, 400))
    parts = [front, behind, next_door]
    _read_fronts(city, parts, STRtree([some.outline for some in parts]))
    assert [str(some.stories) for some in parts] == ["4B", "4B", "None"]


def test_a_number_is_cut_off_the_box_of_an_elevator():
    paper = np.full((300, 300), 230, np.uint8)
    cv2.rectangle(paper, (100, 100), (145, 170), 20, 3)
    cv2.putText(paper, "3", (143, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, 20, 3)
    figures = _find_figures(paper.astype(np.float32), (0, 0), box(50, 50, 250, 250), crowded=True)
    cut_off = [figure for figure in figures if figure.strict]
    assert any((figure.crop > 0.5).sum() > 100 for figure in cut_off)
