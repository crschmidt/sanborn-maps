"""Finding labels such as 1=3, and cutting them into their two numbers."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon

from buildings.buildings import BuildingPart
from buildings.equals import find_equals_signs, is_upside_down, level_strip, split_sides
from buildings.figures import STORED_SCALE, EqualsLabels
from buildings.materials import Material
from buildings.reader import cut_sides
from buildings.stories import SizeBonus, Stories, parse_label

MIDDLE = (150, 150)


def draw_label(turn: float = 0) -> np.ndarray:
    """A tall bar, an equals sign and a square, turned clockwise."""
    ink = np.zeros((300, 300), np.float32)
    cv2.rectangle(ink, (118, 138), (122, 162), 1, -1)
    cv2.line(ink, (143, 146), (157, 146), 1, 2)
    cv2.line(ink, (143, 154), (157, 154), 1, 2)
    cv2.rectangle(ink, (172, 138), (190, 162), 1, 3)
    return cv2.warpAffine(ink, cv2.getRotationMatrix2D(MIDDLE, -turn, 1), (300, 300))


def find(ink: np.ndarray):
    marks = cv2.connectedComponentsWithStats((ink > 0.5).astype(np.uint8), connectivity=8)[1:]
    return find_equals_signs(*marks)


@pytest.mark.parametrize("turn", [0, 25, -70])
def test_both_sides_are_cut_out_level(turn):
    ink = draw_label(turn)
    (sign,) = find(ink)
    strip = level_strip(ink, sign)
    if is_upside_down(np.degrees(sign.angle), sheet_turn=0):
        strip = np.rot90(strip, 2)
    bar, square = split_sides(strip, 84)
    assert np.ptp(np.nonzero(bar > 0.5)[1]) < 8 < np.ptp(np.nonzero(square > 0.5)[1])
    assert np.ptp(np.nonzero(bar > 0.5)[0]) > 20


def test_a_pipe_is_not_an_equals_sign():
    ink = draw_label()
    for left in (60, 80, 100, 200, 220):
        cv2.line(ink, (left, 146), (left + 14, 146), 1, 2)
        cv2.line(ink, (left, 154), (left + 14, 154), 1, 2)
    assert find(ink) == []


def test_strokes_need_a_number_on_each_side():
    ink = draw_label()
    ink[:, 165:] = 0
    assert find(ink) == []


def test_lettering_runs_right_or_up_on_its_sheet():
    assert not is_upside_down(0, sheet_turn=0)
    assert not is_upside_down(-90, sheet_turn=0)
    assert is_upside_down(90, sheet_turn=0)
    assert is_upside_down(180, sheet_turn=0)
    assert not is_upside_down(90, sheet_turn=-90)  # the sheet lies a quarter turn clockwise


def test_a_hall_is_as_tall_as_its_label_says():
    stories, as_tall_as = parse_label("1=3")
    outline = Polygon([(0, 0), (400, 0), (400, 400), (0, 400)])
    hall = BuildingPart(Material.BRICK, outline, (0, 0), stories=stories, as_tall_as=as_tall_as)
    assert hall.stories.count == 1
    assert hall.label == "1=3"
    bonus = SizeBonus(from_m2=100, to_m2=800, per_doubling_m=0.5)
    for size_bonus in (None, bonus):  # the hall covers 400 m²
        city = SimpleNamespace(square_meters=lambda pixels: pixels / 400, size_bonus=size_bonus)
        height_m = hall.estimate_height(city)
        assert height_m == Stories(3).height_m(Material.BRICK, 400, size_bonus)
    assert parse_label("2B") == (Stories(2, basement=True), None)


def test_a_chunk_without_buildings_has_no_labels(tmp_path):
    city = SimpleNamespace(work=tmp_path)
    assert not EqualsLabels.exist(city, 14051)


def test_faint_gray_is_not_taken_for_ink():
    """Labels are saved as whole numbers. Haze around the = must not hide the number beside it."""
    ink = draw_label()
    (sign,) = find(ink)
    strip = level_strip(np.maximum(ink, 0.05), sign)
    labels = EqualsLabels(
        part=np.zeros(1, int),
        center=np.zeros((1, 2)),
        angle=np.zeros(1),
        strips=(strip[None] * STORED_SCALE).astype(np.uint8),
    )
    ((bar, square),) = cut_sides(labels, np.zeros(1))
    for side in (bar, square):
        assert np.ptp(np.nonzero(side)[0]) > 20
        assert np.ptp(np.nonzero(side)[1]) < 25
