"""Finding the marks for French roofs, on drawings of a few marks."""

import json

import cv2
import numpy as np
import pytest
import torch
from shapely.geometry import box

from buildings import assemble, export, mansards
from buildings.assemble import PartFinder
from buildings.buildings import BuildingPart, Mansard
from buildings.city import Box, City
from buildings.mansards import MansardMark
from buildings.materials import Material
from buildings.stories import Stories

PINK = (222, 170, 180)
HOUSE = box(20, 20, 220, 180)


def draw_caret(image, x, y, reach=10):
    for foot in (x - reach, x + reach):
        cv2.line(image, (x, y - 12), (foot, y + 12), (30, 30, 30), 4, cv2.LINE_AA)


@pytest.fixture
def picture(monkeypatch):
    """A pink house with black walls. This is all of the map."""
    image = np.full((200, 240, 3), 245, np.uint8)
    cv2.rectangle(image, (20, 20), (220, 180), PINK, -1)
    cv2.rectangle(image, (20, 20), (220, 180), (30, 30, 30), 4)

    def read_map(self, area):
        padded = cv2.copyMakeBorder(image, *[200] * 4, cv2.BORDER_CONSTANT, value=(245,) * 3)
        return padded[area.top + 200 : area.bottom + 200, area.left + 200 : area.right + 200]

    monkeypatch.setattr(City, "read_map", read_map)
    return image


@pytest.fixture
def city(tmp_path):
    return City(tmp_path, "Test", "", "", "EPSG:26986", 0, 0, 0.05, ())


def find(city):
    strokes = mansards.find_strokes(city, Box(-50, -50, 290, 250), [HOUSE])
    with torch.no_grad():
        return strokes, mansards.score(mansards.load_network(), strokes.crops)


def test_finds_a_caret_but_not_a_letter(city, picture):
    draw_caret(picture, 80, 100)
    cv2.putText(picture, "D", (140, 112), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 3)
    strokes, scores = find(city)
    (found,) = np.flatnonzero(scores > mansards.MIN_SCORE)
    assert np.allclose(strokes.center[found], (80, 100), atol=3)
    assert not mansards.has_number_inside(strokes.crops[found])


def test_finds_a_caret_that_touches_the_wall(city, picture):
    draw_caret(picture, 80, 164)
    strokes, scores = find(city)
    (found,) = np.flatnonzero(scores > mansards.MIN_SCORE)
    assert np.allclose(strokes.center[found], (80, 164), atol=6)


def test_a_number_inside_means_two_stories(city, picture):
    draw_caret(picture, 80, 100, reach=18)
    cv2.putText(picture, "2", (72, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    strokes, _ = find(city)
    caret = np.argmin(np.abs(strokes.center - (80, 100)).sum(axis=1))
    assert mansards.has_number_inside(strokes.crops[caret])


def test_a_stroke_without_a_hollow_has_no_number_inside():
    crop = np.zeros((2, mansards.CROP_PX, mansards.CROP_PX), np.uint8)
    assert not mansards.has_number_inside(crop)
    crop[:, 20:40, 30:32] = 255
    assert not mansards.has_number_inside(crop)


def test_roofs_are_written_as_words():
    for text in ("wood", "iron", "wood 2", "iron 2"):
        assert str(Mansard.parse(text)) == text
    with pytest.raises(ValueError):
        Mansard.parse("slate")


def make_parts():
    outlines = [box(left, 0, left + 100, 100) for left in (0, 200, 400)]
    return [
        BuildingPart(Material.BRICK, outline, (0, index), Stories(3))
        for index, outline in enumerate(outlines)
    ]


def test_marks_and_readings_by_eye_reach_their_parts(city, monkeypatch):
    marks = [MansardMark((x, 50), Mansard("wood"), 0.9) for x in (50, 250)]
    monkeypatch.setattr(assemble, "load_mansard_marks", lambda city: marks)
    by_eye = [{"x": 250, "y": 50, "mansard": None}, {"x": 450, "y": 50, "mansard": "iron 2"}]
    monkeypatch.setattr(City, "read_data", lambda self, name, default: by_eye)
    parts = make_parts()
    assemble._apply_mansards(city, parts, PartFinder(parts))
    assert [part.mansard for part in parts] == [Mansard("wood"), None, Mansard("iron", 2)]


def test_web_rows_name_the_roof_before_the_rings(city):
    city.web.mkdir()
    parts = make_parts()
    parts[0].mansard = Mansard("wood", 2)
    export._write_web_parts(city, parts)
    rows = json.loads((city.web / "parts.json").read_text())
    assert rows[0][5:] == ["wood 2", [50, 0, 0, 50, -50, 0, 0, -50]]
    assert rows[1][5:] == [[150, 0, 0, 50, -50, 0, 0, -50]]
