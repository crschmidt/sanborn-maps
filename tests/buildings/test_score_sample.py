"""Scoring the model of Boston against the sample that was read by eye."""

import importlib.util
import json
from pathlib import Path

import pytest
from shapely.geometry import box

from buildings.buildings import BuildingPart, Mansard
from buildings.materials import Material
from buildings.stories import parse_label

BOSTON = Path(__file__).resolve().parents[2] / "atlases" / "boston"


def load_script():
    spec = importlib.util.spec_from_file_location("score_sample", BOSTON / "score_sample.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


score_sample = load_script()


def make_part(outline, label="3B", mansard=None):
    stories, as_tall_as = parse_label(label)
    return BuildingPart(Material.BRICK, outline, (0, 0), stories, as_tall_as, mansard=mansard)


def make_place(material=("brick",), stories=("3B",), mansard=False):
    return {"x": 5, "y": 5, "material": material, "stories": stories, "mansard": mansard}


def test_a_place_gets_the_smallest_part_there():
    small, large = make_part(box(0, 0, 10, 10)), make_part(box(0, 0, 50, 50))
    places = [{"x": 5, "y": 5}, {"x": 30, "y": 30}, {"x": 90, "y": 90}]
    assert score_sample.find_parts([large, small], places) == [small, large, None]


def test_material_stories_and_mansard_are_checked_apart():
    part = make_part(box(0, 0, 10, 10), "1=3", Mansard("wood"))
    right = {"material": True, "stories": True, "mansard": True}
    assert score_sample.check(make_place(stories=["1=3"], mansard=True), part) == right
    wrong = {"material": False, "stories": False, "mansard": False}
    assert score_sample.check(make_place(["wood"], ["1"]), part) == wrong
    assert score_sample.check(make_place(), None) == wrong


def test_only_what_the_map_shows_is_checked():
    part = make_part(box(0, 0, 10, 10))
    assert score_sample.check(make_place(stories=[]), part) == {"material": True}
    assert score_sample.check(make_place(material=[]), part) == {}


def test_the_range_of_a_share():
    assert score_sample.find_range(50, 100) == pytest.approx((0.404, 0.596), abs=0.001)
    assert score_sample.find_range(10, 10)[1] == pytest.approx(1)


def test_every_reading_in_the_sample_can_be_scored():
    places = json.loads((BOSTON / "downtown-sample.json").read_text())["places"]
    assert len(places) == 300
    for place in places:
        assert all(Material.from_label(name) for name in place["material"])
        assert all(parse_label(label) for label in place["stories"])
