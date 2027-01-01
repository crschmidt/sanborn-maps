"""Combining outlines, numbers and corrections, on a few made-up buildings."""

import json

import pytest
from shapely.geometry import Point, Polygon, box

from buildings import assemble
from buildings.assemble import PartFinder
from buildings.buildings import BuildingPart, Source
from buildings.city import City
from buildings.materials import Material
from buildings.stories import Stories


@pytest.fixture
def city(tmp_path):
    """An empty city with pixels of 5 cm. A square of 100 pixels is 25 square meters."""
    (tmp_path / "data").mkdir()
    return City(tmp_path, "Test", "", "", "EPSG:26986", 0, 0, 0.05, ())


def make_part(outline, stories=None, material=Material.WOOD, traced_as=(0, 0)):
    return BuildingPart(material, outline, traced_as, stories and Stories.parse(stories))


def write_data(city, name, rows):
    (city.data / name).write_text(json.dumps(rows))


def guess(city, parts):
    assemble._guess_missing_stories(city, parts, assemble._group_and_find_neighbors(parts))


def test_a_tower_is_cut_out_of_its_building(city):
    church = make_part(box(0, 0, 400, 200), "1", Material.BRICK)
    corners = [[0, 0], [100, 0], [100, 100], [0, 100]]
    tower = {"name": "x", "material": "wood", "wall_ft": 50, "spire_ft": 100, "corners": corners}
    write_data(city, "towers.json", [tower])

    parts = [church]
    assert assemble._add_towers(city, parts, PartFinder(parts)) == set()
    assert church.outline.area == 400 * 200 - 100 * 100
    assert len(parts) == 2
    spire = parts[1]
    assert spire.outline.area == 100 * 100
    assert spire.material == Material.WOOD
    assert (spire.height_m, spire.spire_m) == (15.24, 30.48)
    assert spire.stories == church.stories


def test_a_part_that_a_tower_covers_is_removed(city):
    parts = [make_part(box(0, 0, 100, 100), "1")]
    corners = [[0, 0], [100, 0], [100, 101], [0, 101]]
    write_data(
        city, "towers.json", [{"name": "x", "material": "brick", "wall_ft": 9, "corners": corners}]
    )
    assert assemble._add_towers(city, parts, PartFinder(parts)) == {0}


def test_a_missing_number_comes_from_the_longest_shared_wall(city):
    parts = [
        make_part(box(0, 0, 200, 200)),
        make_part(box(200, 0, 400, 50), "4"),
        make_part(box(200, 50, 400, 200), "2.5"),
    ]
    guess(city, parts)
    assert str(parts[0].stories) == "2.5"
    assert parts[0].source == Source.GUESS
    assert len({part.group for part in parts}) == 1


def test_small_parts_and_other_materials_do_not_copy_a_neighbor(city):
    parts = [
        make_part(box(0, 0, 200, 200), "3"),
        make_part(box(200, 0, 240, 100)),  # 10 square meters
        make_part(box(0, 200, 200, 400), material=Material.BRICK),
    ]
    guess(city, parts)
    assert [str(part.stories) for part in parts] == ["3", "1", "1"]


def test_only_one_copy_stays_of_a_building_traced_in_two_windows():
    parts = [
        make_part(box(0, 0, 200, 200), traced_as=(1, 0)),
        make_part(box(0, 0, 120, 200), traced_as=(2, 0)),
        make_part(box(200, 0, 300, 200), traced_as=(2, 1)),
    ]
    assert assemble._without_duplicates(parts) == [parts[0], parts[2]]


def test_letter_holes_are_filled_but_courtyards_stay():
    letter = box(20, 20, 50, 50)
    courtyard = box(100, 100, 200, 200)
    shed_yard = box(20, 200, 50, 230)
    holes = [list(hole.exterior.coords) for hole in (letter, courtyard, shed_yard)]
    house = make_part(Polygon(box(0, 0, 300, 300).exterior.coords, holes))
    assemble._fill_letter_holes([house, make_part(shed_yard)])
    assert len(house.outline.interiors) == 2
    assert house.outline.area == 300 * 300 - courtyard.area - shed_yard.area


def test_corrections_by_position(city):
    fixes = [
        {"fix": "remove", "x": 50, "y": 50},
        {"fix": "set_wood", "x": 250, "y": 50},
        {"fix": "set_one_story", "x": 250, "y": 50},
        {"fix": "set_fireproof", "x": 450, "y": 50},
    ]
    write_data(city, "fixes.json", fixes)
    parts = [
        make_part(box(0, 0, 100, 100), "2"),
        make_part(box(200, 0, 300, 100), "3", Material.FIREPROOF),
        make_part(box(400, 0, 500, 100), "4"),
    ]
    assert assemble._apply_fixes(city, parts, PartFinder(parts)) == {0}
    assert parts[1].material == Material.WOOD
    assert parts[1].stories == Stories(1)
    assert parts[2].material == Material.FIREPROOF


def test_written_heights_win_over_story_counts(city):
    notes = [
        {"x": 50, "y": 50, "wall_ft": 30},
        {"x": 250, "y": 50, "stories": "1", "as_tall_as": "2"},
    ]
    write_data(city, "height_notes.json", notes)
    parts = [make_part(box(0, 0, 100, 100), "1"), make_part(box(200, 0, 300, 100), "1")]
    assemble._apply_height_notes(city, parts, PartFinder(parts))
    assert parts[0].height_m == 9.14
    assert parts[1].height_m == Stories(2).height_m(Material.WOOD)
    assert parts[1].stories == Stories(1)
    assert {part.source for part in parts} == {Source.MAP_NOTE}


def test_fire_alarm_boxes_are_left_out_and_their_holes_closed(city):
    circle = Point(200, 200).buffer(42)
    store = make_part(box(0, 0, 400, 400).difference(circle), material=Material.BRICK)
    halves = [
        make_part(circle.intersection(side), material=Material.BRICK)
        for side in (box(0, 0, 210, 400), box(210, 0, 400, 400))
    ]
    shed = make_part(box(500, 0, 580, 80), material=Material.BRICK)
    gas_holder = make_part(Point(800, 200).buffer(90), material=Material.BRICK)
    kept = assemble._without_alarm_boxes(city, [store, *halves, shed, gas_holder])
    assert kept == [store, shed, gas_holder]
    assert store.outline.area == 400 * 400
