"""Heights in feet: finding the digits, and deciding which readings to use."""

import cv2
import numpy as np
import pytest
import torch
from shapely.geometry import box

from buildings import assemble, feet
from buildings.assemble import PartFinder
from buildings.buildings import BuildingPart, Source
from buildings.city import Box, City
from buildings.feet import FeetMark
from buildings.materials import Material
from buildings.reader import Readings, model_for
from buildings.stories import Stories

HOUSE = box(20, 20, 220, 180)
WINDOW = Box(-50, -50, 290, 250)


@pytest.fixture
def picture(monkeypatch):
    """A pink house. This is all of the map."""
    image = np.full((200, 240, 3), 245, np.uint8)
    cv2.rectangle(image, (20, 20), (220, 180), (222, 170, 180), -1)

    def read_map(self, area):
        padded = cv2.copyMakeBorder(image, *[200] * 4, cv2.BORDER_CONSTANT, value=(245,) * 3)
        return padded[area.top + 200 : area.bottom + 200, area.left + 200 : area.right + 200]

    monkeypatch.setattr(City, "read_map", read_map)
    return image


@pytest.fixture
def city(tmp_path):
    return City(tmp_path, "Test", "", "", "EPSG:26986", 0, 0, 0.05, ())


def write_height(image):
    """Write 47' so that the middle of its two digits is about (100, 100)."""
    for digit, x in (("4", 84), ("7", 102)):
        cv2.putText(image, digit, (x, 109), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    cv2.line(image, (122, 92), (120, 98), (30, 30, 30), 2)


def find(city):
    return list(feet.find_candidates(city, WINDOW, [HOUSE]))


def test_finds_two_digits_level_and_right_way_up(city, picture):
    write_height(picture)
    (found,) = find(city)
    near = np.hypot(*(found.center - (100, 100)).T) < 6
    level = np.abs((found.angle + 180) % 360 - 180) < 12
    assert np.any(near & level)
    assert not np.any(np.abs(found.angle - 180) < 30), "nothing is read upside down"
    assert set(found.part) == {0}
    assert found.crops.shape[1:] == feet.CROP_SHAPE


def test_ink_outside_buildings_is_left_out(city, picture):
    write_height(picture)
    assert not list(feet.find_candidates(city, WINDOW, [box(150, 120, 220, 180)]))


def test_reading_in_bands_changes_nothing(city, picture, monkeypatch):
    write_height(picture)
    (whole,) = find(city)
    monkeypatch.setattr(feet, "BAND_PX", 37)
    (in_bands,) = find(city)

    def rows(found):
        return sorted(zip(*found.center.T.tolist(), found.angle.tolist()))

    assert rows(whole) == rows(in_bands)


def test_the_saved_network_reads_its_labels():
    with np.load(feet.MODEL_FOLDER / "labels.npz") as file:
        some = np.random.default_rng(1).permutation(len(file["feet"]))[:300]
        crops, right = file["crops"][some], file["feet"][some]
    guesses, scores = feet.read_crops(feet.load_network(), crops)
    is_height = right > 0
    assert np.mean((scores > feet.MIN_SCORE) == is_height) > 0.95
    assert np.mean(guesses[is_height] == right[is_height]) > 0.95


def test_swapped_digits_keep_their_answers():
    crops = torch.arange(8).view(-1, 1, 1, 1).expand(-1, 1, *feet.CROP_SHAPE)
    is_height = torch.tensor([1, 0] * 4)
    answers = [is_height, torch.zeros(8).long(), torch.arange(8), torch.arange(8)]
    torch.manual_seed(1)
    mixed, (_, _, tens, units) = feet._swap_digits(crops, answers)
    assert (mixed[:, 0, 0, 0] == tens).all()
    assert (mixed[:, 0, 0, -1] == units).all()
    assert (units != tens).any()
    assert (units == tens)[is_height == 0].all()


def test_keeps_the_best_reading_of_each_label():
    marks = [
        FeetMark((x, 0), height, score)
        for x, height, score in [(0, 24, 0.6), (5, 84, 0.9), (60, 50, 0.7)]
    ]
    assert [mark.feet for mark in feet._best_of_each(marks, 22)] == [84, 50]


def height_of(city, stories, marks, source=Source.NETWORK):
    """What becomes of a building's height and source, given (feet, score) for each label in it."""
    part = BuildingPart(Material.BRICK, box(0, 0, 400, 400), (0, 0), Stories.parse(stories))
    part.source, part.height_m = source, 1.0
    found = [FeetMark((50 + 60 * n, 50), height, score) for n, (height, score) in enumerate(marks)]
    assemble._apply_feet([part], assemble._find_heights(PartFinder([part]), found))
    return part.height_m, part.source


def test_a_clear_height_wins_over_the_number_of_stories(city):
    assert height_of(city, "6B", [(84, 0.95)]) == (25.6, Source.MAP_NOTE)


@pytest.mark.parametrize(
    "marks",
    [
        [(84, 0.6)],  # not clear
        [(24, 0.99)],  # too low for six stories
        [(6, 0.99)],  # RAISED 6'
        [(70, 0.99), (84, 0.99)],  # two that disagree
    ],
)
def test_doubtful_heights_are_left_out(city, marks):
    assert height_of(city, "6B", marks) == (1.0, Source.NETWORK)


def test_a_height_may_be_too_much_for_the_stories_but_not_a_towers(city):
    for source in (Source.NETWORK, Source.GUESS):
        assert height_of(city, "1", [(60, 0.95)], source) == (18.29, Source.MAP_NOTE)
        assert height_of(city, "2B", [(120, 0.95)], source) == (1.0, source)


def test_a_height_helps_to_choose_the_number_of_stories(city, monkeypatch):
    part = BuildingPart(Material.BRICK, box(0, 0, 400, 400), (0, 0))
    classes = model_for(city).classes
    scores = np.zeros((2, len(classes)))
    scores[0, classes.index("1")], scores[1, classes.index("5B")] = 0.9, 0.6
    readings = Readings(np.zeros(2, int), np.zeros(2, int), np.full((2, 2), 300.0), scores)
    monkeypatch.setattr(Readings, "load", lambda city: readings)
    assemble._apply_readings(city, [part], [], {})
    assert str(part.stories) == "1"
    assemble._apply_readings(city, [part], [], {0: FeetMark((50, 50), 62, 0.95)})
    assert str(part.stories) == "5B"


def test_digits_of_a_height_are_no_story_number(city):
    centers = np.array([[100.0, 100.0], [140.0, 100.0]])
    clear, doubtful = FeetMark((105, 100), 48, 0.95), FeetMark((140, 100), 48, 0.5)
    assert assemble._in_heights(city, centers, [clear, doubtful]).tolist() == [True, False]
    assert assemble._in_heights(city, centers, []).tolist() == [False, False]
