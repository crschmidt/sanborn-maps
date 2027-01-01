"""Copies of one box are joined. Other boxes never are."""

import pytest
from shapely.geometry import box as rectangle

from alarms.__main__ import settle_numbers
from alarms.boxes import Copy, flag_conflicts, join_copies
from alarms.circles import Circle
from alarms.numbers import as_number, vote
from alarms.search import Sighting

# Two sheets that meet at 100 meters east.
OUTLINES = {"4-34": rectangle(0, 0, 100, 100), "4-48": rectangle(100, 0, 200, 100)}


def copy(number, sheet, east, north=50.0, town=None):
    sighting = Sighting("4", "0034", Circle(east, north, 42, 1, 12, 1, 25, 0))
    on_map = OUTLINES[sheet].bounds[0] <= east <= OUTLINES[sheet].bounds[2]
    return Copy(sighting, sheet, (east, north), 2.1, number, 0.9, on_map, town=town)


def test_copies_on_two_sheets_are_one_box():
    (box,) = join_copies([copy("153", "4-34", 97), copy("153", "4-48", 102)], OUTLINES)
    assert [c.sheet for c in box.copies] == ["4-34", "4-48"]
    assert box.position == (97, 50)  # the one farther from its own sheet's edge


def test_a_copy_that_the_map_shows_gives_the_position():
    (box,) = join_copies([copy("153", "4-34", 120), copy("153", "4-48", 101)], OUTLINES)
    assert box.copies[0].sheet == "4-48"


def test_different_numbers_stay_apart_and_are_flagged():
    boxes = join_copies([copy("153", "4-34", 98), copy("158", "4-48", 101)], OUTLINES)
    assert len(boxes) == 2
    assert all("3 m away" in box.conflict for box in flag_conflicts(boxes))


def test_neighbors_on_one_sheet_are_not_flagged():
    boxes = join_copies([copy("735", "4-34", 50), copy("741", "4-34", 60)], OUTLINES)
    assert [box.conflict for box in flag_conflicts(boxes)] == [None, None]


def test_a_number_repeated_far_away_is_flagged():
    boxes = join_copies([copy("153", "4-34", 10), copy("153", "4-48", 190)], OUTLINES)
    assert len(boxes) == 2
    assert all("180 m away" in box.conflict for box in flag_conflicts(boxes))


def test_copies_far_apart_are_joined_but_noted():
    (box,) = flag_conflicts(
        join_copies([copy("153", "4-34", 80), copy("153", "4-48", 125)], OUTLINES)
    )
    assert "45 m apart" in box.conflict


def test_another_town_has_numbers_of_its_own():
    copies = [copy("15", "4-34", 80), copy("15", "4-48", 125, town="Brookline")]
    boxes = flag_conflicts(join_copies(copies, OUTLINES))
    assert [box.conflict for box in boxes] == [None, None]


def test_two_boxes_on_one_sheet_are_never_joined():
    boxes = join_copies([copy("153", "4-34", 50), copy("153", "4-34", 60)], OUTLINES)
    assert len(boxes) == 2


def test_unread_boxes_are_never_joined():
    assert len(join_copies([copy(None, "4-34", 99), copy(None, "4-48", 101)], OUTLINES)) == 2


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("153", "153"),
        ("9.", "9"),
        ("l53", "153"),
        ("7 2 4", "724"),
        ("E. FIRST", None),
        ("", None),
        ("-", None),
        ("15312", None),
        ("053", None),
    ],
)
def test_only_short_numbers_are_numbers(text, number):
    assert as_number(text) == number


def test_the_commonest_reading_wins():
    assert vote(["153", "153", "158"], 4) == ("153", 0.5)
    assert vote([], 4) == (None, 0.0)


def test_the_eye_has_the_last_word():
    machine = {"a": ("153", 0.4), "b": ("16", 0.1), "c": ("88", 0.9)}
    numbers = settle_numbers(machine, {"a": 153, "b": 41, "c": None})
    assert numbers["a"] == ("153", 1.0, "eye and machine")
    assert numbers["b"] == ("41", 0.9, "eye")
    assert numbers["c"][0] is None
