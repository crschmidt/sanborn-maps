"""Telling the number at the front of a building from the one at its rear."""

import pytest
import shapely
from shapely.geometry import box

from buildings.fronts import are_front_and_rear, choose_front

PIXEL_M = 0.05
HOUSE = box(4000, 4000, 4200, 4400)  # 10 by 20 meters
FRONT, REAR = (4040, 4360), (4040, 4040)


@pytest.fixture
def rows():
    """Two rows of houses back to back, 6 meters apart, with a street on both far sides."""
    row = box(0, 4000, 8000, 4400)
    other_row = box(0, 3480, 8000, 3880)
    ends = [box(0, 3880, 200, 4000), box(7800, 3880, 8000, 4000)]
    return shapely.STRtree([row, other_row, *ends])


def test_only_numbers_at_both_ends_are_front_and_rear():
    assert are_front_and_rear(FRONT, REAR, HOUSE, PIXEL_M)
    assert not are_front_and_rear(FRONT, (4060, 4350), HOUSE, PIXEL_M)  # the same number twice
    assert not are_front_and_rear(FRONT, (4100, 4200), HOUSE, PIXEL_M)  # in the middle


def test_the_number_on_the_street_is_the_front(rows):
    assert choose_front([("3", FRONT), ("4", REAR)], rows, PIXEL_M) == "3"
    assert choose_front([("3", REAR), ("4", FRONT)], rows, PIXEL_M) == "4"


def test_with_a_street_on_both_sides_a_low_wing_is_the_rear():
    alone = shapely.STRtree([HOUSE])
    assert choose_front([("3", FRONT), ("4", REAR)], alone, PIXEL_M) == "3"
    assert choose_front([("1B", FRONT), ("4B", REAR)], alone, PIXEL_M) == "4B"
