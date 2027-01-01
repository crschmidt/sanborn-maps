"""Small boxes inside a building become part of it."""

from shapely.geometry import Polygon, box

from buildings.boxes import absorb_boxes

MAX_AREA = 5600  # 14 square meters


def test_an_elevator_joins_the_building_around_it():
    elevator = box(100, 100, 150, 150)
    building = Polygon(box(0, 0, 400, 400).exterior, [box(97, 97, 153, 153).exterior])
    joined, gone = absorb_boxes([building, elevator], MAX_AREA)
    assert gone is None
    assert not joined.interiors
    assert joined.symmetric_difference(box(0, 0, 400, 400)).area < 50


def test_a_porch_stays_by_itself():
    house, porch = box(0, 0, 400, 400), box(100, 400, 160, 440)  # touches on one side only
    assert absorb_boxes([house, porch], MAX_AREA) == [house, porch]


def test_a_box_never_grows_over_a_neighbor():
    building = box(0, 0, 400, 400).difference(box(100, 340, 160, 400))
    elevator, neighbor = box(103, 343, 157, 400), box(0, 404, 400, 800)
    joined = absorb_boxes([building, elevator, neighbor], MAX_AREA)
    assert joined[1] is None
    assert joined[0].intersection(neighbor).area < 1


def test_a_large_part_is_never_absorbed():
    courtyard_house = box(100, 100, 250, 250)
    block = Polygon(box(0, 0, 400, 400).exterior, [courtyard_house.exterior])
    assert absorb_boxes([block, courtyard_house], MAX_AREA)[1] is courtyard_house
