"""Taking small kinks out of straight walls, without losing real details."""

import shapely
from shapely.geometry import Polygon, box

from buildings.kinks import remove_kinks

NOTCH = [(50, 0), (55, 7), (60, 0)]


def room(extra_points):
    """A room of 120 by 80 with something extra along its first wall."""
    return Polygon([(0, 0), *extra_points, (120, 0), (120, 80), (0, 80)])


def test_a_small_notch_is_removed():
    (outline,), count = remove_kinks([room(NOTCH)])
    assert count == 1
    assert outline.symmetric_difference(box(0, 0, 120, 80)).area < 0.01


def test_a_shared_wall_stays_shared():
    above = Polygon([(0, 0), *NOTCH, (120, 0), (120, -60), (0, -60)])
    outlines, count = remove_kinks([room(NOTCH), above])
    assert count == 1
    assert outlines[0].intersection(outlines[1]).area == 0
    assert shapely.union_all(outlines).equals(box(0, -60, 120, 80))


def test_bays_and_shallow_fronts_stay():
    bay = room([(40, 0), (46, -16), (70, -16), (76, 0)])
    shallow = room([(40, 0), (43, -8), (73, -8), (76, 0)])
    step = Polygon([(0, 0), (60, 0), (60, 8), (120, 8), (120, 80), (0, 80)])
    outlines, count = remove_kinks([bay, shallow.buffer(0), step])
    assert count == 0
    assert outlines[0].equals(bay)


def test_a_kink_beside_a_corner_is_removed():
    # A house in Boston, with its left wall kinked just above the corner
    corners = [(9, 24), (13, 121), (7, 132), (11, 138), (7, 158), (28, 164), (34, 178)]
    house = Polygon([*corners, (67, 178), (77, 159), (132, 158), (128, 24)])
    (outline,), count = remove_kinks([house])
    assert count == 1
    points = list(outline.exterior.coords)[:-1]
    assert len(points) == len(house.exterior.coords) - 1 - 2
    assert outline.area > 0.98 * house.area
    assert outline.bounds[0] > 8.9  # nothing sticks out past the wall


def test_the_corner_of_a_bay_stays():
    jog = Polygon([(0, 0), (70, 0), (80, -6), (86, 7), (100, 8), (100, 80), (0, 80)])
    _, count = remove_kinks([jog])
    assert count == 0


def test_a_kink_against_another_building_is_left_alone():
    _, count = remove_kinks([room(NOTCH), box(52, -3, 58, 3)])
    assert count == 0
