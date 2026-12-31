import numpy as np
import pytest

from georeference.bend import Bend
from georeference.fit import fit_placements
from georeference.ground import Grid, Placement
from georeference.matches import Match, distance, find_shift, read_matches, save_matches
from georeference.search import PIXEL, search
from georeference.sheets import SHRUNK, Sheet

SCALE = 0.05
MIDDLE = np.array([2900, 4200])


def scan_points(count=40):
    return np.random.default_rng(0).uniform([500, 500], [5300, 7900], (count, 2))


def building_matches(sheet, scan, ground):
    return [Match("building", sheet, here, there) for here, there in zip(scan, ground)]


def test_the_middle_of_a_turned_sheet_stays_in_place():
    placement = Placement.from_middle(np.array([1000, 2000]), 30, SCALE, MIDDLE)
    assert placement.to_ground(MIDDLE) == pytest.approx([1000, 2000])
    assert placement.turn == pytest.approx(30)
    assert placement.scale == pytest.approx(SCALE)


def test_a_sheet_that_is_not_turned_has_north_at_the_top():
    placement = Placement.from_middle(np.array([0, 0]), 0, SCALE, MIDDLE)
    northwest = placement.to_ground(np.array([0, 0]))
    assert northwest[0] < 0 < northwest[1]


def test_two_points_are_enough_to_place_a_sheet():
    placement = Placement.from_middle(np.array([1000, 2000]), 200, SCALE, MIDDLE)
    points = scan_points(2)
    found = Placement.from_points(points, placement.to_ground(points))
    assert found.matrix == pytest.approx(placement.matrix)
    assert found.to_scan(found.to_ground(points)) == pytest.approx(points)


def test_lay_on_puts_a_mark_where_to_ground_says():
    placement = Placement.from_middle(np.array([1000, 2000]), 75, SCALE, np.array([200, 200]))
    image = np.zeros((100, 100), np.float32)
    image[20:23, 70:73] = 1
    grid = Grid.covering(
        placement.to_ground(np.array([[0, 0], [400, 0], [400, 400], [0, 400]])), 0.2
    )
    laid = placement.lay_on(image, 4, grid)
    rows, columns = np.nonzero(laid > 0.5)
    middle = grid.to_ground(np.array([columns.mean(), rows.mean()]))
    assert middle == pytest.approx(placement.to_ground(np.array([285.5, 85.5])), abs=0.1)


def test_find_shift_finds_a_moved_picture():
    area = np.random.default_rng(0).random((140, 140)).astype(np.float32)
    # The template sits 5 pixels right and 3 up from the middle of the area.
    assert find_shift(area[17:117, 25:125], area, 20, 0.5) == pytest.approx([5, -3], abs=0.1)


def test_find_shift_refuses_a_repeating_pattern():
    stripes = np.tile(np.sin(np.arange(140) / 2), (140, 1)).astype(np.float32)
    assert find_shift(stripes[20:120, 20:120], stripes, 20, 0.5) is None


def test_search_finds_a_turned_sheet():
    paint = np.zeros((700, 500), np.uint8)
    for left, top, width, height in ((60, 80, 90, 50), (300, 120, 40, 200), (120, 500, 200, 60)):
        paint[top : top + height, left : left + width] = 255
    sheet = Sheet("1", (500 * SHRUNK, 700 * SHRUNK), paint, paint, np.full_like(paint, 255))
    there = Placement.from_middle(np.array([1012, 1991]), 40, SCALE, sheet.middle)
    grid = Grid.covering(np.array([[850, 1850], [1150, 2150]]), PIXEL)
    target = there.lay_on(paint, SHRUNK, grid).astype(np.float32) / 255
    best = search(sheet, SCALE, target, grid, np.arange(0, 360, 5.0))[0]
    assert best.turn == 40
    assert best.middle == pytest.approx([1012, 1991], abs=1)


def test_fit_recovers_a_placement_despite_a_wrong_match():
    truth = Placement.from_middle(np.array([1000, 2000]), 30, SCALE, MIDDLE)
    start = Placement.from_middle(np.array([1004, 1997]), 31, SCALE, MIDDLE)
    points = scan_points()
    ground = truth.to_ground(points)
    ground[0] += [6, 0]
    found = fit_placements({"1": start}, building_matches("1", points, ground))["1"]
    assert found.to_ground(points) == pytest.approx(truth.to_ground(points), abs=0.1)


def test_a_neighbor_holds_a_sheet_that_has_no_buildings():
    truth = {
        "1": Placement.from_middle(np.array([1000, 2000]), 0, SCALE, MIDDLE),
        "2": Placement.from_middle(np.array([1200, 2000]), 90, SCALE, MIDDLE),
    }
    start = truth | {"2": Placement.from_middle(np.array([1203, 2001]), 91, SCALE, MIDDLE)}
    points = scan_points()
    ground = truth["1"].to_ground(points)
    matches = building_matches("1", points, ground)
    matches += [
        Match("neighbor", "1", here, neighbor="2", neighbor_scan=truth["2"].to_scan(there))
        for here, there in zip(points, ground)
    ]
    found = fit_placements(start, matches)["2"]
    assert found.to_ground(points) == pytest.approx(truth["2"].to_ground(points), abs=0.1)


def slanted_sheet():
    placement = Placement.from_middle(np.array([1000, 2000]), 0, SCALE, MIDDLE)
    points = scan_points(80)
    ground = placement.to_ground(points)
    ground[:, 0] += (ground[:, 1] - 2000) * 0.02
    return placement, points, ground


def test_bend_straightens_a_slanted_sheet():
    placement, points, ground = slanted_sheet()
    matches = building_matches("1", points, ground)
    # Fit most of the sheet, and test on the rest.
    positions = Bend({"1": placement}, matches[10:]).positions()
    straight = np.mean([distance(match, {"1": placement}) for match in matches[:10]])
    bent = np.mean([distance(match, positions) for match in matches[:10]])
    assert bent < straight / 4


def test_bend_drops_a_wrong_match():
    placement, points, ground = slanted_sheet()
    ground[5] += [0, 6]
    kept = Bend({"1": placement}, building_matches("1", points, ground)).matches
    assert len(kept) == len(points) - 1


def test_a_bent_sheet_can_go_both_ways():
    placement, points, ground = slanted_sheet()
    position = Bend({"1": placement}, building_matches("1", points, ground)).positions()["1"]
    assert position.to_scan(position.to_ground(points)) == pytest.approx(points, abs=0.1)


def test_matches_survive_saving(tmp_path):
    matches = [
        Match("building", "1", np.array([10.5, 20]), np.array([230000.25, 900000.5])),
        Match("neighbor", "1", np.array([1, 2]), neighbor="2", neighbor_scan=np.array([3, 4])),
    ]
    save_matches(tmp_path / "matches.csv", matches)
    building, neighbor = read_matches(tmp_path / "matches.csv")
    assert building.ground == pytest.approx([230000.25, 900000.5])
    assert building.neighbor is None
    assert neighbor.ground is None
    assert (neighbor.neighbor, *neighbor.neighbor_scan) == ("2", 3, 4)
