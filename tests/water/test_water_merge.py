"""Copies of the same thing on neighboring sheets become one."""

import numpy as np
from shapely.geometry import LineString

from water.merge import Hydrant, Main, merge_hydrants, merge_mains


def hydrant(x, y, kind, sheet):
    return Hydrant(np.array([x, y], float), kind, 0.9, 0.9 if kind != "unknown" else 0, sheet)


def main(points, size, sheet, service="ordinary"):
    return Main(LineString(points), size, service if size else None, 0.9, "", 6, 1, sheet)


def test_copies_of_a_hydrant_become_one():
    found = [hydrant(0, 0, "L", "1-1"), hydrant(2, 1, "unknown", "1-2"), hydrant(3, 0, "L", "1-3")]
    [one] = merge_hydrants(found, ["1-2", "1-2", "1-2"])
    assert (one.sheet, one.also_on, one.kind) == ("1-2", ["1-1", "1-3"], "L")
    assert one.sure > 0.99


def test_two_hydrants_on_one_sheet_stay_two():
    found = [hydrant(0, 0, "L", "1-1"), hydrant(4, 0, "L", "1-1"), hydrant(4.5, 0, "L", "1-2")]
    assert len(merge_hydrants(found, ["1-1"] * 3)) == 2


def test_the_shown_sheet_settles_a_type_that_sheets_disagree_on():
    found = [hydrant(0, 0, "L", "1-1"), hydrant(2, 0, "P", "1-2")]
    [one] = merge_hydrants(found, ["1-2", "1-2"])
    assert (one.kind, one.other_kinds) == ("P", ["L"])


def test_hydrants_of_different_types_farther_apart_stay_two():
    found = [hydrant(0, 0, "L", "1-1"), hydrant(7, 0, "P", "1-2")]
    assert len(merge_hydrants(found, ["1-1", "1-2"])) == 2


def test_side_by_side_mains_match_in_order_when_a_sheet_is_off():
    # The second sheet lies 2 m to the side, as far as the two mains are apart.
    found = [main([(0, y), (40, y)], None, "1-1") for y in (0, 2)]
    found += [main([(5, y), (45, y)], None, "1-2") for y in (2, 4)]
    merged = merge_mains(found, ["1-1"] * 4)
    assert sorted(each.line.coords[0][1] for each in merged) == [0, 2]
    assert all(each.also_on == ["1-2"] for each in merged)


def test_sizes_decide_which_mains_match():
    found = [main([(0, 0), (40, 0)], 12, "1-1"), main([(0, 1), (40, 1)], 6, "1-2")]
    assert len(merge_mains(found, ["1-1", "1-2"])) == 2


def test_pieces_on_one_sheet_join_the_whole_on_another():
    found = [main([(0, 0), (20, 0)], None, "1-1"), main([(25, 0), (50, 0)], 8, "1-1")]
    found.append(main([(0, 1), (50, 1)], None, "1-2"))
    [one] = merge_mains(found, ["1-1"] * 3)
    assert one.size == 8
    assert one.line.length == 50


def test_crossing_mains_stay_apart():
    found = [main([(0, 0), (40, 0)], None, "1-1"), main([(20, -20), (20, 20)], None, "1-2")]
    assert len(merge_mains(found, ["1-1", "1-2"])) == 2
