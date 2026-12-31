"""Straightening the jagged edges that tracing gives."""

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from buildings.walls import straighten


def jagged(left, top, right, bottom):
    """A box whose sides wobble by a pixel, as they do in a scan."""
    x, y = np.arange(left, right), np.arange(top, bottom)
    wobble = lambda along: (along // 7) % 2  # noqa: E731
    points = np.vstack(
        [
            np.c_[x, top + wobble(x)],
            np.c_[right + wobble(y), y],
            np.c_[x, bottom + wobble(x)][::-1],
            np.c_[left + wobble(y), y][::-1],
        ]
    )
    return Polygon(points)


def test_a_wobbly_box_becomes_four_walls():
    outline = jagged(0, 0, 200, 120)
    assert len(outline.exterior.coords) > 100
    straight = straighten({1: outline})[1]
    assert len(straight.exterior.coords) == 5  # four corners, and the first one again
    assert straight.symmetric_difference(outline).area < 0.02 * outline.area


def test_neighbors_still_share_their_wall():
    straight = straighten({1: box(0, 0, 100, 80), 2: box(100, 0, 220, 80)})
    assert straight[1].intersection(straight[2]).length > 75
    together = shapely.union_all(list(straight.values()))
    assert together.geom_type == "Polygon"
    assert not together.interiors


def test_a_rounded_corner_becomes_sharp():
    rounded = Polygon([(8, 0), (200, 0), (200, 100), (0, 100), (0, 8)])
    straight = straighten({1: rounded})[1]
    assert len(straight.exterior.coords) == 5
    assert straight.distance(shapely.Point(0, 0)) < 1
