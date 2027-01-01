"""Part of step 2: make small boxes inside a building, and iron fronts on it, part of it.

Elevators, hatches, skylights, vaults and boilers are drawn as small boxes. Traced on their own
they would stand in the model as tiny buildings of one story, and leave holes in the real ones.

An iron front is a gray strip along the edge of a building. Its name is often lettered along it, as
in "IRON CLAD", and that lettering can pass for a wall between the two.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon

from .shapes import largest_polygon

WALL_REACH_PX = 7  # outlines this close together share a wall
MIN_SURROUNDED = 0.6  # share of a box's outline that lies along one building
MIN_FRONT_SHARED = 0.35  # a strip's share is nearly a half if its whole back is on a building
CHECK_EVERY_PX = 4


def _shared_with(outline: Polygon, others: np.ndarray) -> np.ndarray:
    """The share of an outline that lies along each of the other shapes."""
    edge = outline.exterior
    steps = np.linspace(0, 1, max(int(edge.length / CHECK_EVERY_PX), 12), endpoint=False)
    points = shapely.line_interpolate_point(edge, steps, normalized=True)
    return np.array([shapely.dwithin(points, other, WALL_REACH_PX).mean() for other in others])


def absorb_boxes(
    outlines: Sequence[Polygon],
    max_area: float,
    is_iron: Sequence[bool] = (),
    max_front_width: float = 0,
) -> list[Polygon | None]:
    """Join every shape smaller than `max_area` to the larger one that surrounds most of it.

    Iron shapes no wider than `max_front_width` also join the larger shape that they lie along.
    Returns the new outlines in the same order, with None for each shape that was joined to another.
    """
    shapes = np.array(outlines, object)
    area = shapely.area(shapes)
    min_shared = np.where(area < max_area, MIN_SURROUNDED, np.inf)
    for index in np.flatnonzero(is_iron):
        if shapes[index].buffer(-max_front_width / 2).is_empty:
            min_shared[index] = MIN_FRONT_SHARED
    tree = STRtree(shapes)
    gone = np.zeros(len(shapes), bool)
    for box in np.argsort(area, kind="stable"):
        if min_shared[box] == np.inf:
            continue
        near = tree.query(shapes[box], predicate="dwithin", distance=WALL_REACH_PX)
        near = np.sort(near[(area[near] > area[box]) & ~gone[near]])
        if not len(near):
            continue
        shared = _shared_with(shapes[box], shapes[near])
        if shared.max() < min_shared[box]:
            continue
        around = near[shared.argmax()]
        # Growing both first closes the gap that the wall between them leaves.
        grown = shapely.union(
            shapes[box].buffer(WALL_REACH_PX, join_style="mitre"),
            shapes[around].buffer(WALL_REACH_PX, join_style="mitre"),
        )
        joined = shapely.union(grown.buffer(-WALL_REACH_PX, join_style="mitre"), shapes[around])
        # It must not grow over a neighbor.
        others = [other for other in near if other != around]
        if others:
            joined = joined.difference(shapely.union_all(shapes[others]))
        shapes[around] = largest_polygon(joined)
        gone[box] = True
    return [None if gone[index] else shape for index, shape in enumerate(shapes)]
