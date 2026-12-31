"""Tracing a small drawing made in the colors of the map."""

import cv2
import numpy as np
from shapely.geometry import box

from sanborn.materials import Material
from sanborn.trace import trace_image

PAPER = (240, 232, 214)
YELLOW = (244, 214, 96)
PINK = (236, 160, 166)
INK = (50, 45, 42)


def everything_is_ours(patches, count):
    return np.arange(count + 1) > 0


def test_a_house_beside_a_brick_shop_with_a_wall_through_it():
    image = np.full((500, 700, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 350), YELLOW, -1)
    cv2.rectangle(image, (300, 100), (560, 350), PINK, -1)
    for left, right in [(100, 300), (300, 430), (430, 560)]:
        cv2.rectangle(image, (left, 100), (right, 350), INK, 4)

    parts = trace_image(image, everything_is_ours)
    parts.sort(key=lambda part: part.outline.bounds)
    assert [part.material for part in parts] == [Material.WOOD, Material.BRICK, Material.BRICK]
    drawn = [box(100, 100, 300, 350), box(300, 100, 430, 350), box(430, 100, 560, 350)]
    for part, expected in zip(parts, drawn):
        assert part.outline.symmetric_difference(expected).area < 0.06 * expected.area


def test_blank_paper_has_no_buildings():
    assert trace_image(np.full((300, 300, 3), PAPER, np.uint8), everything_is_ours) == []
