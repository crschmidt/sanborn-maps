"""Tracing a small drawing made in the colors of the map."""

import cv2
import numpy as np
from shapely.geometry import box

from sanborn.colors import ColorLimits
from sanborn.materials import Material
from sanborn.trace import trace_image

PAPER = (240, 232, 214)
YELLOW = (244, 214, 96)
PINK = (236, 160, 166)
INK = (50, 45, 42)
# Colors from the Somerville atlas
DARK_GREEN = (102, 143, 103)
PALE_PINK = (222, 180, 188)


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


def test_a_green_as_dark_as_ink_needs_its_citys_setting():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), DARK_GREEN, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    assert trace_image(image, everything_is_ours) == []
    (shop,) = trace_image(image, everything_is_ours, limits=ColorLimits(green_lift=25))
    assert shop.material == Material.SPECIAL
    drawn = box(100, 100, 300, 250)
    assert shop.outline.symmetric_difference(drawn).area < 0.07 * drawn.area


def test_pale_pink_needs_its_citys_settings():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), PALE_PINK, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    limits = ColorLimits(min_saturation=0.14, min_pink=28)
    (shop,) = trace_image(image, everything_is_ours, limits=limits)
    assert shop.material == Material.BRICK
    assert Material.BRICK not in [p.material for p in trace_image(image, everything_is_ours)]


def test_brick_veneered_frame_stays_one_part():
    """A pink veneer rim around a yellow frame core with no ink wall between them is one part."""
    image = np.full((500, 500, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (400, 380), PINK, -1)
    cv2.rectangle(image, (135, 135), (365, 345), YELLOW, -1)
    cv2.rectangle(image, (100, 100), (400, 380), INK, 4)

    (building,) = trace_image(image, everything_is_ours)
    assert building.material == Material.WOOD
    drawn = box(100, 100, 400, 380)
    assert building.outline.symmetric_difference(drawn).area < 0.06 * drawn.area
