"""Tracing a small drawing made in the colors of the map."""

import cv2
import numpy as np
from shapely.geometry import box

from buildings.colors import ColorLimits
from buildings.materials import Material
from buildings.trace import trace_image

PAPER = (240, 232, 214)
YELLOW = (244, 214, 96)
PINK = (236, 160, 166)
INK = (50, 45, 42)
# Colors from the Somerville atlas
DARK_GREEN = (102, 143, 103)
PALE_PINK = (222, 180, 188)
# From the Eau Claire atlas
TEAL = (168, 192, 185)
PALE_INK = (150, 145, 142)
# From the Boston atlas
PALE_BLUE = (199, 212, 211)
TAN = (211, 196, 162)
PALE_YELLOW = (235, 220, 160)
PALE_GREEN = (190, 214, 184)
GRAY = (192, 190, 185)
SHADED_PAPER = (199, 195, 184)
WITH_IRON = ColorLimits(max_iron_brightness=207)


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


def test_pale_blue_needs_its_citys_settings():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), PALE_BLUE, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    assert trace_image(image, everything_is_ours) == []
    (house,) = trace_image(image, everything_is_ours, limits=ColorLimits(min_cool=9))
    assert house.material == Material.STONE


def test_pale_pink_needs_its_citys_settings():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), PALE_PINK, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    limits = ColorLimits(min_saturation=0.14, min_pink=28)
    (shop,) = trace_image(image, everything_is_ours, limits=limits)
    assert shop.material == Material.BRICK
    assert Material.BRICK not in [p.material for p in trace_image(image, everything_is_ours)]


def test_brick_veneer_is_one_part_in_a_city_that_joins_unwalled_parts():
    """Eau Claire's atlas draws veneer as a pink rim, with no line where the yellow starts."""
    image = np.full((500, 500, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (400, 380), PINK, -1)
    cv2.rectangle(image, (160, 160), (340, 320), YELLOW, -1)
    cv2.rectangle(image, (100, 100), (400, 380), INK, 4)

    assert len(trace_image(image, everything_is_ours)) == 2
    (building,) = trace_image(image, everything_is_ours, join_unwalled=True)
    drawn = box(100, 100, 400, 380)
    assert building.outline.symmetric_difference(drawn).area < 0.06 * drawn.area


def test_joining_unwalled_parts_keeps_walls():
    image = np.full((500, 700, 3), PAPER, np.uint8)
    for left, right in [(100, 300), (300, 560)]:
        cv2.rectangle(image, (left, 100), (right, 350), YELLOW, -1)
        cv2.rectangle(image, (left, 100), (right, 350), INK, 4)
    assert len(trace_image(image, everything_is_ours, join_unwalled=True)) == 2


def test_a_bluish_green_needs_its_citys_setting():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), TEAL, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    (shop,) = trace_image(image, everything_is_ours)
    assert shop.material == Material.STONE
    (shop,) = trace_image(image, everything_is_ours, limits=ColorLimits(min_green_over_blue=3))
    assert shop.material == Material.SPECIAL


def test_pale_ink_needs_its_citys_setting():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (80, 100), (320, 250), YELLOW, -1)
    cv2.rectangle(image, (80, 100), (320, 250), INK, 4)
    cv2.line(image, (200, 100), (200, 250), PALE_INK, 4)

    assert len(trace_image(image, everything_is_ours)) == 1
    assert len(trace_image(image, everything_is_ours, limits=ColorLimits(pale_ink=32))) == 2


def test_a_dull_yellow_is_tan_where_its_city_says_so():
    limits = ColorLimits(max_tan_saturation=0.27)
    for color, material in ((TAN, Material.FIREPROOF), (PALE_YELLOW, Material.WOOD)):
        image = np.full((400, 400, 3), PAPER, np.uint8)
        cv2.rectangle(image, (100, 100), (300, 250), color, -1)
        cv2.rectangle(image, (100, 100), (300, 250), INK, 4)
        (part,) = trace_image(image, everything_is_ours, limits=limits)
        assert part.material == material


def test_green_inside_a_pink_rim_is_brick_in_a_crowded_city():
    image = np.full((500, 500, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (400, 400), PINK, -1)
    cv2.rectangle(image, (140, 140), (360, 360), PALE_GREEN, -1)
    cv2.rectangle(image, (100, 100), (400, 400), INK, 4)
    for crowded, material in ((True, Material.BRICK), (False, Material.SPECIAL)):
        (part,) = trace_image(image, everything_is_ours, join_unwalled=True, crowded=crowded)
        assert part.material == material


def test_gray_is_iron_where_its_city_says_so():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), GRAY, -1)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)

    assert trace_image(image, everything_is_ours) == []
    (shed,) = trace_image(image, everything_is_ours, limits=WITH_IRON)
    assert shed.material == Material.IRON
    drawn = box(100, 100, 300, 250)
    assert shed.outline.symmetric_difference(drawn).area < 0.07 * drawn.area


def test_shaded_paper_and_pale_water_are_not_iron():
    for color in (SHADED_PAPER, PALE_BLUE):
        image = np.full((400, 400, 3), PAPER, np.uint8)
        cv2.rectangle(image, (100, 100), (300, 250), color, -1)
        cv2.rectangle(image, (100, 100), (300, 250), INK, 4)
        assert trace_image(image, everything_is_ours, limits=WITH_IRON) == []


def test_a_gray_edge_is_part_of_its_building():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (300, 300), YELLOW, -1)
    cv2.rectangle(image, (100, 280), (300, 300), GRAY, -1)
    cv2.rectangle(image, (100, 100), (300, 300), INK, 4)

    (shed,) = trace_image(image, everything_is_ours, limits=WITH_IRON, join_unwalled=True)
    assert shed.material == Material.WOOD
    drawn = box(100, 100, 300, 300)
    assert shed.outline.symmetric_difference(drawn).area < 0.06 * drawn.area


def test_gray_that_is_a_little_too_yellow_counts_only_beside_surer_gray():
    faded = (203, 199, 189)
    for left_color, count in ((GRAY, 1), (faded, 0)):
        image = np.full((400, 500, 3), PAPER, np.uint8)
        cv2.rectangle(image, (100, 100), (400, 250), faded, -1)
        cv2.rectangle(image, (100, 100), (280, 250), left_color, -1)
        cv2.rectangle(image, (100, 100), (400, 250), INK, 4)
        found = trace_image(image, everything_is_ours, limits=WITH_IRON)
        assert len(found) == count
        if found:
            drawn = box(100, 100, 400, 250)
            assert found[0].outline.symmetric_difference(drawn).area < 0.07 * drawn.area


def test_the_uneven_gray_of_a_rubber_stamp_is_not_iron():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    image[100:250, 100:300] = (185, 181, 175)
    rows, columns = np.mgrid[100:250, 100:300]
    image[100:250, 100:300] -= (28 * ((rows // 20 + columns // 20) % 2))[..., None].astype(np.uint8)
    cv2.rectangle(image, (100, 100), (300, 250), INK, 4)
    assert trace_image(image, everything_is_ours, limits=WITH_IRON) == []


def test_tan_may_fade_within_a_building_but_stained_paper_is_no_building():
    faded, stain = (216, 204, 185), (228, 218, 200)
    limits = ColorLimits(min_saturation=0.11, max_tan_saturation=0.27, min_faded_tan=15)
    drawn = box(100, 100, 400, 250)
    for right_color, whole in ((faded, True), (stain, False)):
        image = np.full((400, 500, 3), PAPER, np.uint8)
        cv2.rectangle(image, (100, 100), (400, 250), right_color, -1)
        cv2.rectangle(image, (100, 100), (200, 250), TAN, -1)
        cv2.rectangle(image, (100, 100), (400, 250), INK, 4)
        (part,) = trace_image(image, everything_is_ours, limits=limits)
        assert part.material == Material.FIREPROOF
        assert (part.outline.symmetric_difference(drawn).area < 0.07 * drawn.area) == whole


def test_olive_is_special_only_when_the_city_says_so():
    image = np.full((400, 500, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (400, 250), (203, 206, 148), -1)
    cv2.rectangle(image, (100, 100), (400, 250), INK, 4)
    for min_olive, expected in ((None, Material.WOOD), (-1, Material.SPECIAL)):
        limits = ColorLimits(min_saturation=0.11, min_cool=9, min_olive=min_olive)
        (part,) = trace_image(image, everything_is_ours, limits=limits)
        assert part.material == expected


def test_a_green_room_with_a_pink_rim_is_one_brick_building_in_a_crowded_city():
    image = np.full((400, 500, 3), PAPER, np.uint8)
    cv2.rectangle(image, (100, 100), (400, 300), PINK, -1)
    cv2.rectangle(image, (130, 130), (370, 270), (172, 190, 147), -1)
    cv2.rectangle(image, (130, 130), (370, 270), (140, 130, 115), 6)  # where the paints overlap
    cv2.rectangle(image, (100, 100), (400, 300), INK, 4)
    limits = ColorLimits(min_saturation=0.11, min_pink=20, min_cool=9)
    (part,) = trace_image(
        image, everything_is_ours, limits=limits, join_unwalled=True, crowded=True
    )
    assert part.material == Material.BRICK
    assert part.outline.symmetric_difference(box(100, 100, 400, 300)).area < 3000
