"""Boxes are found by their outline and color, in streets and inside buildings."""

import cv2
import numpy as np

from alarms.circles import find_circles
from alarms.search import cut_out, is_box

PAPER, INK = (235, 230, 220), (35, 30, 30)
YELLOW, PINK, RED = (235, 210, 110), (225, 160, 175), (190, 85, 110)


def blank_sheet():
    return np.full((600, 800, 3), PAPER, np.uint8)


def draw_box(sheet, x, y, fill=RED, thickness=12, text="153"):
    cv2.circle(sheet, (x, y), 42, fill, -1, cv2.LINE_AA)
    cv2.circle(sheet, (x, y), 42, INK, thickness, cv2.LINE_AA)
    cv2.putText(sheet, text, (x - 27, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, INK, 3, cv2.LINE_AA)


def boxes_on(sheet):
    return [circle for circle in find_circles(sheet) if is_box(circle)]


def test_a_box_is_found_once_and_in_its_place():
    sheet = blank_sheet()
    draw_box(sheet, 301, 250)
    (box,) = boxes_on(sheet)
    assert np.hypot(box.x - 301, box.y - 250) < 3
    assert abs(box.radius - 42) < 4


def test_two_boxes_side_by_side_are_both_found():
    sheet = blank_sheet()
    draw_box(sheet, 250, 250)
    draw_box(sheet, 352, 260)
    assert len(boxes_on(sheet)) == 2


def test_a_box_that_laps_over_a_brick_building_is_found():
    sheet = blank_sheet()
    sheet[:, 320:] = PINK
    draw_box(sheet, 310, 250)
    assert len(boxes_on(sheet)) == 1


def test_a_thin_circle_in_a_brick_building_is_not_a_box():
    sheet = blank_sheet()
    sheet[100:500, 100:700] = PINK
    draw_box(sheet, 400, 300, fill=PINK, thickness=2, text="AS")
    assert not boxes_on(sheet)


def test_the_width_of_a_street_is_not_a_box():
    sheet = blank_sheet()
    draw_box(sheet, 400, 300, fill=PAPER, thickness=3, text="60")
    assert not boxes_on(sheet)


def test_a_small_square_brick_building_is_not_a_box():
    sheet = blank_sheet()
    sheet[:] = YELLOW
    cv2.rectangle(sheet, (360, 260), (440, 340), PINK, -1)
    cv2.rectangle(sheet, (360, 260), (440, 340), INK, 5)
    assert not boxes_on(sheet)


def test_a_picture_at_the_edge_of_the_page_keeps_its_middle():
    sheet = blank_sheet()
    sheet[5, 7] = (1, 2, 3)
    picture = cut_out(sheet, 7, 5, size=40)
    assert picture.shape == (40, 40, 3)
    assert tuple(picture[20, 20]) == (1, 2, 3)


def test_a_box_inside_a_brick_building_is_found():
    sheet = blank_sheet()
    sheet[100:500, 100:700] = PINK
    draw_box(sheet, 400, 300, fill=PINK, thickness=10)
    assert len(boxes_on(sheet)) == 1


def test_the_loop_of_a_large_printed_8_is_not_a_box():
    sheet = blank_sheet()
    cv2.circle(sheet, (400, 270), 27, INK, 13, cv2.LINE_AA)
    cv2.circle(sheet, (400, 340), 36, INK, 13, cv2.LINE_AA)
    assert len(boxes_on(sheet)) <= 1
