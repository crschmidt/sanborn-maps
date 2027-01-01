"""Finding which pixels belong to buildings."""

import cv2
import numpy as np

from buildings.footprints import _trim_spilled_paint


def draw(spill_px, has_outer_wall=False):
    """A building with a wall down its right side at x=200, and paint that goes on past it."""
    buildings, ink = np.zeros((2, 300, 300), np.uint8)
    right = 200 + spill_px
    cv2.rectangle(buildings, (50, 50), (right, 250), 1, -1)
    cv2.rectangle(ink, (50, 50), (200, 250), 1, 3)
    if has_outer_wall:
        cv2.rectangle(ink, (50, 50), (right, 250), 1, 3)
    return buildings > 0, ink > 0


def right_edge(buildings):
    return np.flatnonzero(buildings[150]).max()


def test_paint_past_a_wall_is_cut_off():
    assert right_edge(_trim_spilled_paint(*draw(spill_px=12))) <= 206  # half the width of a wall


def test_a_narrow_room_with_its_own_wall_is_kept():
    assert right_edge(_trim_spilled_paint(*draw(spill_px=12, has_outer_wall=True))) >= 210


def test_a_wide_painted_area_is_kept():
    assert right_edge(_trim_spilled_paint(*draw(spill_px=40))) >= 238
