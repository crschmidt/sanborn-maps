"""Telling the X across a stable from walls that cross."""

import cv2
import numpy as np

from buildings.crosses import find_crosses


def _building():
    ink = np.zeros((300, 400), np.uint8)
    cv2.rectangle(ink, (50, 50), (350, 250), 1, 3)
    return ink


def test_an_x_is_found_but_not_the_walls_around_it():
    ink = _building()
    cv2.line(ink, (50, 50), (350, 250), 1, 3)
    cv2.line(ink, (350, 50), (50, 250), 1, 3)
    cross = find_crosses(ink > 0)
    assert cross[150, 200] and cross[100, 125]
    assert not cross[50, 200] and not cross[150, 50]


def test_walls_that_cross_are_not_an_x():
    ink = _building()
    cv2.line(ink, (200, 50), (200, 250), 1, 3)
    cv2.line(ink, (50, 150), (350, 150), 1, 3)
    assert not find_crosses(ink > 0).any()
