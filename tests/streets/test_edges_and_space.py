import cv2
import numpy as np

from streets import space
from streets.edges import find_barriers


def blank(height=600, width=900):
    """Paper, at 10 cm a pixel."""
    return np.full((height, width, 3), (240, 232, 215), np.uint8)


def dashed(picture, row, gap, piece=60, ink=(70, 70, 70)):
    for x in range(0, picture.shape[1], piece + gap):
        cv2.line(picture, (x, row), (x + piece, row), ink, 2)


def test_short_breaks_in_a_lot_line_are_closed():
    picture = blank()
    dashed(picture, 300, gap=12)
    barrier = find_barriers(picture) > 0
    assert barrier[148:153].any(axis=0).mean() > 0.95


def test_wide_openings_stay_open():
    picture = blank()
    dashed(picture, 300, gap=80, piece=250)
    barrier = find_barriers(picture) > 0
    assert barrier[148:153].any(axis=0).mean() < 0.9


def test_buildings_are_barriers():
    picture = blank()
    cv2.rectangle(picture, (300, 200), (500, 400), (245, 222, 110), -1)
    assert (find_barriers(picture)[110:190, 160:240] > 0).mean() > 0.95


def test_small_marks_do_not_block_a_street():
    barrier = np.zeros((300, 300), np.uint8)
    barrier[140:160, 140:160] = 1
    assert not space.remove_marks(barrier).any()
