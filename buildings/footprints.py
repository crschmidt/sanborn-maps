"""Find which pixels of a window belong to buildings, before splitting them into parts."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from scipy import ndimage as ndi

from .colors import ColorLayers
from .images import as_bytes, closed, disk, on_third_size_copy, opened

MIN_BUILDING_PX = 1200  # 3 square meters
MAX_RED_SHARE = 0.4  # a building this full of strong red is a hydrant or an alarm box
MIN_OPEN_GROUND_PX = 6000  # bare paper at least this big is ground, not a gap in a building


def find_footprints(
    colors: ColorLayers, is_ours: Callable[[np.ndarray, int], np.ndarray]
) -> np.ndarray:
    """A mask of the buildings in a window.

    `is_ours(labels, count)` says which numbered patches this window should trace. Windows
    overlap, so the others belong to a neighbor.
    """
    mask = _fill_lettering(as_bytes(colors.material > 0), colors)
    mask = _fill_edge_symbols(mask, colors.ink)
    mask = opened(mask & (1 - _open_ground(colors)), 9)

    patches, count = ndi.label(mask)
    area = np.bincount(patches.ravel(), minlength=count + 1)
    near_red = cv2.dilate(as_bytes(colors.red), disk(5))
    red_area = np.bincount(patches.ravel(), near_red.ravel(), count + 1)
    keep = (area > MIN_BUILDING_PX) & (red_area < MAX_RED_SHARE * area)
    keep[0] = False
    keep &= is_ours(patches, count)
    return keep[patches]


def _fill_lettering(mask: np.ndarray, colors: ColorLayers) -> np.ndarray:
    """Fill the holes that ink leaves in the color, but not courtyards of bare paper."""
    mask = closed(opened(mask, 5), 13)
    filled = ndi.binary_fill_holes(mask)
    holes = filled ^ (mask > 0)
    paper_nearby = ndi.uniform_filter(colors.bare_paper.astype(np.float32), 15)
    courtyards = holes & (paper_nearby > 0.8)
    return opened(as_bytes(filled & ~courtyards), 9)


def _fill_edge_symbols(mask: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Roof symbols and fire wall ticks drawn on an outline leave notches. Fill them in."""
    notches = on_third_size_copy(closed, mask, 15) & cv2.dilate(as_bytes(ink), disk(3))
    return opened(closed(mask | notches, 7), 11)


def _open_ground(colors: ColorLayers) -> np.ndarray:
    """Large areas of bare paper. These are never part of a building, whatever got filled."""
    areas, count = ndi.label(cv2.erode(as_bytes(colors.bare_paper), disk(3)))
    size = np.bincount(areas.ravel(), minlength=count + 1)
    size[0] = 0
    return cv2.dilate(as_bytes((size > MIN_OPEN_GROUND_PX)[areas]), disk(3))
