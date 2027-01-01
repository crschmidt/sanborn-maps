"""Give every sheet the same paper color.

The scans were lit unevenly: their edges are darker than their middles. So the paper's color is
worked out all over each page, not once for the whole page.
"""

from __future__ import annotations

import cv2
import numpy as np

from .sheets import PAGE_EDGE, PAPER_VARIES

PAPER = (239, 233, 222)  # the paper color that every sheet ends up with, in RGB
SMALL = 8  # work on a copy this many times smaller
STEP = 4  # and use every fourth pixel of it, which is plenty for something so smooth
DEGREE = 4  # of the polynomials that follow the lighting
ROUNDS = 6
MOST_DIFFERENCE = 0.04  # paper is within this share of the brightness worked out for it


def _terms(width: int, height: int) -> np.ndarray:
    """The polynomial terms at every pixel of a page."""
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    powers = [(i, j) for i in range(DEGREE + 1) for j in range(DEGREE + 1 - i)]
    return np.stack([x**i * y**j for i, j in powers], axis=-1).astype(np.float32)


def paper_colors(scan: np.ndarray, paper_color: tuple[float, float] | None = None) -> np.ndarray:
    """The color that bare paper has at each point of a scan, ``SMALL`` times smaller than it.

    Most of a page is bare paper. Where it isn't, ``paper_color`` tells the paper from the paint.
    """
    size = (scan.shape[1] // SMALL, scan.shape[0] // SMALL)
    small = cv2.resize(scan, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    # Leave out the dark background around the page.
    edge = PAGE_EDGE // SMALL + 1
    on_page = np.zeros(small.shape[:2], bool)
    on_page[edge:-edge:STEP, edge:-edge:STEP] = True
    if paper_color:
        lab = cv2.cvtColor(small / 255, cv2.COLOR_RGB2LAB)[..., 1:] + 128
        on_page &= np.hypot(*(lab - paper_color).transpose(2, 0, 1)) < PAPER_VARIES
    brightness = np.log(np.maximum(small, 1))
    terms = _terms(*size)
    known, colors = terms[on_page], brightness[on_page]

    # Start with a flat color. Then leave out paint and ink, which are far from it, and repeat.
    expected = np.broadcast_to(np.median(colors, axis=0), colors.shape)
    limits = np.geomspace(0.25, MOST_DIFFERENCE, ROUNDS)
    for limit in limits:
        paper = (np.abs(colors - expected) < limit).all(axis=1)
        fitted = np.linalg.lstsq(known[paper], colors[paper])[0]
        expected = known @ fitted
    return np.exp(terms @ fitted)


def even_out(scan: np.ndarray, paper_color: tuple[float, float] | None = None) -> np.ndarray:
    """The scan with its paper turned to ``PAPER``, and all else lightened by as much."""
    gain = np.array(PAPER, np.float32) / paper_colors(scan, paper_color)
    gain = cv2.resize(gain, (scan.shape[1], scan.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(scan, gain, dtype=cv2.CV_8U)
