"""Shorthand for the image operations that tracing uses over and over.

Masks here are either boolean or 0/1 `uint8` images. OpenCV only takes the second kind.
"""

from __future__ import annotations

import cv2
import numpy as np


def as_bytes(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.uint8)


def disk(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def square(size: int) -> np.ndarray:
    return np.ones((size, size), np.uint8)


def opened(mask: np.ndarray, size: int) -> np.ndarray:
    """Remove specks and spurs narrower than `size` pixels."""
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk(size))


def closed(mask: np.ndarray, size: int) -> np.ndarray:
    """Fill gaps and notches narrower than `size` pixels."""
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(size))


def on_third_size_copy(operation, mask: np.ndarray, size: int) -> np.ndarray:
    """Run `opened` or `closed` on a copy a third the size, which is much faster."""
    height, width = mask.shape
    small = cv2.resize(mask, (width // 3 + 1, height // 3 + 1), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(operation(small, size), (width, height), interpolation=cv2.INTER_NEAREST)


def distance_to_edge(mask: np.ndarray) -> np.ndarray:
    """For each pixel in the mask, how far it is from the nearest pixel outside it."""
    return cv2.distanceTransform(as_bytes(mask), cv2.DIST_L2, 5)


def fill_from_nearest(values: np.ndarray) -> np.ndarray:
    """Give every zero pixel the value of the nearest pixel that isn't zero."""
    known = values > 0
    _, nearest_label = cv2.distanceTransformWithLabels(
        as_bytes(~known), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # OpenCV numbers the known pixels in its own order, so look up which pixel each number is.
    positions = np.flatnonzero(known)
    pixel_of_label = np.zeros(nearest_label.max() + 1, np.int64)
    pixel_of_label[nearest_label.ravel()[positions]] = positions
    return values.ravel()[pixel_of_label[nearest_label]]


def largest_in_each_label(values: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """The largest value found under each label. Index 0 (no label) stays zero."""
    largest = np.zeros(count, values.dtype)
    labeled = labels > 0
    np.maximum.at(largest, labels[labeled], values[labeled])
    return largest


def draw_long_lines(
    mask: np.ndarray, min_length: int, width: int, max_drawn_before: float = 1
) -> np.ndarray:
    """The long straight lines in a mask, drawn `width` pixels wide on an empty one.

    A thick line is found several times over, and drawing them all widens it. To prevent that,
    `max_drawn_before` leaves out a line if longer ones already cover more than that share of it.
    """
    drawn = np.zeros(mask.shape, np.uint8)
    lines = cv2.HoughLinesP(
        as_bytes(mask), 1, np.pi / 360, min_length // 2, minLineLength=min_length, maxLineGap=4
    )
    if lines is None:
        return drawn
    ends = lines.reshape(-1, 2, 2)
    lengths = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
    for line in np.argsort(-lengths):
        start, end = ends[line].tolist()
        columns, rows = np.linspace(start, end, int(lengths[line])).round().astype(int).T
        if drawn[rows, columns].mean() <= max_drawn_before:
            cv2.line(drawn, start, end, color=1, thickness=width)
    return drawn


def shrink(image: np.ndarray, times: int, method: int = cv2.INTER_AREA) -> np.ndarray:
    """Make an image that many times smaller. An odd last row or column is lost."""
    if times == 1:
        return image
    height, width = (length // times for length in image.shape[:2])
    whole = image[: height * times, : width * times]
    return cv2.resize(whole, (width, height), interpolation=method)
