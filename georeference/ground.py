"""Positions on the ground, and how a scanned sheet is laid over them.

Ground positions are meters east and north in the atlas's coordinate system. Scan positions are
pixels right and down from the scan's top left corner.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Grid:
    """A north-up picture of some ground, with square pixels."""

    west: float
    north: float
    pixel: float  # meters
    width: int
    height: int

    @classmethod
    def covering(cls, points: np.ndarray, pixel: float, margin: float = 0) -> Grid:
        """The smallest grid that holds some ground points. Its edges are whole pixels."""
        west, south = np.floor((points.min(axis=0) - margin) / pixel) * pixel
        east, north = np.ceil((points.max(axis=0) + margin) / pixel) * pixel
        width, height = round((east - west) / pixel), round((north - south) / pixel)
        return cls(float(west), float(north), pixel, width, height)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """West, south, east, north."""
        east = self.west + self.width * self.pixel
        return self.west, self.north - self.height * self.pixel, east, self.north

    def part(self, left: int, top: int, width: int, height: int) -> Grid:
        """Some of the pixels, counted from the top left corner."""
        west, north = self.west + left * self.pixel, self.north - top * self.pixel
        return Grid(west, north, self.pixel, width, height)

    def to_pixels(self, ground: np.ndarray) -> np.ndarray:
        """Where ground points fall. Pixel (0, 0) has its middle at 0, 0, as in OpenCV."""
        return (np.asarray(ground) - [self.west, self.north]) / [self.pixel, -self.pixel] - 0.5

    def to_ground(self, pixels: np.ndarray) -> np.ndarray:
        return (np.asarray(pixels) + 0.5) * [self.pixel, -self.pixel] + [self.west, self.north]


@dataclass(frozen=True)
class Placement:
    """Where a sheet lies: ``ground = matrix @ [scan x, scan y, 1]``."""

    matrix: np.ndarray

    @classmethod
    def from_middle(
        cls, middle: np.ndarray, turn: float, scale: float, scan_middle: np.ndarray
    ) -> Placement:
        """Put a scan point somewhere, with the scan turned counterclockwise around it."""
        angle = np.radians(turn)
        along, across = scale * np.cos(angle), scale * np.sin(angle)
        # The second column is negative because scans count down and the ground counts north.
        turned = np.array([[along, across], [across, -along]])
        return cls(np.column_stack([turned, middle - turned @ scan_middle]))

    @classmethod
    def from_points(cls, scan: np.ndarray, ground: np.ndarray) -> Placement:
        """The turn, scale and shift that best fit two or more matching points."""
        x, y = np.asarray(scan, float).T
        ones, zeros = np.ones_like(x), np.zeros_like(x)
        equations = np.vstack(
            [np.column_stack([x, y, ones, zeros]), np.column_stack([-y, x, zeros, ones])]
        )
        a, b, east, north = np.linalg.lstsq(equations, np.asarray(ground).T.ravel())[0]
        return cls(np.array([[a, b, east], [b, -a, north]]))

    @property
    def scale(self) -> float:
        """Meters for each scan pixel."""
        return float(np.hypot(*self.matrix[:, 0]))

    @property
    def turn(self) -> float:
        """Degrees counterclockwise."""
        return float(np.degrees(np.arctan2(self.matrix[1, 0], self.matrix[0, 0])))

    def to_ground(self, scan: np.ndarray) -> np.ndarray:
        return np.asarray(scan) @ self.matrix[:, :2].T + self.matrix[:, 2]

    def to_scan(self, ground: np.ndarray) -> np.ndarray:
        offset = np.asarray(ground) - self.matrix[:, 2]
        return offset @ np.linalg.inv(self.matrix[:, :2]).T

    def lay_on(self, image: np.ndarray, shrunk: int, grid: Grid) -> np.ndarray:
        """Draw an image of the scan, ``shrunk`` times smaller than it, on a ground grid."""
        # Follow three pixels of the image to the grid. That fixes the whole transform.
        three = np.array([[0, 0], [1000, 0], [0, 1000]], np.float64)
        targets = grid.to_pixels(self.to_ground((three + 0.5) * shrunk - 0.5))
        transform = cv2.getAffineTransform(three.astype(np.float32), targets.astype(np.float32))
        return cv2.warpAffine(image, transform, (grid.width, grid.height), flags=cv2.INTER_LINEAR)
