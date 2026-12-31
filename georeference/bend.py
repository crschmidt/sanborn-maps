"""Bend the sheets gently, so that paper and drafting errors don't push buildings out of place.

Each sheet gets a smooth movement (a Gaussian process, also known as kriging). It follows the
matches where they agree and fades to nothing away from them. All the sheets are bent together,
because a match between two sheets can move either one.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .fit import usual_error
from .ground import Grid, Placement
from .matches import CROSSING, JOIN, LOT, NEIGHBOR, POINT, Match

STRENGTH = 6.0  # meters that a sheet usually bends
REACH = 150.0  # meters over which the movement changes
# Matches that the others contradict by more meters than this are dropped.
# Lot lines and shared ink are rarely wrong, and some sheets really do change by this much within
# a block.
MOST_ERROR = {NEIGHBOR: 5.0, LOT: 6.0, CROSSING: 7.0, POINT: 7.0, JOIN: 7.0}
MOST_BUILDING_ERROR = 3.0
NODES = 32  # work out the bend at every 32nd pixel of a grid, and fill in between


def _similarity(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """How much the movements at two sets of points on one sheet have in common."""
    distances = np.hypot(*(first[:, None, :] - second[None, :, :]).transpose(2, 0, 1))
    return STRENGTH**2 * np.exp(-distances / REACH)


@dataclass(frozen=True)
class _End:
    """One end of every match: the sheets, and where the straight placements put the points.

    A match to the ground has no sheet at its second end.
    """

    sheets: np.ndarray
    points: np.ndarray

    def shared(self, other: _End) -> np.ndarray:
        """The similarity of each point here to each point there, or 0 on different sheets."""
        same = self.sheets[:, None] == other.sheets[None, :]
        same &= self.sheets[:, None] != ""
        return np.where(same, _similarity(self.points, other.points), 0)


class Bend:
    def __init__(self, placements: dict[str, Placement], matches: list[Match]):
        self.placements = placements
        self.matches = matches
        while self.matches:
            self._solve()
            limits = [MOST_ERROR.get(match.kind, MOST_BUILDING_ERROR) for match in self.matches]
            good = self.left_out_errors() < limits
            if good.all():
                break
            self.matches = [match for match, keep in zip(self.matches, good) if keep]

    def _solve(self) -> None:
        names = np.array([match.sheet for match in self.matches])
        points = [self.placements[match.sheet].to_ground(match.scan) for match in self.matches]
        self._first = _End(names, np.array(points))
        names = np.array([match.neighbor or "" for match in self.matches])
        points = [
            self.placements[match.neighbor].to_ground(match.neighbor_scan)
            if match.neighbor
            else match.ground
            for match in self.matches
        ]
        self._second = _End(names, np.array(points))

        first, second = self._first, self._second
        covariance = first.shared(first) + second.shared(second)
        covariance -= first.shared(second) + second.shared(first)
        covariance += np.diag([usual_error(match) ** 2 for match in self.matches])
        self._inverse = np.linalg.inv(covariance)
        self._weights = self._inverse @ (second.points - first.points)

    def left_out_errors(self) -> np.ndarray:
        """How far each match is from where all the others would put it."""
        # A shortcut that gives the same answer as leaving each one out and solving again.
        return np.hypot(*(self._weights / np.diag(self._inverse)[:, None]).T)

    def movement(self, sheet: str, ground: np.ndarray) -> np.ndarray:
        """How far to move points that the sheet's straight placement put at ``ground``."""
        moved = np.zeros_like(ground)
        if not self.matches:
            return moved
        for end, sign in ((self._first, 1), (self._second, -1)):
            on_sheet = end.sheets == sheet
            moved += sign * _similarity(ground, end.points[on_sheet]) @ self._weights[on_sheet]
        return moved

    def positions(self) -> dict[str, BentSheet]:
        return {name: BentSheet(name, self) for name in self.placements}


@dataclass(frozen=True)
class BentSheet:
    """Where a sheet's points are after bending."""

    name: str
    bend: Bend

    @property
    def straight(self) -> Placement:
        return self.bend.placements[self.name]

    def to_ground(self, scan: np.ndarray) -> np.ndarray:
        straight = np.atleast_2d(self.straight.to_ground(scan))
        return (straight + self.bend.movement(self.name, straight)).reshape(np.shape(scan))

    def to_scan(self, ground: np.ndarray) -> np.ndarray:
        """The scan point that ends up at each ground point."""
        ground = np.atleast_2d(ground)
        straight = ground
        for _ in range(3):  # the movement changes slowly, so this settles quickly
            straight = ground - self.bend.movement(self.name, straight)
        return self.straight.to_scan(straight)

    def lay_on(
        self, picture: np.ndarray, grid: Grid, shrunk: int = 1, blank: tuple[int, ...] = (0,)
    ) -> np.ndarray:
        """Draw a picture of the scan, ``shrunk`` times smaller than it, on a ground grid."""
        columns, rows = (np.arange(0, size + NODES, NODES) for size in (grid.width, grid.height))
        nodes = np.stack(np.meshgrid(columns, rows), axis=-1)
        source = self.to_scan(grid.to_ground(nodes.reshape(-1, 2))).reshape(nodes.shape)
        source = (source + 0.5) / shrunk - 0.5
        # Spread the nodes back over the pixels between them.
        spread = np.array([[NODES, 0, 0], [0, NODES, 0]], np.float32)
        x, y = (
            cv2.warpAffine(source[..., axis].astype(np.float32), spread, (grid.width, grid.height))
            for axis in (0, 1)
        )
        return cv2.remap(picture, x, y, cv2.INTER_LINEAR, borderValue=blank)
