"""Find roughly where each sheet goes, to within a few meters.

The key map gives a first guess. Around it, every turn and position is tried, and the one where
the sheet's painted buildings best cover today's buildings and avoid today's streets wins.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import fft

from .atlas import Atlas
from .ground import Grid, Placement
from .reference import Reference
from .sheets import SHRUNK, WORKERS, Sheet

PIXEL = 0.5  # meters
FIRST_RADIUS = 220  # meters around the key map's position
SECOND_RADIUS = 130  # the same, once other sheets have shown how far off the key map is there
STREET_COST = 0.7  # how much a building on a street counts against a position
TAKEN_COST = 1.0  # the same for ground whose buildings another sheet draws
NEAREST = 5  # sheets to learn the key map's local error from
SURE = 1.15  # how many times better the best position has to be than the next best
KEY_MAP_ERROR = 80  # meters; corners that fit the key map worse than this are ignored


@dataclass(frozen=True)
class Candidate:
    """A possible position. ``middle`` is the ground under the middle of the sheet."""

    score: float
    turn: float
    middle: np.ndarray

    def is_near(self, other: Candidate) -> bool:
        turned = abs((self.turn - other.turn + 180) % 360 - 180)
        return turned <= 5 and np.hypot(*(self.middle - other.middle)) <= 15


def fit_key_map(atlas: Atlas, reference: Reference) -> dict[str, np.ndarray]:
    """Each sheet's position on the ground according to the key map."""
    corners = atlas.key_map_corners()
    scan = np.array([[*corner.scan, 1] for corner in corners])
    ground = np.array([reference.corner_ground(corner) for corner in corners])
    used = np.ones(len(corners), bool)
    for _ in range(5):
        # Key maps are drawn by hand, so let this one be stretched and slanted.
        transform = np.linalg.lstsq(scan[used], ground[used])[0]
        errors = np.hypot(*(scan @ transform - ground).T)
        used = errors < max(KEY_MAP_ERROR, 2.5 * np.median(errors))
    print(f"key map: {used.sum()} street corners, typically {np.median(errors[used]):.0f} m off")
    return {
        name: np.append(atlas.key_map_position(name), 1) @ transform
        for name in atlas.sheet_names()
        if atlas.is_on_key_map(name)
    }


def _turned_sheet(paint: np.ndarray, page: np.ndarray, turn: float, side: int) -> np.ndarray:
    """The paint, turned in a square, with a mean of 0 on the page and a length of 1."""
    height, width = paint.shape
    transform = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), turn, 1)
    transform[:, 2] += (side - 1) / 2 - np.array([(width - 1) / 2, (height - 1) / 2])
    turned = cv2.warpAffine(paint, transform, (side, side))
    on_page = cv2.warpAffine(page, transform, (side, side)) > 0.5
    turned = np.where(on_page, turned - turned[on_page].mean(), 0)
    return turned / np.linalg.norm(turned)


def search(
    sheet: Sheet, scale: float, target: np.ndarray, grid: Grid, turns: np.ndarray
) -> list[Candidate]:
    """The best few positions, best first. ``grid`` holds the target, with the guess in its middle.

    The target is high where buildings are wanted and low where they aren't.
    """
    smaller = scale * SHRUNK / PIXEL
    paint, page = (
        cv2.resize(
            sheet.cropped(picture), None, fx=smaller, fy=smaller, interpolation=cv2.INTER_AREA
        )
        / 255
        for picture in (sheet.paint, sheet.page)
    )
    side = int(np.hypot(*paint.shape)) + 2
    shape = [fft.next_fast_len(length) for length in target.shape]
    target_waves = fft.rfft2(target, shape)

    def best_at(turn: float) -> Candidate:
        waves = fft.rfft2(_turned_sheet(paint, page, turn, side), shape)
        scores = fft.irfft2(target_waves * np.conj(waves), shape)
        scores = scores[: grid.height - side + 1, : grid.width - side + 1]
        row, column = np.unravel_index(scores.argmax(), scores.shape)
        middle = grid.to_ground(np.array([column, row]) + (side - 1) / 2)
        return Candidate(float(scores[row, column]), float(turn), middle)

    with ThreadPoolExecutor(WORKERS) as workers:
        ranked = sorted(workers.map(best_at, turns), key=lambda best: -best.score)
    different: list[Candidate] = []
    for candidate in ranked:
        if not any(candidate.is_near(other) for other in different):
            different.append(candidate)
    return different[:3]


class _Finder:
    """Places sheets one at a time, and remembers which ground they cover."""

    def __init__(
        self,
        atlas: Atlas,
        reference: Reference,
        sheets: dict[str, Sheet],
        placed: dict[str, Placement],
    ):
        self.atlas = atlas
        self.reference = reference
        self.sheets = sheets
        self.guesses = fit_key_map(atlas, reference)
        self.placed = dict(placed)

    def _search_near(
        self, name: str, middle: np.ndarray, radius: float, turns: np.ndarray, avoid: bool
    ) -> list[Candidate]:
        sheet = self.sheets[name]
        scale = self.atlas.sheet_scale(name)
        half = np.hypot(*np.ptp(sheet.corners, axis=0)) * scale / 2 + radius
        grid = Grid.covering(np.array([middle - half, middle + half]), PIXEL)
        buildings = self.reference.draw_buildings(grid).astype(np.float32)
        streets = self.reference.draw_streets(grid) * (1 - buildings)
        target = buildings - STREET_COST * streets
        if avoid:
            taken = self._taken(grid)
            target = target * (1 - taken) - TAKEN_COST * taken
        return search(sheet, scale, target, grid, turns)

    def _taken(self, grid: Grid) -> np.ndarray:
        """1 where a sheet that is already placed draws a building."""
        taken = np.zeros((grid.height, grid.width), np.float32)
        for name, placement in self.placed.items():
            sheet = self.sheets[name]
            taken = np.maximum(taken, sheet.lay(sheet.paint, placement, grid))
        return np.minimum(1.5 * cv2.GaussianBlur(taken, (0, 0), 3), 1)

    def find(self, name: str, avoid: bool) -> float:
        """Place a sheet at its best position. Returns how much better that is than the next."""
        guess, radius = self.guesses[name], FIRST_RADIUS
        if avoid and self.placed:
            guess, radius = guess + self._key_map_offset(name), SECOND_RADIUS
        best, second, *_ = self._search_near(name, guess, radius, np.arange(0, 360, 2.0), avoid)
        closer_turns = np.arange(best.turn - 2.5, best.turn + 2.6, 0.25)
        closer = self._search_near(name, best.middle, 12, closer_turns, avoid)[0]
        self.placed[name] = Placement.from_middle(
            closer.middle, closer.turn, self.atlas.sheet_scale(name), self.sheets[name].middle
        )
        return best.score / second.score

    def _key_map_offset(self, name: str) -> np.ndarray:
        """How far the nearest placed sheets are from where the key map has them."""

        def how_far(other: str) -> float:
            return float(np.hypot(*(self.guesses[other] - self.guesses[name])))

        nearest = sorted(self.placed.keys() & self.guesses.keys() - {name}, key=how_far)[:NEAREST]
        offsets = [
            self.placed[other].to_ground(self.sheets[other].middle) - self.guesses[other]
            for other in nearest
        ]
        return np.median(offsets, axis=0)

    def place_by_hand(self, name: str) -> bool:
        """Place a sheet by the points given by hand, if it has enough of them.

        Joins only count once the other sheet is placed.
        """
        scan, ground = [], []
        for corner in self.atlas.sheet_corners(name):
            scan.append(corner.scan)
            ground.append(self.reference.corner_ground(corner))
        for point in self.atlas.sheet_buildings(name):
            scan.append(point.scan)
            ground.append(np.array(point.ground))
        for join in self.atlas.joins():
            for here, there in ((0, 1), (1, 0)):
                if join.sheets[here] == name and join.sheets[there] in self.placed:
                    scan.append(join.scans[here])
                    other = self.placed[join.sheets[there]]
                    ground.append(other.to_ground(np.array(join.scans[there])))
        if len(scan) < 2:
            return False
        placement = Placement.from_points(np.array(scan), np.array(ground))
        if abs(placement.scale / self.atlas.sheet_scale(name) - 1) > 0.05:
            errors = np.hypot(*(placement.to_ground(np.array(scan)) - ground).T).round(1)
            raise ValueError(f"The places on sheet {name} don't fit together: {errors} m off")
        self.placed[name] = placement
        return True


def find_sheets(
    atlas: Atlas,
    reference: Reference,
    sheets: dict[str, Sheet],
    placed: dict[str, Placement],
) -> dict[str, Placement]:
    """Place the sheets that aren't placed yet.

    Those with places pointed out by hand go first, then the clear sheets, then the rest, which
    have to fit in between. Sheets that are joined by hand to one of those wait for it.
    """
    finder = _Finder(atlas, reference, sheets, placed)
    waiting = [name for name in sheets if name not in finder.placed]
    by_hand = [name for name in waiting if atlas.is_by_hand(name)]
    by_hand = _place_by_hand(finder, by_hand)

    unclear = {}
    for name in waiting:
        if atlas.is_by_hand(name):
            continue
        margin = finder.find(name, avoid=False)
        if margin < SURE:
            del finder.placed[name]
            unclear[name] = margin
        else:
            print(f"sheet {name}: {margin:.2f} times better than the next position", flush=True)
    by_hand = _place_by_hand(finder, by_hand)
    for name in sorted(unclear, key=unclear.__getitem__, reverse=True):
        margin = finder.find(name, avoid=True)
        note = "" if margin >= SURE else ". CHECK THIS ONE"
        print(f"sheet {name}, second try: {margin:.2f} times better{note}", flush=True)

    by_hand = _place_by_hand(finder, by_hand)
    if by_hand:
        raise ValueError(f"These need two or more points by hand: {', '.join(by_hand)}")
    return {name: finder.placed[name] for name in sheets}


def _place_by_hand(finder: _Finder, names: list[str]) -> list[str]:
    """Place the sheets that have enough points by now. Returns the others."""
    while placed_now := [name for name in names if finder.place_by_hand(name)]:
        print("placed by hand:", ", ".join(placed_now), flush=True)
        names = [name for name in names if name not in placed_now]
    return names
