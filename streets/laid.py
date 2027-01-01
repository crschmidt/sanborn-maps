"""Find the edges of streets on whole pages, and lay them on the ground.

The joined map cuts every sheet off somewhere, and it avoids buildings, not streets. So the edge of
a street may be on a part of a page that was cut away, under the title or the empty margin of its
neighbor. Every whole page that shows a place has a say here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from georeference.atlas import Atlas
from georeference.ground import Grid
from georeference.place import read_bend
from georeference.sheets import read_scan, usable_page

from .edges import COARSE, PIXEL, find_barriers
from .space import CELL, remove_marks

SHRUNK = 2  # scans have about 5 cm for a pixel, and that is twice as fine as needed
NEAR = 15.0  # meters from buildings where pages without any don't count
MARGIN = 1.5  # meters at the edge of a page to leave out


@dataclass(frozen=True)
class Laid:
    """The barriers on one page, by ``CELL``: 1 for ink, 2 for paint.

    ``left`` and ``top`` are on the ground, counted in cells.
    """

    barrier: np.ndarray
    left: int
    top: int

    def part(self, left: int, top: int, width: int, height: int) -> np.ndarray | None:
        """The barriers in a window of cells, or None if the page isn't there."""
        x, y = left - self.left, self.top - top  # rows run down, and north runs up
        rows = slice(max(y, 0), min(y + height, self.barrier.shape[0]))
        columns = slice(max(x, 0), min(x + width, self.barrier.shape[1]))
        if rows.start >= rows.stop or columns.start >= columns.stop:
            return None
        window = np.zeros((height, width), np.uint8)
        window[rows.start - y : rows.stop - y, columns.start - x : columns.stop - x] = self.barrier[
            rows, columns
        ]
        return window if window.any() else None

    def save(self, file: Path) -> None:
        np.savez_compressed(file, barrier=self.barrier, corner=(self.left, self.top))

    @classmethod
    def load(cls, file: Path) -> Laid:
        with np.load(file) as kept:
            return cls(kept["barrier"], *(int(side) for side in kept["corner"]))


def lay_page(atlas: Atlas, sheet: str, position) -> Laid:
    """Find the barriers on a sheet's page, where its bent position puts them."""
    usable = usable_page(atlas, sheet)
    scan = read_scan(atlas, sheet)
    size = scan.shape[1] // SHRUNK, scan.shape[0] // SHRUNK
    scan = cv2.resize(scan, size, interpolation=cv2.INTER_AREA)
    usable = cv2.resize(usable, size, interpolation=cv2.INTER_AREA)
    rows, columns = np.nonzero(usable[::20, ::20])
    points = position.to_ground(np.column_stack([columns, rows]) * 20.0 * SHRUNK)
    left, bottom = np.floor(points.min(axis=0) / CELL).astype(int) - 10
    right, top = np.ceil(points.max(axis=0) / CELL).astype(int) + 10
    grid = Grid(
        left * CELL, top * CELL, PIXEL, int(right - left) * COARSE, int(top - bottom) * COARSE
    )
    shown = position.lay_on(usable, grid, SHRUNK) > 250
    picture = position.lay_on(scan, grid, SHRUNK, (0, 0, 0))
    # Carry the paper past the edge of the page, so that the edge itself is no dark line.
    paper = np.median(picture[shown][::97], axis=0).astype(np.uint8)
    picture[~shown] = paper
    barrier = find_barriers(picture)
    reach = 2 * round(MARGIN / PIXEL) + 1
    inner = cv2.erode(shown.astype(np.uint8), np.ones((reach, reach), np.uint8))
    barrier *= inner[::COARSE, ::COARSE]
    return Laid(barrier * remove_marks(barrier), int(left), int(top))


def lay_pages(volume: Path, sheets: list[str] | None, folder: Path) -> dict[str, Laid]:
    """The barriers on all pages of a volume, or on some. Finished pages are kept in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    atlas = Atlas.load(volume)
    positions, laid = None, {}
    for sheet in sheets or atlas_sheets(atlas):
        file = folder / f"{volume.name}-{sheet}.npz"
        if not file.exists():
            positions = positions or read_bend(atlas).positions()
            lay_page(atlas, sheet, positions[sheet]).save(file)
            print("laid", file.stem, flush=True)
        laid[file.stem] = Laid.load(file)
    return laid


def atlas_sheets(atlas: Atlas) -> list[str]:
    return list(read_bend(atlas).positions())


def barriers_in(laid: list[Laid], box: tuple) -> list[np.ndarray]:
    """What each page shows in a box on the ground. The sides of the box are on whole cells.

    Titles and notes in the margin of one page can lie over the blocks of another. So near
    buildings, only the pages that show buildings there count.
    """
    left, bottom, right, top = (round(side / CELL) for side in box)
    parts = [page.part(left, top, right - left, top - bottom) for page in laid]
    parts = [part for part in parts if part is not None]
    built = [_near_paint(part) for part in parts]
    anywhere = np.any(built, axis=0) if built else None
    return [((part > 0) & (near | ~anywhere)).astype(np.uint8) for part, near in zip(parts, built)]


def _near_paint(part: np.ndarray) -> np.ndarray:
    height, width = part.shape
    small = cv2.resize((part == 2).astype(np.uint8), (width // 10, height // 10))
    reach = 2 * round(NEAR / CELL / 10) + 1
    near = cv2.dilate(small, np.ones((reach, reach), np.uint8))
    return cv2.resize(near, (width, height), interpolation=cv2.INTER_NEAREST) > 0
