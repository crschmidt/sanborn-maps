"""What is drawn on a scanned sheet: painted buildings, and ink."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import rasterio

from .atlas import Atlas
from .ground import Grid, Placement

SHRUNK = 4  # the pictures here are this many times smaller than the scan
PAGE_EDGE = 210  # scan pixels of binding and dark background around the page
INSET_EDGE = 40  # scan pixels around the edge of an inset
PAINT_COLOR = 14  # how far from the paper's color paint is, in Lab units
PAPER_VARIES = 5  # how far a sheet's paper can be from the atlas's usual paper color, in Lab units
PICTURES_VERSION = 1  # raise this after changing how paint or ink is found
WORKERS = 5

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


@dataclass(frozen=True)
class Sheet:
    """One sheet, or an inset on it that shows some other ground.

    The pictures are gray, 0 to 255, and ``SHRUNK`` times smaller than the scan.
    """

    name: str
    size: tuple[int, int]  # scan pixels, width and height
    paint: np.ndarray
    ink: np.ndarray
    page: np.ndarray  # 255 where the sheet can be used

    @cached_property
    def corners(self) -> np.ndarray:
        """The corners of the usable part, in scan pixels."""
        return SHRUNK * usable_corners(self.page)

    @property
    def middle(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    def cropped(self, picture: np.ndarray) -> np.ndarray:
        """The usable part of one of the pictures."""
        (left, top), _, (right, bottom), _ = self.corners // SHRUNK
        return picture[top:bottom, left:right]

    def lay(self, picture: np.ndarray, placement: Placement, grid: Grid) -> np.ndarray:
        """One of the pictures on the ground, from 0 to 1."""
        return placement.lay_on(picture, SHRUNK, grid).astype(np.float32) / 255


def read_scan(atlas: Atlas, sheet: str) -> np.ndarray:
    """The whole scan, in RGB."""
    with rasterio.open(atlas.scan(atlas.page(sheet))) as scan:
        return np.moveaxis(scan.read(), 0, 2).copy()


def usable_page(atlas: Atlas, sheet: str) -> np.ndarray:
    """255 on the part of the page that shows this sheet's ground, and 0 elsewhere."""
    page = atlas.page(sheet)
    usable = np.zeros((page.height, page.width), np.uint8)
    inside = np.s_[PAGE_EDGE:-PAGE_EDGE, PAGE_EDGE:-PAGE_EDGE]
    inset = atlas.inset(sheet)
    if inset is None:
        usable[inside] = 255
    else:
        whole = usable.copy()
        cv2.fillPoly(whole, [np.round(inset).astype(np.int32)], 255)
        # Stay clear of the heavy line around the inset.
        whole = cv2.erode(whole, np.ones((2 * INSET_EDGE + 1, 2 * INSET_EDGE + 1), np.uint8))
        usable[inside] = whole[inside]
    for other in atlas.insets_on(sheet) if inset is None else []:
        points = [np.round(other).astype(np.int32)]
        cv2.fillPoly(usable, points, 0)
        cv2.polylines(usable, points, True, 0, 2 * INSET_EDGE)
    return usable


def usable_corners(page: np.ndarray) -> np.ndarray:
    """The corners of the smallest rectangle that holds the usable part of a page."""
    columns, rows = np.flatnonzero(page.any(axis=0)), np.flatnonzero(page.any(axis=1))
    left, right = columns[0], columns[-1] + 1
    top, bottom = rows[0], rows[-1] + 1
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])


def find_paint(
    picture: np.ndarray,
    blur: float = 2,
    ink_gap: int = 15,
    paint_color: float = PAINT_COLOR,
    paper_color: tuple[float, float] | None = None,
) -> np.ndarray:
    """255 where a building is painted, whatever its color. The defaults suit a full-size scan.

    ``paper_color`` is what the atlas's paper usually looks like, as a and b in Lab.
    """
    blurred = cv2.GaussianBlur(picture, (0, 0), blur)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Most of a sheet is bare, so its median color is the paper's.
    height, width = picture.shape[:2]
    center = lab[height // 8 : -height // 8 : 20, width // 6 : -width // 6 : 20, 1:]
    paper = np.median(center.reshape(-1, 2), axis=0)
    if paper_color and np.hypot(*(paper - paper_color)) > PAPER_VARIES:
        paper = np.array(paper_color)  # this sheet is mostly painted
    color = np.hypot(lab[..., 1] - paper[0], lab[..., 2] - paper[1])
    paint = np.where(color > paint_color, 255, 0).astype(np.uint8)
    # Close the gaps that ink leaves in the paint.
    return cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((ink_gap, ink_gap), np.uint8))


def find_ink(scan: np.ndarray) -> np.ndarray:
    """How dark each pixel is compared with its surroundings."""
    gray = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY).astype(np.float32)
    darker = cv2.GaussianBlur(gray, (0, 0), 12) - gray
    return (np.clip((darker - 15) / 60, 0, 1) * 255).astype(np.uint8)


def _shrink(picture: np.ndarray) -> np.ndarray:
    smaller = 1 / SHRUNK
    return cv2.resize(picture, None, fx=smaller, fy=smaller, interpolation=cv2.INTER_AREA)


def _read_pictures(atlas: Atlas, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The paint and ink on a whole page. Kept in a file, because finding them is slow."""
    paper = atlas.paper_color or ()
    settings = np.array([SHRUNK, atlas.paint_color, PICTURES_VERSION, *paper], dtype=float)
    file = atlas.work / "sheets" / f"{atlas.page(name).name}.npz"
    if file.exists():
        with np.load(file) as saved:
            if np.array_equal(saved["settings"], settings):
                return saved["paint"], saved["ink"]
    scan = read_scan(atlas, name)
    paint = _shrink(find_paint(scan, paint_color=atlas.paint_color, paper_color=atlas.paper_color))
    ink = _shrink(find_ink(scan))
    file.parent.mkdir(parents=True, exist_ok=True)
    # An inset's page is also read for the main sheet, maybe at the same moment, so the file only
    # gets its real name once it is whole.
    unfinished = file.with_name(f"{name}.part.npz")
    np.savez_compressed(unfinished, settings=settings, paint=paint, ink=ink)
    unfinished.replace(file)
    return paint, ink


def read_sheet(atlas: Atlas, name: str) -> Sheet:
    page = atlas.page(name)
    usable = _shrink(usable_page(atlas, name))
    paint, ink = (
        np.where(usable > 127, picture, 0).astype(np.uint8)
        for picture in _read_pictures(atlas, name)
    )
    return Sheet(name, (page.width, page.height), paint, ink, usable)


def read_sheets(atlas: Atlas) -> dict[str, Sheet]:
    names = atlas.sheet_names()
    with ThreadPoolExecutor(WORKERS) as workers:
        return dict(zip(names, workers.map(lambda name: read_sheet(atlas, name), names)))
