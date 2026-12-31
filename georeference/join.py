"""Join the placed sheets into one map: a GeoTIFF with even paper, and seams along the streets."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import rasterio
import rasterio.shutil
from rasterio.transform import from_origin
from rasterio.windows import Window

from .atlas import Atlas
from .bend import BentSheet
from .ground import Grid
from .place import read_bend
from .seams import PIXEL as AREA_PIXEL
from .seams import choose_sheets, hide_below, lay_sheet, lost_paint
from .sheets import WORKERS, read_scan, read_sheets
from .tone import even_out

PIXEL = 0.05  # meters
TILE = 1024  # pixels
WINDOW = 4 * TILE  # draw this much at once
SCANS_KEPT = 16  # in memory. Each one takes about 150 MB.
FIRST_QUALITY, QUALITY = 95, 65  # of the working copy, and of the finished map
WHITE = 255


def join_atlas(atlas: Atlas) -> None:
    positions = read_bend(atlas).positions()
    sheets = read_sheets(atlas)
    names = list(positions)
    corners = [positions[name].to_ground(sheets[name].corners) for name in names]
    everything = Grid.covering(np.vstack(corners), AREA_PIXEL, margin=5)

    laid = [lay_sheet(sheets[name], positions[name], everything) for name in names]
    for newer, older in atlas.newer_sheets:
        hide_below(laid[names.index(older)], laid[names.index(newer)])
    areas = choose_sheets(laid, (everything.height, everything.width))
    lost, total = lost_paint(areas, laid)
    print(f"seams: {lost:.0f} of {total:.0f} square meters of buildings are left out", flush=True)
    _save_areas(atlas, names, areas, everything)
    del laid, sheets
    _draw_map(atlas, positions, areas, everything)


def _save_areas(atlas: Atlas, names: list[str], areas: np.ndarray, grid: Grid) -> None:
    """Save which sheet each point of the map comes from."""
    settings = dict(
        driver="GTiff", dtype="uint8", count=1, width=grid.width, height=grid.height, nodata=0
    )
    settings |= dict(compress="deflate", zlevel=9, tiled=True, crs=atlas.crs)
    settings["transform"] = from_origin(grid.west, grid.north, grid.pixel, grid.pixel)
    with rasterio.open(atlas.areas_file, "w", **settings) as file:
        file.write(areas, 1)
        file.update_tags(SHEETS=" ".join(names))


def _draw_map(
    atlas: Atlas, positions: dict[str, BentSheet], areas: np.ndarray, area_grid: Grid
) -> None:
    names = list(positions)
    times = round(AREA_PIXEL / PIXEL)
    height, width = area_grid.height * times, area_grid.width * times

    @lru_cache(SCANS_KEPT)
    def begin_reading(name: str) -> Future[np.ndarray]:
        return readers.submit(_prepare_scan, atlas, name, positions[name])

    def draw(window: Window) -> np.ndarray:
        rows = np.arange(window.row_off, window.row_off + window.height) // times
        columns = np.arange(window.col_off, window.col_off + window.width) // times
        here = areas[np.ix_(rows, columns)]
        west = area_grid.west + window.col_off * PIXEL
        north = area_grid.north - window.row_off * PIXEL
        grid = Grid(west, north, PIXEL, window.width, window.height)
        picture = np.full((*here.shape, 3), WHITE, np.uint8)
        for number in np.unique(here[here > 0]):
            name = names[number - 1]
            scan = begin_reading(name).result()
            shown = here == number
            picture[shown] = positions[name].lay_on(scan, grid, blank=(WHITE,) * 3)[shown]
        return picture

    settings = dict(driver="GTiff", dtype="uint8", count=3, width=width, height=height)
    settings |= dict(tiled=True, blockxsize=TILE, blockysize=TILE, compress="jpeg")
    settings |= dict(crs=atlas.crs, photometric="ycbcr", num_threads="all_cpus", bigtiff="if_safer")
    settings["transform"] = from_origin(area_grid.west, area_grid.north, PIXEL, PIXEL)
    unfinished = atlas.map_file.with_suffix(".part.tif")
    with (
        ThreadPoolExecutor(WORKERS) as readers,
        ThreadPoolExecutor(WORKERS) as workers,
        rasterio.open(unfinished, "w", jpeg_quality=FIRST_QUALITY, **settings) as file,
    ):
        file.update_tags(TIFFTAG_IMAGEDESCRIPTION=atlas.title)
        for windows in _batches(_windows(width, height), WORKERS):
            for window, picture in zip(windows, workers.map(draw, windows)):
                file.write(np.moveaxis(picture, 2, 0), window=window)
    # Written again in the order that web pages can read parts of, with smaller copies.
    rasterio.shutil.copy(
        unfinished,
        atlas.map_file,
        driver="COG",
        compress="webp",
        quality=QUALITY,
        blocksize=TILE,
        overview_resampling="average",
        num_threads="all_cpus",
        bigtiff="if_needed",  # the web pages only read ordinary TIFFs
    )
    unfinished.unlink()
    print(f"wrote {atlas.map_file}: {width} by {height} pixels")


def _prepare_scan(atlas: Atlas, name: str, position: BentSheet) -> np.ndarray:
    scan = even_out(read_scan(atlas, name))
    # Blur by about the size of a map pixel, so that thin lines don't break up.
    return cv2.GaussianBlur(scan, (0, 0), PIXEL / position.straight.scale / 2.5)


def _windows(width: int, height: int) -> list[Window]:
    """Windows that cover the map, back and forth, so that few scans are needed at a time."""
    windows = []
    for index, top in enumerate(range(0, height, WINDOW)):
        row = [
            Window(left, top, min(WINDOW, width - left), min(WINDOW, height - top))
            for left in range(0, width, WINDOW)
        ]
        windows += row[:: -1 if index % 2 else 1]
    return windows


def _batches(windows: list[Window], size: int) -> Iterator[list[Window]]:
    for start in range(0, len(windows), size):
        yield windows[start : start + size]
