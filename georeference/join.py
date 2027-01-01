"""Join the placed sheets into one map: a GeoTIFF with even paper, and seams along the streets."""

from __future__ import annotations

import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
import rasterio
import rasterio.shutil
from rasterio.transform import from_origin

from .atlas import Atlas
from .bend import BentSheet
from .ground import Grid
from .outlines import outline_sheets, save_outlines
from .place import read_bend
from .seams import PIXEL as AREA_PIXEL
from .seams import (
    LaidSheet,
    choose_sheets,
    combine_sheets,
    hide_below,
    lay_sheet,
    lost_paint,
)
from .sheets import WORKERS, read_scan, read_sheets, usable_corners, usable_page
from .tiles import BLOCK, Note, Tiles
from .tone import even_out

PIXEL = 0.05  # meters
SCANS_KEPT = 16  # in memory. Each one takes about 150 MB.
QUALITY = 65  # of the finished map
WHITE = 255


class Source(NamedTuple):
    """A placed sheet, and the atlas whose scan shows it."""

    atlas: Atlas
    name: str
    position: BentSheet


class Mosaic(NamedTuple):
    """Which sheet to show at each point of an atlas."""

    sources: dict[str, Source]  # by the names that the outlines give them
    areas: np.ndarray  # numbers of the sources, counting from 1. 0 where there is none.
    grid: Grid
    picture: LaidSheet  # what the chosen sheets show


def join_atlas(atlas: Atlas, keep: bool = False) -> None:
    """Write the map. ``keep`` saves the drawn tiles, so that the next time only draws changes."""
    mosaic = _choose_from_volumes(atlas) if atlas.volumes else _choose_from_sheets(atlas)
    sources, areas, grid, _ = mosaic
    del mosaic
    corner = from_origin(grid.west, grid.north, grid.pixel, grid.pixel)
    placements = {name: source.position.straight for name, source in sources.items()}
    outlines = outline_sheets(areas, list(sources), corner)
    save_outlines(atlas.outlines_file, outlines, placements, atlas.crs)
    _draw_map(atlas, list(sources.values()), areas, grid, keep)


def _choose_from_sheets(atlas: Atlas) -> Mosaic:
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
    sources = {name: Source(atlas, name, positions[name]) for name in names}
    return Mosaic(sources, areas, everything, combine_sheets(areas, laid))


def _choose_from_volumes(atlas: Atlas) -> Mosaic:
    """Join each volume by itself, and then lay them side by side, one after another.

    Sheet 5 of the volume in the folder ``2`` is called 2-5.
    """
    corners = [
        positions[name].to_ground(usable_corners(usable_page(volume, name)))
        for volume in atlas.volumes
        for positions in [read_bend(volume).positions()]
        for name in positions
    ]
    grid = Grid.covering(np.vstack(corners), AREA_PIXEL, margin=10)
    shape = grid.height, grid.width
    sources: dict[str, Source] = {}
    areas = np.zeros(shape, np.uint16)
    # A whole city is large, so its paint and ink are kept in whole numbers up to 255.
    paint, ink = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for volume in atlas.volumes:
        print(f"volume {volume.folder.name}", flush=True)
        added = _choose_from_sheets(volume)
        top = round((grid.north - added.grid.north) / grid.pixel)
        left = round((added.grid.west - grid.west) / grid.pixel)
        here = np.s_[top : top + added.grid.height, left : left + added.grid.width]
        taken = _choose_new(areas[here] > 0, paint[here], ink[here], added.picture)
        areas[here][taken] = added.areas[taken].astype(np.uint16) + len(sources)
        paint[here][taken] = np.rint(added.picture.paint[taken] * 255)
        ink[here][taken] = np.rint(added.picture.ink[taken] * 255)
        for name, source in added.sources.items():
            sources[f"{volume.folder.name}-{name}"] = source
    nothing = np.zeros((0, 0), np.float32)
    return Mosaic(sources, areas, grid, LaidSheet(np.s_[:0, :0], nothing, nothing, nothing > 0))


def _choose_new(
    reached: np.ndarray, paint: np.ndarray, ink: np.ndarray, added: LaidSheet
) -> np.ndarray:
    """Where to show an added volume, instead of the ones before it."""
    taken = added.reaches & ~reached
    both = added.reaches & reached
    if both.any():
        rows, columns = np.flatnonzero(both.any(axis=1)), np.flatnonzero(both.any(axis=0))
        # The rest of the ground is reached by one of them at most.
        box = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        shape = both[box].shape
        whole = np.s_[: shape[0], : shape[1]]
        before = LaidSheet(
            whole,
            paint[box].astype(np.float32) / 255,
            ink[box].astype(np.float32) / 255,
            reached[box],
        )
        after = LaidSheet(whole, added.paint[box], added.ink[box], added.reaches[box])
        taken[box] = (choose_sheets([before, after], shape) == 2) & added.reaches[box]
    return taken


def _draw_map(
    atlas: Atlas, sources: list[Source], areas: np.ndarray, area_grid: Grid, keep: bool = False
) -> None:
    times = round(AREA_PIXEL / PIXEL)
    height, width = area_grid.height * times, area_grid.width * times
    whole = Grid(area_grid.west, area_grid.north, PIXEL, width, height)
    tiles = Tiles(atlas.work / "tiles", atlas.crs, PIXEL)

    @lru_cache(SCANS_KEPT)
    def begin_reading(index: int) -> Future[np.ndarray]:
        return readers.submit(_prepare_scan, *sources[index])

    def draw(place: tuple[int, int]) -> tuple[bool, bool]:
        """Draw a tile if need be. Tells whether it shows anything, and whether it is new."""
        grid = tiles.grid(place)
        here = _areas_under(grid, areas, area_grid, times)
        numbers = np.unique(here[here > 0])
        if not len(numbers):
            return False, False
        shown = [sources[int(number) - 1] for number in numbers]
        note = _describe(grid, shown, np.searchsorted(numbers, here) + (here > 0))
        if tiles.has(place, note):
            return True, False

        def picture() -> np.ndarray:
            drawn = np.full((*here.shape, 3), WHITE, np.uint8)
            for number, source in zip(numbers, shown):
                scan = begin_reading(int(number) - 1).result()
                left, top, across, down = cv2.boundingRect((here == number).astype(np.uint8))
                part = np.s_[top : top + down, left : left + across]
                laid = source.position.lay_on(
                    scan, grid.part(left, top, across, down), blank=(WHITE,) * 3
                )
                cv2.copyTo(laid, (here[part] == number).astype(np.uint8), drawn[part])
            return drawn

        tiles.save(place, note, picture)
        return True, True

    places = tiles.covering(whole)
    used, new = [], 0
    with ThreadPoolExecutor(WORKERS) as readers, ThreadPoolExecutor(WORKERS) as workers:
        for index, (place, (shows, is_new)) in enumerate(zip(places, workers.map(draw, places)), 1):
            used += [place] if shows else []
            new += is_new
            if index % 500 == 0:
                print(f"looked at {index} of {len(places)} tiles, and drew {new}", flush=True)
    print(f"drew {new} tiles, and used {len(used) - new} again", flush=True)
    tiles.remove_others(set(used))
    # Written in the order that web pages can read parts of, with smaller copies.
    unfinished = atlas.map_file.with_suffix(".part.tif")
    rasterio.shutil.copy(
        tiles.put_together(whole, used, atlas.title),
        unfinished,
        driver="COG",
        compress="webp",
        quality=QUALITY,
        blocksize=BLOCK,
        overview_resampling="average",
        num_threads="all_cpus",
        bigtiff="if_needed",  # the web pages only read ordinary TIFFs
    )
    unfinished.replace(atlas.map_file)
    if not keep:
        shutil.rmtree(tiles.folder)
    print(f"wrote {atlas.map_file}: {width} by {height} pixels")


def _areas_under(grid: Grid, areas: np.ndarray, area_grid: Grid, times: int) -> np.ndarray:
    """The number of the sheet to show at each pixel of a grid, and 0 beyond the map."""
    top = round((area_grid.north - grid.north) / grid.pixel)
    left = round((grid.west - area_grid.west) / grid.pixel)
    rows = np.arange(top, top + grid.height) // times
    columns = np.arange(left, left + grid.width) // times
    inside = [(at >= 0) & (at < size) for at, size in zip((rows, columns), areas.shape)]
    here = np.zeros((grid.height, grid.width), areas.dtype)
    here[np.ix_(*inside)] = areas[np.ix_(rows[inside[0]], columns[inside[1]])]
    return here


def _describe(grid: Grid, shown: list[Source], areas: np.ndarray) -> Note:
    """Everything that a tile's picture depends on, apart from the scans and this program."""
    across = np.linspace(0, grid.width, 17)
    points = grid.to_ground(np.stack(np.meshgrid(across, across), axis=-1).reshape(-1, 2))
    names = [
        f"{source.atlas.folder.name}/{source.name} {source.atlas.paper_color}" for source in shown
    ]
    return Note(
        np.array(names),
        areas.astype(np.uint8),
        np.array([source.position.to_scan(points) for source in shown], np.float32),
        np.array([source.position.straight.scale / PIXEL for source in shown]),
    )


def _prepare_scan(atlas: Atlas, name: str, position: BentSheet) -> np.ndarray:
    scan = even_out(read_scan(atlas, name), atlas.paper_color)
    # Blur by about the size of a map pixel, so that thin lines don't break up.
    return cv2.GaussianBlur(scan, (0, 0), PIXEL / position.straight.scale / 2.5)
