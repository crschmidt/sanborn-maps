"""Step 1: split the map into windows that never cut a building.

The full map is far too big to trace in one go. Patches of building color are found on a small
copy of it. Each patch belongs to one square chunk of the map, and the chunk's window grows to
hold all of its patches whole. Windows may overlap, but every patch is traced in only one.

A large city would not fit in memory, even as a small copy. So it is planned in square regions, each
with a margin wide enough that both of two neighbors see the patches between them whole.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import rasterio
from scipy import ndimage as ndi

from .city import Box, City, load_pickle, save_pickle
from .colors import ColorLimits, is_iron_gray

CHUNK_PX = 4000  # 200 m at 5 cm per pixel: a few city blocks
REGION_CHUNKS = 12  # chunks along each side of a region, which makes 2.4 km
REGION_MARGIN_PX = 6000
SHRINK = 8  # work on a copy this many times smaller
NO_CHUNK = -1  # owner of a patch that is too small to be a building

# Colors, on a scale of 0 to 255.
DARKEST_PAPER = 100  # anything whose brightest channel is below this is ink
LOOSER_SATURATION = 0.85  # share of the limit in `ColorLimits`, so that nothing is missed

MIN_PATCH_PX = 2500  # full-size pixels, about 6 square meters
MIN_COOL_PATCH_M2 = 8
MAX_COOL_BUILDING_PX = 6000  # a longer patch of pale blue or green (300 m) is a river or a pond


@dataclass
class Plan:
    """The plan of one region."""

    region: int
    patches: np.ndarray  # small copy of the map: the number of the patch at each pixel, or 0
    owners: np.ndarray  # patch number -> chunk that traces it, or NO_CHUNK
    windows: dict[int, Box]  # chunk -> the part of the map to trace
    corner: tuple[int, int]  # where the small copy's top left pixel is on the map

    @classmethod
    def around_chunk(cls, city: City, chunk: int, margin: int) -> Plan:
        """The plan of a chunk's region, with only the patches in and around the chunk's window."""
        region = region_of(chunk)
        owners, windows, (left, top) = load_pickle(_folder(city) / f"{region}.pkl")
        box = windows[chunk].grown(margin)
        with rasterio.open(_folder(city) / f"{region}.tif") as file:
            first_row = max((box.top - top) // SHRINK, 0)
            first_column = max((box.left - left) // SHRINK, 0)
            end_row = min((box.bottom - top) // SHRINK + 1, file.height)
            end_column = min((box.right - left) // SHRINK + 1, file.width)
            patches = file.read(1, window=((first_row, end_row), (first_column, end_column)))
        corner = left + first_column * SHRINK, top + first_row * SHRINK
        return cls(region, patches, owners, windows, corner)

    @classmethod
    def of_region(cls, city: City, region: int) -> Plan:
        owners, windows, corner = load_pickle(_folder(city) / f"{region}.pkl")
        with rasterio.open(_folder(city) / f"{region}.tif") as file:
            return cls(region, file.read(1), owners, windows, corner)

    def save(self, folder: Path) -> None:
        # Compressed, because the plans of a large city would otherwise fill 10 GB. The pieces
        # are small, so that one window can be read without the rest.
        height, width = self.patches.shape
        left, top = self.corner
        profile = dict(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype="int32",
            transform=rasterio.Affine(SHRINK, 0, left, 0, SHRINK, top),
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        )
        with rasterio.open(folder / f"{self.region}.tif", "w", **profile) as file:
            file.write(self.patches.astype(np.int32), 1)
        save_pickle((self.owners, self.windows, self.corner), folder / f"{self.region}.pkl")


def _folder(city: City) -> Path:
    return city.work / "plan"


def load_plans(city: City) -> Iterator[Plan]:
    """The plans of all regions, one at a time."""
    for region in sorted(int(path.stem) for path in _folder(city).glob("*.pkl")):
        yield Plan.of_region(city, region)


def planned_chunks(city: City) -> list[int]:
    return sorted(chunk for plan in load_plans(city) for chunk in plan.windows)


def region_of(chunk: int) -> int:
    """The number of the region that holds a chunk, made in the same way as a chunk's."""
    row, column = divmod(chunk, 1000)
    return row // REGION_CHUNKS * 1000 + column // REGION_CHUNKS


def chunk_at(x: int, y: int) -> int:
    """The number of the chunk that holds a map pixel: row, then a three-digit column."""
    return y // CHUNK_PX * 1000 + x // CHUNK_PX


def _full_size_box(slices: tuple[slice, slice], corner: tuple[int, int]) -> Box:
    rows, columns = slices
    left, top = corner
    return Box(
        columns.start * SHRINK + left,
        rows.start * SHRINK + top,
        columns.stop * SHRINK + left,
        rows.stop * SHRINK + top,
    )


def _grow_window(windows: dict[int, Box], chunk: int, patch: Box) -> None:
    windows[chunk] = windows[chunk].union(patch) if chunk in windows else patch


def _plan_warm_patches(
    region: int, image: np.ndarray, min_saturation: float, corner: tuple[int, int]
) -> Plan:
    """Patches of yellow, pink and tan, and of the stronger greens and blues."""
    brightest, darkest = image.max(axis=2), image.min(axis=2)
    colored = (brightest - darkest > min_saturation * np.maximum(brightest, 1)) & (
        brightest > DARKEST_PAPER
    )
    colored = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    colored = cv2.dilate(colored, np.ones((3, 3), np.uint8))

    patches, count = ndi.label(colored)
    owners = np.full(count + 1, NO_CHUNK, np.int32)
    windows: dict[int, Box] = {}
    for number, slices in enumerate(ndi.find_objects(patches), start=1):
        box = _full_size_box(slices, corner)
        if box.width * box.height < MIN_PATCH_PX:
            continue
        chunk = chunk_at(*box.middle)
        owners[number] = chunk
        _grow_window(windows, chunk, box)
    return Plan(region, patches.astype(np.int32), owners, windows, corner)


def _add_cool_patches(plan: Plan, image: np.ndarray, limits: ColorLimits, pixel_m: float) -> Plan:
    """Add pale greens, blues and grays, which are often too dull to count as a color at all.

    Without this whole stone and iron buildings are missed. A pale area that touches patches
    we already have joins their windows, so a building of mixed materials stays in one piece.
    """
    red, green = image[..., 0], image[..., 1]
    cool = (green - red > limits.min_cool) & (image.max(axis=2) > DARKEST_PAPER)
    if limits.max_iron_brightness:
        cool |= is_iron_gray(image, limits)
    cool = ndi.binary_opening(cool, np.ones((3, 3)))
    cool = cv2.dilate(cool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    patches, windows = plan.patches, plan.windows
    owners = list(plan.owners)
    together, _ = ndi.label(cool | (patches > 0))
    for number, slices in enumerate(ndi.find_objects(together), start=1):
        here = together[slices] == number
        cool_m2 = (here & cool[slices]).sum() * (SHRINK * pixel_m) ** 2
        if cool_m2 < MIN_COOL_PATCH_M2:
            continue
        box = _full_size_box(slices, plan.corner)
        touching = np.unique(patches[slices][here])
        chunks = {int(owners[p]) for p in touching if p > 0 and owners[p] != NO_CHUNK}
        chunks = chunks or {chunk_at(*box.middle)}

        patches[slices][here & (patches[slices] == 0)] = len(owners)
        owners.append(min(chunks))
        if max(box.width, box.height) <= MAX_COOL_BUILDING_PX:
            for chunk in chunks:
                _grow_window(windows, chunk, box)
    return Plan(plan.region, patches, np.array(owners), windows, plan.corner)


def _regions_in(area: Box) -> dict[int, Box]:
    """The regions that an area touches, each with its margin but no larger than the area."""
    size = REGION_CHUNKS * CHUNK_PX
    return {
        row * 1000 + column: Box(
            max(column * size - REGION_MARGIN_PX, area.left),
            max(row * size - REGION_MARGIN_PX, area.top),
            min((column + 1) * size + REGION_MARGIN_PX, area.right),
            min((row + 1) * size + REGION_MARGIN_PX, area.bottom),
        )
        for row in range(area.top // size, (area.bottom - 1) // size + 1)
        for column in range(area.left // size, (area.right - 1) // size + 1)
    }


def plan_city(city: City) -> None:
    unfinished = city.work / "plan.unfinished"
    for old in (unfinished, _folder(city)):
        shutil.rmtree(old, ignore_errors=True)
    unfinished.mkdir(parents=True)
    count = 0
    for region, box in _regions_in(city.traced_area()).items():
        image = city.read_small_map(box, SHRINK).astype(np.int16)
        corner = (box.left, box.top)
        min_saturation = LOOSER_SATURATION * city.colors.min_saturation
        plan = _plan_warm_patches(region, image, min_saturation, corner)
        plan = _add_cool_patches(plan, image, city.colors, city.pixel_m)
        # The margin belongs to other regions.
        windows = {
            chunk: window for chunk, window in plan.windows.items() if region_of(chunk) == region
        }
        replace(plan, windows=windows).save(unfinished)
        count += len(windows)
    unfinished.rename(_folder(city))
    print(f"planned {count} windows")
