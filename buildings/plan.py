"""Step 1: split the map into windows that never cut a building.

The full map is far too big to trace in one go. Patches of building color are found on a small
copy of it. Each patch belongs to one square chunk of the map, and the chunk's window grows to
hold all of its patches whole. Windows may overlap, but every patch is traced in only one.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .city import Box, City, load_pickle, save_pickle

CHUNK_PX = 4000  # 200 m at 5 cm per pixel: a few city blocks
SHRINK = 8  # work on a copy this many times smaller
NO_CHUNK = -1  # owner of a patch that is too small to be a building

# Colors, on a scale of 0 to 255.
DARKEST_PAPER = 100  # anything whose brightest channel is below this is ink
LOOSER_SATURATION = 0.85  # share of the limit in `ColorLimits`, so that nothing is missed
MIN_GREEN_OVER_RED = 14  # pale greens and blues fail the test above but pass this one

MIN_PATCH_PX = 2500  # full-size pixels, about 6 square meters
MIN_COOL_PATCH_M2 = 8
MAX_COOL_BUILDING_PX = 6000  # a longer patch of pale blue or green (300 m) is a river or a pond


@dataclass
class Plan:
    patches: np.ndarray  # small copy of the map: the number of the patch at each pixel, or 0
    owners: np.ndarray  # patch number -> chunk that traces it, or NO_CHUNK
    windows: dict[int, Box]  # chunk -> the part of the map to trace

    @classmethod
    def load(cls, city: City) -> Plan:
        owners, windows = load_pickle(city.work / "plan.pkl")
        patches = np.load(city.work / "patches.npy", mmap_mode="r")
        return cls(patches, owners, windows)

    def save(self, city: City) -> None:
        np.save(city.work / "patches.npy", self.patches)
        save_pickle((self.owners, self.windows), city.work / "plan.pkl")


def chunk_at(x: int, y: int) -> int:
    """The number of the chunk that holds a map pixel: row, then a three-digit column."""
    return y // CHUNK_PX * 1000 + x // CHUNK_PX


def _full_size_box(slices: tuple[slice, slice]) -> Box:
    rows, columns = slices
    return Box(
        columns.start * SHRINK, rows.start * SHRINK, columns.stop * SHRINK, rows.stop * SHRINK
    )


def _grow_window(windows: dict[int, Box], chunk: int, patch: Box) -> None:
    windows[chunk] = windows[chunk].union(patch) if chunk in windows else patch


def _plan_warm_patches(image: np.ndarray, min_saturation: float) -> Plan:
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
        box = _full_size_box(slices)
        if box.width * box.height < MIN_PATCH_PX:
            continue
        chunk = chunk_at(*box.middle)
        owners[number] = chunk
        _grow_window(windows, chunk, box)
    return Plan(patches.astype(np.int32), owners, windows)


def _add_cool_patches(plan: Plan, image: np.ndarray, pixel_m: float) -> Plan:
    """Add pale greens and blues, which are often too gray to count as a color at all.

    Without this whole stone buildings are missed. A pale area that touches patches we already
    have joins their windows, so a building of mixed materials stays in one piece.
    """
    red, green = image[..., 0], image[..., 1]
    cool = (green - red > MIN_GREEN_OVER_RED) & (image.max(axis=2) > DARKEST_PAPER)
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
        box = _full_size_box(slices)
        touching = np.unique(patches[slices][here])
        chunks = {int(owners[p]) for p in touching if p > 0 and owners[p] != NO_CHUNK}
        chunks = chunks or {chunk_at(*box.middle)}

        patches[slices][here & (patches[slices] == 0)] = len(owners)
        owners.append(min(chunks))
        if max(box.width, box.height) <= MAX_COOL_BUILDING_PX:
            for chunk in chunks:
                _grow_window(windows, chunk, box)
    return Plan(patches, np.array(owners), windows)


def plan_city(city: City) -> None:
    image = city.read_small_map(SHRINK).astype(np.int16)
    plan = _plan_warm_patches(image, LOOSER_SATURATION * city.colors.min_saturation)
    plan = _add_cool_patches(plan, image, city.pixel_m)
    plan.save(city)
    print(f"planned {len(plan.windows)} windows")
