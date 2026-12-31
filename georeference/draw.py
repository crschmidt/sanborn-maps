"""Draw the placed sheets, to check them by eye."""

from __future__ import annotations

import cv2
import numpy as np

from .atlas import Atlas
from .bend import BentSheet
from .ground import Grid
from .place import read_bend
from .reference import Reference
from .sheets import read_scan, usable_corners, usable_page

PIXEL = 0.2  # meters
JOINED_PIXEL = 0.4


def lay_scan(scan: np.ndarray, position: BentSheet, grid: Grid) -> np.ndarray:
    """A scan drawn on a ground grid, bent. White where there is no scan."""
    # Blur first by about the size of a ground pixel, so that thin lines don't break up.
    softened = cv2.GaussianBlur(scan, (0, 0), grid.pixel / position.straight.scale / 2.5)
    return position.lay_on(softened, grid, blank=(255, 255, 255))


def save_picture(atlas: Atlas, name: str, picture: np.ndarray) -> None:
    path = atlas.work / "pictures" / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {path}")


def draw_atlas(atlas: Atlas) -> None:
    """One picture of each sheet under today's buildings, and one of all the sheets."""
    reference = Reference.load(atlas)
    positions = read_bend(atlas).positions()

    ground = {
        name: position.straight.to_ground(usable_corners(usable_page(atlas, name)))
        for name, position in positions.items()
    }
    everything = Grid.covering(np.vstack([*ground.values()]), JOINED_PIXEL)
    joined = np.full((everything.height, everything.width, 3), 255, np.uint8)
    for name, position in positions.items():
        scan = read_scan(atlas, name)
        scan[usable_page(atlas, name) == 0] = 255

        grid = Grid.covering(ground[name], JOINED_PIXEL)
        left = round((grid.west - everything.west) / JOINED_PIXEL)
        top = round((everything.north - grid.north) / JOINED_PIXEL)
        part = joined[top : top + grid.height, left : left + grid.width]
        # Where sheets overlap, show the darker one, so that both sets of lines can be seen.
        np.minimum(part, lay_scan(scan, position, grid), out=part)

        grid = Grid.covering(ground[name], PIXEL)
        picture = lay_scan(scan, position, grid)
        reference.draw_outlines(picture, grid)
        save_picture(atlas, name, picture)
    save_picture(atlas, "overlaps", joined)
