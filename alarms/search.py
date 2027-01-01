"""Look for fire alarm boxes on every scan of an atlas, and keep what was found page by page."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio

from georeference.atlas import Atlas

from .circles import Circle, find_circles

PICTURE_PX = 160  # the width of the small picture kept of each circle, in scan pixels

# What is kept to look at. These are looser than the limits for a box, so that the ones that only
# just fail can be checked by eye.
MIN_OUTLINE, MIN_THICKNESS, MIN_THICKNESS_IF_RED, MOST_KEPT_WOBBLE = 0.85, 6.5, 4, 3.5

# A box in a street is painted red. That says so much that a thin or uneven outline will do.
BOX_OUTLINE, MOST_RADIUS = 0.97, 50
PAINTED, STRONGLY_PAINTED = 7, 14  # how much redder a box is inside than outside
PAINTED_RADIUS, PAINTED_THICKNESS, PAINTED_WOBBLE = 29, 5, 2.8

# A box inside a building has the building's color on both sides. It has to be told from the loop
# of a large printed 8, which is smaller, and from the width of a street, a number in a circle
# drawn with a thinner pen. Widths are never on a brick building.
PLAIN_RADIUS, PLAIN_THICKNESS, PLAIN_WOBBLE = 37, 8.5, 2.0
BRICK, THICKNESS_ON_BRICK = 8, 7


@dataclass(frozen=True)
class Sighting:
    """A circle on one page of a volume."""

    volume: str
    page: str
    circle: Circle

    @property
    def name(self) -> str:
        """Such as ``4-0034-2212-817``: volume 4, page 0034, and the place on the scan."""
        x, y = round(self.circle.x), round(self.circle.y)
        return f"{self.volume}-{self.page}-{x}-{y}"


def is_box(circle: Circle) -> bool:
    if circle.outline < BOX_OUTLINE or circle.radius > MOST_RADIUS:
        return False
    redder = circle.red - circle.red_around
    if redder >= PAINTED:
        return (
            circle.radius >= PAINTED_RADIUS
            and circle.thickness >= PAINTED_THICKNESS
            and circle.wobble <= (PAINTED_WOBBLE if redder >= STRONGLY_PAINTED else PLAIN_WOBBLE)
        )
    on_brick = circle.red_around >= BRICK
    return (
        circle.radius >= PLAIN_RADIUS
        and circle.thickness >= (THICKNESS_ON_BRICK if on_brick else PLAIN_THICKNESS)
        and circle.wobble <= PLAIN_WOBBLE
    )


def is_worth_keeping(circle: Circle) -> bool:
    painted = circle.red - circle.red_around >= STRONGLY_PAINTED
    return (
        circle.outline >= MIN_OUTLINE
        and circle.thickness >= (MIN_THICKNESS_IF_RED if painted else MIN_THICKNESS)
        and circle.wobble <= MOST_KEPT_WOBBLE
    )


def cut_out(scan: np.ndarray, x: float, y: float, size: int = PICTURE_PX) -> np.ndarray:
    """A square of the scan around a point, white where it runs off the page."""
    half = size // 2
    left, top = round(x) - half, round(y) - half
    picture = np.full((size, size, 3), 255, np.uint8)
    height, width = scan.shape[:2]
    rows = slice(max(top, 0), min(top + size, height))
    columns = slice(max(left, 0), min(left + size, width))
    picture[rows.start - top : rows.stop - top, columns.start - left : columns.stop - left] = scan[
        rows, columns
    ]
    return picture


def search_volume(atlas: Atlas, volume: str, work: Path) -> None:
    """Search each page that isn't done yet. The index page, 0000, is left out."""
    pictures = work / "pictures"
    pictures.mkdir(parents=True, exist_ok=True)
    (work / "pages").mkdir(exist_ok=True)
    for page in atlas.read_pages():
        done = work / "pages" / f"{volume}-{page.name}.json"
        if page.name == "0000" or done.exists():
            continue
        with rasterio.open(atlas.scan(page)) as file:
            scan = np.moveaxis(file.read([1, 2, 3]), 0, 2).copy()
        kept = [circle for circle in find_circles(scan) if is_worth_keeping(circle)]
        for circle in kept:
            picture = cut_out(scan, circle.x, circle.y)
            name = Sighting(volume, page.name, circle).name
            cv2.imwrite(str(pictures / f"{name}.jpg"), picture[..., ::-1])
        unfinished = done.with_suffix(".part")
        unfinished.write_text(json.dumps([asdict(circle) for circle in kept], indent=1))
        unfinished.replace(done)
        boxes = sum(is_box(circle) for circle in kept)
        print(f"{volume}-{page.name}: {boxes} boxes, {len(kept)} circles", flush=True)


def read_sightings(work: Path) -> list[Sighting]:
    """Everything kept so far, in order of volume and page."""
    found = []
    for path in sorted((work / "pages").glob("*.json")):
        volume, page = path.stem.split("-")
        found += [Sighting(volume, page, Circle(**row)) for row in json.loads(path.read_text())]
    return found
