"""Pictures for the parts of the job that need a person: reading positions, and checking sheets.

Everything is saved in the atlas's ``work/pictures`` folder.
"""

from __future__ import annotations

import cv2
import numpy as np

from .atlas import Atlas
from .draw import lay_scan, save_picture
from .ground import Grid
from .place import read_bend, read_placements
from .reference import Reference
from .sheets import read_scan, read_sheets, usable_page

RED, BLUE, BLACK = (220, 0, 0), (0, 0, 220), (0, 0, 0)

SCAN_PICTURE = 1600  # pixels, the longer side
MOST_RULER_LINES = 10
RULER_STEPS = (50, 100, 250, 500, 1000)  # scan pixels between lines

REVIEW_PICTURE = 620  # pixels
REVIEW_COLUMNS, REVIEW_ROWS = 4, 3
STREET, BUILDING = (200, 215, 225), (255, 170, 170)
OWN_PAINT, OTHER_PAINT = (200, 140, 0), (60, 170, 60)

CLOSE_PICTURE = 1000  # pixels


def _write(picture: np.ndarray, text: str, x: int, y: int, size: float, color=RED) -> None:
    thickness = max(1, round(size * 2))
    cv2.putText(picture, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness)


def draw_scan(atlas: Atlas, sheet: str, area: list[int] | None) -> None:
    """A scan, or an area of it (left, top, right, bottom), with rulers to read positions from."""
    scan = read_scan(atlas, sheet)
    height, width = scan.shape[:2]
    left, top, right, bottom = area or (0, 0, width, height)
    left, top, right, bottom = max(left, 0), max(top, 0), min(right, width), min(bottom, height)
    longest = max(right - left, bottom - top)
    shrink = min(1, SCAN_PICTURE / longest)
    picture = cv2.resize(
        scan[top:bottom, left:right], None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA
    )
    step = next((s for s in RULER_STEPS if longest / s <= MOST_RULER_LINES), RULER_STEPS[-1])
    for x in range(-(-left // step) * step, right, step):
        at = round((x - left) * shrink)
        cv2.line(picture, (at, 0), (at, picture.shape[0]), RED, 1)
        _write(picture, str(x), at + 3, 14, 0.45, BLUE)
    for y in range(-(-top // step) * step, bottom, step):
        at = round((y - top) * shrink)
        cv2.line(picture, (0, at), (picture.shape[1], at), RED, 1)
        _write(picture, str(y), 3, at + 15, 0.45, BLUE)
    name = f"scan-{sheet}" + ("-" + "-".join(map(str, area)) if area else "")
    save_picture(atlas, name, picture)


def draw_review(atlas: Atlas, names: list[str]) -> None:
    """Every sheet where ``find`` put it, twelve to a picture.

    The sheet's own buildings are orange and its neighbors' are green. Today's buildings are pink
    and today's streets are light blue.
    """
    reference = Reference.load(atlas)
    placements = read_placements(atlas.rough_file)
    sheets = read_sheets(atlas)
    middles = {name: place.to_ground(sheets[name].middle) for name, place in placements.items()}

    def draw(name: str) -> np.ndarray:
        half = np.ptp(placements[name].to_ground(sheets[name].corners), axis=0).max() / 2
        half = np.clip(half, 100, 230)
        middle = middles[name]
        grid = Grid.covering(np.array([middle - half, middle + half]), 2 * half / REVIEW_PICTURE)
        picture = np.full((grid.height, grid.width, 3), 255, np.uint8)
        picture[reference.draw_streets(grid) > 0] = STREET
        picture[reference.draw_buildings(grid) > 0] = BUILDING
        for other, placement in placements.items():
            if other != name and np.hypot(*(middles[other] - middle)) < 500:
                paint = sheets[other].lay(sheets[other].paint, placement, grid) > 0.5
                picture[paint] = picture[paint] * 0.6 + np.array(OTHER_PAINT) * 0.4
        paint = sheets[name].lay(sheets[name].paint, placements[name], grid) > 0.5
        picture[paint] = picture[paint] * 0.45 + np.array(OWN_PAINT) * 0.55
        picture[cv2.Canny(paint.astype(np.uint8) * 255, 50, 150) > 0] = BLACK
        _write(picture, name, 8, 32, 1.1)
        return cv2.resize(picture, (REVIEW_PICTURE, REVIEW_PICTURE))

    names = names or list(placements)
    columns, each = REVIEW_COLUMNS, REVIEW_COLUMNS * REVIEW_ROWS
    for start in range(0, len(names), each):
        page = [draw(name) for name in names[start : start + each]]
        page += [np.full_like(page[0], 255)] * (-len(page) % columns)
        rows = [np.hstack(page[i : i + columns]) for i in range(0, len(page), columns)]
        save_picture(atlas, f"review-{start // each + 1}", np.vstack(rows))


def draw_close(atlas: Atlas, sheet: str, x: float, y: float, meters: float) -> None:
    """Every fitted sheet that reaches one spot, drawn over each other under today's buildings.

    The spot is a point on a sheet's scan. Lines that show double are where sheets disagree.
    """
    positions = read_bend(atlas).positions()
    middle = positions[sheet].to_ground(np.array([x, y], float))
    corners = np.array([middle - meters / 2, middle + meters / 2])
    grid = Grid.covering(corners, meters / CLOSE_PICTURE)
    picture = np.full((grid.height, grid.width, 3), 255, np.uint8)
    shown = []
    for name, position in positions.items():
        page = usable_page(atlas, name)
        if not position.lay_on(page, grid).any():
            continue
        scan = read_scan(atlas, name)
        scan[page == 0] = 255
        picture = np.minimum(picture, lay_scan(scan, position, grid))
        shown.append(name)
    Reference.load(atlas).draw_outlines(picture, grid)
    print("sheets here:", ", ".join(shown))
    save_picture(atlas, f"close-{sheet}-{x:.0f}-{y:.0f}", picture)
