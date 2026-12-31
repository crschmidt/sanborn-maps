"""A page that shows every position that was read by eye, so that someone can check them.

Each point is marked on its scan, next to today's map of the same ground. Both have north at the
top and the same scale, so what is under the two marks should be the same place.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio

from .atlas import Atlas, CornerPoint, Join
from .ground import Grid, Placement
from .place import read_bend, read_placements
from .reference import Reference
from .sheets import read_scan

TEMPLATE = Path(__file__).parent / "web" / "points.html"
PICTURE = 420  # pixels, for each side of a small picture
CORNER_AROUND, HOUSE_AROUND, KEY_MAP_AROUND = 90, 45, 420  # meters from side to side
KEY_MAP_MARGIN = 350  # scan pixels
KEY_MAP_PICTURE, INSET_PICTURE = 2400, 700  # pixels, the longer side
AT_ONCE = 3  # whole scans are large

RED, BLUE, WHITE = (220, 0, 0), (20, 60, 220), (255, 255, 255)
BUILDING_FILL, PARCEL, STREET = (222, 230, 255), (190, 60, 130), (0, 140, 0)


@dataclass(frozen=True)
class Point:
    """A place on a sheet's scan, and where it is said to be on the ground."""

    sheet: str
    scan: tuple[float, float]
    ground: np.ndarray
    says: str
    around: float


def draw_points(atlas: Atlas) -> None:
    reference = Reference.load(atlas)
    corners, houses, joins = _corners(atlas, reference), _houses(atlas), atlas.joins()
    placements = read_placements(
        atlas.placements_file if atlas.placements_file.exists() else atlas.rough_file
    )
    sheets = {point.sheet for point in corners + houses}
    sheets |= {sheet for join in joins for sheet in join.sheets}
    moved = _distances_on_map(atlas, corners + houses)

    # Read each scan once, and cut out all of its pictures.
    def cut(sheet: str) -> dict[tuple[str, tuple[float, float]], np.ndarray]:
        scan, turned = read_scan(atlas, sheet), placements[sheet]
        around = {point.scan: point.around for point in corners + houses if point.sheet == sheet}
        for join in joins:
            around |= {
                spot: CORNER_AROUND for name, spot in zip(join.sheets, join.scans) if name == sheet
            }
        return {(sheet, spot): _cut_out(scan, spot, turned, size) for spot, size in around.items()}

    with ThreadPoolExecutor(AT_ONCE) as workers:
        scans = {
            key: picture
            for part in workers.map(cut, sorted(sheets))
            for key, picture in part.items()
        }

    def card(point: Point) -> str:
        today = _today(reference, point.ground, point.around)
        pictures = [("1900 scan", scans[point.sheet, point.scan]), ("Today", today)]
        return _card(f"Sheet {point.sheet}", point.says, pictures, moved.get(id(point)))

    def join_card(join: Join) -> str:
        pictures = [
            (f"Sheet {name}", scans[name, spot]) for name, spot in zip(join.sheets, join.scans)
        ]
        return _card(
            "Sheets " + " and ".join(join.sheets), "The same place on two sheets", pictures
        )

    sections = {
        "corners": map(card, corners),
        "houses": map(card, houses),
        "joins": map(join_card, joins),
        "key-map-corners": _key_map_cards(atlas, reference),
        "key-map": [_image(_draw_key_map(atlas), "The key map, with the middle of each sheet")],
        "insets": _inset_cards(atlas),
    }
    page = TEMPLATE.read_text(encoding="utf-8").replace("{title}", html.escape(atlas.title))
    for name, cards in sections.items():
        page = page.replace(f"<!-- {name} -->", "\n".join(cards))
    path = atlas.work / "points.html"
    path.write_text(page, encoding="utf-8")
    print(f"wrote {path}")


def _corners(atlas: Atlas, reference: Reference) -> list[Point]:
    return [
        Point(
            sheet,
            corner.scan,
            reference.corner_ground(corner),
            _says(corner),
            CORNER_AROUND,
        )
        for sheet in atlas.sheet_names()
        for corner in atlas.sheet_corners(sheet)
    ]


def _says(corner: CornerPoint) -> str:
    return " and ".join(corner.streets) if corner.streets else "A position given in meters"


def _houses(atlas: Atlas) -> list[Point]:
    return [
        Point(sheet, point.scan, np.array(point.ground), "A house that still stands", HOUSE_AROUND)
        for sheet in atlas.sheet_names()
        for point in atlas.sheet_buildings(sheet)
    ]


def _distances_on_map(atlas: Atlas, points: list[Point]) -> dict[int, float]:
    """How many meters each point ends up from its ground position, once the sheets are fitted."""
    if not atlas.matches_file.exists():
        return {}
    positions = read_bend(atlas).positions()
    return {
        id(point): float(
            np.hypot(*(positions[point.sheet].to_ground(np.array(point.scan)) - point.ground))
        )
        for point in points
    }


def _cut_out(
    scan: np.ndarray, spot: tuple[float, float], turned: Placement, around: float
) -> np.ndarray:
    """The part of a scan around a spot, with north at the top."""
    here = Placement.from_middle(np.zeros(2), turned.turn, turned.scale, np.array(spot))
    grid = _grid(np.zeros(2), around)
    # Blur by about the size of a picture pixel, so that thin lines don't break up.
    reach = int(around / turned.scale)
    left, top = (max(0, int(at) - reach) for at in spot)
    part = scan[top : int(spot[1]) + reach, left : int(spot[0]) + reach]
    part = cv2.GaussianBlur(part, (0, 0), max(0.3, grid.pixel / turned.scale / 2.5))
    matrix = here.matrix.copy()
    matrix[:, 2] = here.to_ground(np.array([left, top]))
    return _mark(Placement(matrix).lay_on(part, 1, grid))


def _grid(middle: np.ndarray, around: float) -> Grid:
    pixel = around / PICTURE
    west, north = middle + np.array([-around, around]) / 2
    return Grid(float(west), float(north), pixel, PICTURE, PICTURE)


def _today(
    reference: Reference, middle: np.ndarray, around: float, named: tuple[str, ...] | None = None
) -> np.ndarray:
    """Today's buildings, parcels and streets, with the names of all the streets or just some."""
    grid = _grid(middle, around)
    picture = np.full((PICTURE, PICTURE, 3), WHITE, np.uint8)
    picture[reference.draw_buildings(grid) > 0] = BUILDING_FILL
    for shapes, color in ((reference.parcels, PARCEL), (reference.buildings, BLUE)):
        for shape in shapes:
            for ring in shape:
                _draw_line(picture, ring, grid, color, closed=True)
    names = {}
    for name, line in reference.streets:
        _draw_line(picture, line, grid, STREET, closed=False)
        # Label each street once, where it is nearest to the middle but not under the mark.
        steps = np.linspace(line[:-1], line[1:], 20).reshape(-1, 2)
        away = np.hypot(*(steps - middle).T)
        inside = (away > around * 0.2) & (np.abs(steps - middle).max(axis=1) < around * 0.45)
        if name and inside.any() and (named is None or name in named):
            nearest = min(zip(away[inside], map(tuple, steps[inside])))
            names[name] = min(names.get(name, nearest), nearest)
    for name, (_, spot) in names.items():
        _label(picture, name, grid.to_pixels(np.array(spot)))
    return _mark(picture)


def _draw_line(
    picture: np.ndarray, line: np.ndarray, grid: Grid, color: tuple[int, int, int], closed: bool
) -> None:
    west, south, east, north = grid.bounds
    low, high = line.min(axis=0), line.max(axis=0)
    if low[0] < east and high[0] > west and low[1] < north and high[1] > south:
        pixels = np.round(grid.to_pixels(line) * 16).astype(np.int32)
        cv2.polylines(picture, [pixels], closed, color, 1, cv2.LINE_AA, 4)


def _label(picture: np.ndarray, text: str, at: np.ndarray) -> None:
    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    width = cv2.getTextSize(text, font, size, 1)[0][0]
    x = int(np.clip(at[0] - width / 2, 3, PICTURE - width - 3))
    y = int(np.clip(at[1], 14, PICTURE - 5))
    cv2.putText(picture, text, (x, y), font, size, WHITE, 4, cv2.LINE_AA)
    cv2.putText(picture, text, (x, y), font, size, STREET, 1, cv2.LINE_AA)


def _mark(picture: np.ndarray) -> np.ndarray:
    """A cross on the middle, open in the center so that it doesn't hide what is there."""
    picture = np.ascontiguousarray(picture)
    middle = PICTURE // 2
    for near, far in ((-26, -7), (7, 26)):
        cv2.line(picture, (middle + near, middle), (middle + far, middle), RED, 2, cv2.LINE_AA)
        cv2.line(picture, (middle, middle + near), (middle, middle + far), RED, 2, cv2.LINE_AA)
    return picture


def _read_key_map(atlas: Atlas) -> np.ndarray:
    page = next(page for page in atlas.read_pages() if page.name == atlas.key_map_page)
    with rasterio.open(atlas.scan(page)) as scan:
        return np.moveaxis(scan.read(), 0, 2).copy()


def _key_map_cards(atlas: Atlas, reference: Reference) -> Iterator[str]:
    scan, corners = _read_key_map(atlas), atlas.key_map_corners()
    ground = np.array([reference.corner_ground(corner) for corner in corners])
    placement = Placement.from_points(np.array([corner.scan for corner in corners]), ground)
    for corner, there in zip(corners, ground):
        pictures = [
            ("Key map", _cut_out(scan, corner.scan, placement, KEY_MAP_AROUND)),
            ("Today", _today(reference, there, KEY_MAP_AROUND, corner.streets)),
        ]
        says = _says(corner)
        yield _card("Key map", says, pictures)


def _draw_key_map(atlas: Atlas) -> np.ndarray:
    names = [name for name in atlas.sheet_names() if atlas.is_on_key_map(name)]
    spots = np.array([atlas.key_map_position(name) for name in names])
    scan = _read_key_map(atlas)
    left, top = np.maximum(spots.min(axis=0) - KEY_MAP_MARGIN, 0).astype(int)
    right, bottom = (spots.max(axis=0) + KEY_MAP_MARGIN).astype(int)
    scan = scan[top:bottom, left:right]
    shrink = KEY_MAP_PICTURE / max(scan.shape)
    picture = cv2.resize(scan, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    for name, spot in zip(names, spots):
        x, y = np.round((spot - [left, top]) * shrink).astype(int).tolist()
        cv2.circle(picture, (x, y), 5, RED, -1, cv2.LINE_AA)
        for color, thickness in ((WHITE, 5), (RED, 2)):
            cv2.putText(
                picture,
                name,
                (x + 8, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return picture


def _inset_cards(atlas: Atlas) -> Iterator[str]:
    for name in atlas.sheet_names():
        area = atlas.inset(name)
        if area is None:
            continue
        scan = read_scan(atlas, name)
        shrink = INSET_PICTURE / max(scan.shape)
        picture = cv2.resize(scan, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        cv2.polylines(
            picture, [np.round(area * shrink).astype(np.int32)], True, RED, 3, cv2.LINE_AA
        )
        yield _card(f"Inset {name}", "Its outline on the page", [("1900 scan", picture)])


def _card(
    title: str, says: str, pictures: list[tuple[str, np.ndarray]], moved: float | None = None
) -> str:
    figures = "".join(
        f"<figure>{_image(picture, caption)}"
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        for caption, picture in pictures
    )
    note = "" if moved is None else f"<p>{moved:.1f} m apart on the finished map</p>"
    return (
        f"<article><h3>{html.escape(title)}: {html.escape(says)}</h3>"
        f'<div class="pictures">{figures}</div>{note}</article>'
    )


def _image(picture: np.ndarray, alt: str) -> str:
    in_file_order = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    data = cv2.imencode(".jpg", in_file_order, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
    encoded = base64.b64encode(data).decode("ascii")
    return f'<img alt="{html.escape(alt)}" src="data:image/jpeg;base64,{encoded}" />'
