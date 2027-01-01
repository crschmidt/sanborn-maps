"""Step 4: cut out every cluster of ink that might be a story number.

Most clusters are something else: letters, wall ticks, stove pipes, roof symbols. The reader in
`reader.py` decides which are numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from .city import Box, City
from .colors import brightness_shift
from .equals import STRIP_SHAPE, EqualsSign, find_equals_signs, level_strip
from .images import as_bytes, disk, distance_to_edge, draw_long_lines, shrink, square
from .originals import find_zooms
from .shapes import ring_points
from .trace import load_traced_parts, traced_chunks

CROP_PX = 84  # about 4 meters on the ground, enough for the largest story numbers
INK_DARKNESS = 128
PALE_INK_DARKNESS = 155  # for a second look, in case a number is drawn in paler ink
EQUALS_DARKNESS = (135, 145, 120)  # limits to try for the = in labels such as 1=3
SAME_SIGN_PX = 12
WALL_CLEARANCE_PX = 4  # ink this close to the part's own wall is probably the wall
MIN_MARK_AREA = 8
MAX_MARK_LENGTH = 62  # longer than any single digit
JOIN_REACH_PX = 7  # marks this close together make one number, such as 2 and ½ and B
NARROW_REACH_PX = 3  # the same, for a second look at a cluster in crowded lettering
CROWDED_LENGTH = 46  # a longer cluster may be a number run together with something else
MAX_NARROW_LENGTH = 64  # of a cluster in that second look. 4B and its dot can be over 46
MIN_LINE_PX = 70  # a straight line this long is no part of a number
MIN_BOX_SIDE_PX = 36  # the same for elevators and hatches, whose boxes often touch the number
LINE_WIDTH_PX = 5
OVERHANG_PX = 14  # how far a mark may reach past the part's own wall
MIN_MARK_INSIDE = 0.5  # share of such a mark that lies inside
MIN_SHARE = 0.25  # of a cluster that lies across two parts, for a part to get it too
MIN_FIGURE_LENGTH = 17
MIN_FIGURE_AREA = 45
WINDOW_MARGIN_PX = 4
STORED_SCALE = 200  # crops run from 0 to 1 but are stored as whole numbers up to this
PROCESSES = 4


@dataclass
class Figures:
    """Possible story numbers. All arrays have one entry per cluster of ink.

    Parts on a sheet of half the usual scale are looked at half size, which `zoom` notes as 2.
    Then every number is about as large as on any other sheet.
    """

    part: np.ndarray  # the part's place in its chunk's list
    center: np.ndarray  # (x, y) in map pixels
    zoom: np.ndarray  # map pixels for each pixel of the next three
    strict: np.ndarray  # found by a wall or a box, whose bits look like a 1
    second_choice: np.ndarray  # in paler ink, or mostly in the part next door
    wall_distance: np.ndarray  # pixels from the part's nearest wall
    part_area: np.ndarray  # square pixels
    crops: np.ndarray  # how dark each pixel is, 0 to STORED_SCALE

    @classmethod
    def load(cls, city: City, chunk: int) -> Figures:
        with np.load(_figures_path(city, chunk)) as file:
            return cls(**file)

    def save(self, city: City, chunk: int) -> None:
        _save_arrays(self, _figures_path(city, chunk))


@dataclass
class EqualsLabels:
    """Labels such as 1=3. All arrays have one entry per label."""

    part: np.ndarray
    center: np.ndarray  # (x, y) in map pixels
    angle: np.ndarray  # degrees clockwise. The label may also run the opposite way.
    strips: np.ndarray  # the label turned level, 0 to STORED_SCALE

    @staticmethod
    def exist(city: City, chunk: int) -> bool:
        return _equals_path(city, chunk).exists()

    @classmethod
    def load(cls, city: City, chunk: int) -> EqualsLabels:
        with np.load(_equals_path(city, chunk)) as file:
            return cls(**file)

    @classmethod
    def joined(cls, groups: list[EqualsLabels]) -> EqualsLabels:
        return cls(
            *(
                np.concatenate([getattr(group, field.name) for group in groups])
                for field in fields(cls)
            )
        )

    def save(self, city: City, chunk: int) -> None:
        _save_arrays(self, _equals_path(city, chunk))


def _save_arrays(arrays: Figures | EqualsLabels, path: Path) -> None:
    """Write a file in one move, since a rerun skips the windows that have one."""
    unfinished = path.with_name(path.name + ".tmp")
    with open(unfinished, "wb") as file:
        np.savez_compressed(file, **vars(arrays))
    unfinished.replace(path)


def _figures_path(city: City, chunk: int):
    return city.work / "figures" / f"{chunk}.npz"


def _equals_path(city: City, chunk: int):
    return city.work / "figures" / f"{chunk}-equals.npz"


@dataclass
class _Figure:
    center: tuple[float, float]
    wall_distance: float
    part_area: float
    crop: np.ndarray
    strict: bool  # see Figures
    second_choice: bool


def _find_figures(
    brightness: np.ndarray,
    corner: tuple[int, int],
    outline: Polygon,
    crowded: bool,
    pale: bool = False,
) -> list[_Figure]:
    """Find the clusters of ink inside one part. `corner` is where the picture lies on the map.

    In a `crowded` city, numbers are often written across a wall or run into other lettering. So
    marks that are mostly inside count whole, and long clusters are also cut into closer ones.
    """
    margin = OVERHANG_PX if crowded else 2
    rings = [points - corner for points in ring_points(outline)]
    left, top = np.maximum(np.floor(rings[0].min(axis=0)).astype(int) - margin, 0)
    right, bottom = np.ceil(rings[0].max(axis=0)).astype(int) + margin + 1
    view = brightness[top:bottom, left:right]
    if min(view.shape) < 8:
        return []
    inside = np.zeros(view.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(ring - (left, top)).astype(np.int32) for ring in rings], 1)
    # A border of zeros makes the image's own edge count as a wall.
    padded = np.pad(inside, 1)
    clear_of_wall = cv2.erode(padded, square(3), iterations=WALL_CLEARANCE_PX)[1:-1, 1:-1] > 0
    wall_distance = distance_to_edge(padded)[1:-1, 1:-1]

    ink = view < (PALE_INK_DARKNESS if pale else INK_DARKNESS)
    marks = _small_marks(ink & clear_of_wall)
    if crowded:
        marks |= _marks_mostly_inside(ink, clear_of_wall)
    darkness = np.clip((165 - view) / 110, 0, 1).astype(np.float32)

    def cut_out(marks: np.ndarray, reach: int, longest: int, strict: bool = False) -> np.ndarray:
        """Add each cluster to `figures`. Returns the marks in clusters that look crowded."""
        clusters, count = ndi.label(cv2.dilate(as_bytes(marks), disk(reach)), np.ones((3, 3)))
        clusters = np.where(marks, clusters, 0)
        in_long_ones = np.zeros(marks.shape, bool)
        for cluster, where in enumerate(ndi.find_objects(clusters, count), start=1):
            if where is None:
                continue
            pixels = clusters[where] == cluster
            length = max(pixels.shape)
            if length > CROWDED_LENGTH:
                in_long_ones[where] |= pixels
            if not MIN_FIGURE_LENGTH <= length <= longest or pixels.sum() < MIN_FIGURE_AREA:
                continue
            rows, columns = where
            x = (columns.start + columns.stop) / 2
            y = (rows.start + rows.stop) / 2
            figures.append(
                _Figure(
                    center=(x + left + corner[0], y + top + corner[1]),
                    wall_distance=float(wall_distance[int(y), int(x)]),
                    part_area=float(inside.sum()),
                    crop=_centered_crop(
                        np.where(pixels, darkness[where], 0), where, int(x), int(y)
                    ),
                    strict=strict,
                    second_choice=pale,
                )
            )
        return in_long_ones

    figures: list[_Figure] = []
    in_long_ones = cut_out(marks, JOIN_REACH_PX, longest=CROP_PX)
    if not crowded:
        return figures
    on_lines = _marks_on_lines(ink, clear_of_wall, MIN_LINE_PX)
    cut_out(on_lines, JOIN_REACH_PX, longest=CROP_PX)
    on_boxes = _marks_on_lines(ink, clear_of_wall, MIN_BOX_SIDE_PX)
    cut_out(on_boxes, JOIN_REACH_PX, longest=CROP_PX, strict=True)
    cut_out(in_long_ones, NARROW_REACH_PX, longest=MAX_NARROW_LENGTH)
    return figures


def _find_crossing_figures(
    brightness: np.ndarray, outlines: list[Polygon], pale: bool
) -> list[tuple[int, _Figure]]:
    """Find the clusters that lie across the outlines of parts, or right beside them.

    The front of a building can be traced as a part of its own, and so can a green room. Where no
    wall lies between, the story number is often written across both, and each part on its own
    has only half of it. So look at the whole picture here, and keep clusters apart only where
    there is a line in ink. Every part with a fair share of the cluster gets it.
    """
    ink = as_bytes(brightness < (PALE_INK_DARKNESS if pale else INK_DARKNESS))
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    is_mark = (stats[:, 4] >= MIN_MARK_AREA) & (stats[:, 2:4].max(axis=1) <= MAX_MARK_LENGTH)
    is_mark[0] = False
    marks = is_mark[pieces]
    lines = (ink > 0) & ~marks

    owner = np.zeros(brightness.shape, np.float32)  # part 0 is 1 here, and so on
    for part, outline in enumerate(outlines, start=1):
        cv2.fillPoly(owner, [np.round(r).astype(np.int32) for r in ring_points(outline)], part)
    around = square(2 * WALL_CLEARANCE_PX + 1)
    by_a_wall = cv2.erode(owner, around) != cv2.dilate(owner, around)

    joined = (cv2.dilate(as_bytes(marks), disk(JOIN_REACH_PX)) > 0) & ~lines
    clusters, count = ndi.label(joined, np.ones((3, 3)))
    clusters[~marks] = 0
    darkness = np.clip((165 - brightness) / 110, 0, 1).astype(np.float32)
    found = []
    for cluster, where in enumerate(ndi.find_objects(clusters, count), start=1):
        if where is None:
            continue
        pixels = clusters[where] == cluster
        area = pixels.sum()
        if not MIN_FIGURE_LENGTH <= max(pixels.shape) <= CROP_PX or area < MIN_FIGURE_AREA:
            continue
        if not by_a_wall[where][pixels].any():
            continue
        owners, shares = np.unique(owner[where][pixels], return_counts=True)
        if shares[owners > 0].sum() < MIN_MARK_INSIDE * area:
            continue
        rows, columns = where
        x, y = (columns.start + columns.stop) / 2, (rows.start + rows.stop) / 2
        crop = _centered_crop(np.where(pixels, darkness[where], 0), where, int(x), int(y))
        for part, share in zip(owners.astype(int) - 1, shares / area):
            if part < 0 or share < MIN_SHARE:
                continue
            outline = outlines[part]
            figure = _Figure(
                center=(x, y),
                wall_distance=outline.boundary.distance(shapely.Point(x, y)),
                part_area=outline.area,
                crop=crop,
                strict=True,
                second_choice=pale or share < 0.5,
            )
            found.append((part, figure))
    return found


def _small_marks(ink: np.ndarray) -> np.ndarray:
    """Drop specks, and lines too long to be part of a digit."""
    marks, count = ndi.label(ink, np.ones((3, 3)))
    keep = np.zeros(count + 1, bool)
    for mark, where in enumerate(ndi.find_objects(marks), start=1):
        pixels = marks[where] == mark
        keep[mark] = pixels.sum() >= MIN_MARK_AREA and max(pixels.shape) <= MAX_MARK_LENGTH
    return keep[marks]


def _marks_mostly_inside(ink: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Whole marks, even where they touch or cross the wall."""
    marks, count = ndi.label(ink, np.ones((3, 3)))
    area = np.bincount(marks.ravel(), minlength=count + 1)
    area_inside = np.bincount(marks[inside], minlength=count + 1)
    length = np.zeros(count + 1, int)
    for mark, (rows, columns) in enumerate(ndi.find_objects(marks), start=1):
        length[mark] = max(rows.stop - rows.start, columns.stop - columns.start)
    keep = (area >= MIN_MARK_AREA) & (length <= MAX_MARK_LENGTH)
    keep &= area_inside >= MIN_MARK_INSIDE * area
    keep[0] = False
    return keep[marks]


def _marks_on_lines(ink: np.ndarray, inside: np.ndarray, min_length: int) -> np.ndarray:
    """Marks that touch a straight line of at least this length, without the line.

    A stable has a large X across it, which often runs through its story number. Elevators are
    drawn as small boxes beside it.
    """
    longest_mark = max(MAX_MARK_LENGTH, min_length)
    pieces, _ = ndi.label(ink, np.ones((3, 3)))
    with_line = np.zeros(pieces.max() + 1, bool)
    for piece, (rows, columns) in enumerate(ndi.find_objects(pieces), start=1):
        with_line[piece] = max(rows.stop - rows.start, columns.stop - columns.start) > longest_mark
    lined = with_line[pieces] & inside
    lines = draw_long_lines(lined, min_length, LINE_WIDTH_PX, max_drawn_before=0.6)
    marks = _small_marks(lined & (lines == 0))
    # Take back the bits of the number that the line covered.
    return lined & (cv2.dilate(as_bytes(marks), disk(LINE_WIDTH_PX)) > 0)


def _centered_crop(darkness: np.ndarray, where: tuple[slice, slice], x: int, y: int) -> np.ndarray:
    """Put a cluster in the middle of an empty square. It is never larger than the square."""
    crop = np.zeros((CROP_PX, CROP_PX), np.float32)
    top = where[0].start - y + CROP_PX // 2
    left = where[1].start - x + CROP_PX // 2
    height, width = darkness.shape
    crop[top : top + height, left : left + width] = darkness
    return crop


def _find_equals_labels(brightness: np.ndarray, outlines: list[Polygon]) -> EqualsLabels:
    """The labels inside the given outlines, which are in pixels of the picture."""
    # The strokes of a = are thin. One limit may break them, and another run them together.
    signs: list[EqualsSign] = []
    for darkness_limit in EQUALS_DARKNESS:
        ink = as_bytes(brightness < darkness_limit)
        _, marks, stats, middles = cv2.connectedComponentsWithStats(ink, connectivity=8)
        for sign in find_equals_signs(marks, stats, middles):
            if all(np.hypot(*(sign.middle - known.middle)) > SAME_SIGN_PX for known in signs):
                signs.append(sign)
    centers = np.array([sign.middle for sign in signs]).reshape(-1, 2)
    found, parts = shapely.STRtree(outlines).query(shapely.points(centers), "within")
    strips = np.zeros((len(found), *STRIP_SHAPE), np.uint8)
    for row, label in enumerate(found):
        x, y = np.maximum(signs[label].middle.astype(int) - STRIP_SHAPE[1], 0)
        around = brightness[y : y + 2 * STRIP_SHAPE[1], x : x + 2 * STRIP_SHAPE[1]]
        darkness = np.clip((165 - around) / 110, 0, 1).astype(np.float32)
        sign = replace(signs[label], middle=signs[label].middle - (x, y))
        strips[row] = level_strip(darkness, sign) * STORED_SCALE
    return EqualsLabels(
        part=parts,
        center=centers[found],
        angle=np.array([np.degrees(signs[label].angle) for label in found]),
        strips=strips,
    )


def _find_chunk_figures(city: City, chunk: int) -> int:
    cv2.setNumThreads(1)
    outlines = [part.outline for part in load_traced_parts(city, chunk)]
    found: list[tuple[int, int, _Figure]] = []
    labels: list[EqualsLabels] = []
    if outlines:
        box = Box.around(outlines, WINDOW_MARGIN_PX)
        image = city.read_map(box)
        full_size = image.astype(np.float32).mean(axis=2) + brightness_shift(image, city.colors)
        middles = shapely.get_coordinates(shapely.point_on_surface(outlines))
        zooms = find_zooms(city, middles)
        for zoom in np.unique(zooms).tolist():
            members = np.flatnonzero(zooms == zoom)
            brightness = shrink(full_size, zoom)
            to_picture = [1 / zoom, 0, 0, 1 / zoom, -box.left / zoom, -box.top / zoom]
            shrunk = [affine_transform(outlines[part], to_picture) for part in members]
            for part, outline in zip(members, shrunk):
                for pale in (False, True) if city.crowded else (False,):
                    for figure in _find_figures(brightness, (0, 0), outline, city.crowded, pale):
                        found.append((part, zoom, figure))
            if city.crowded:
                for pale in (False, True):
                    for part, figure in _find_crossing_figures(brightness, shrunk, pale):
                        found.append((members[part], zoom, figure))
                group = _find_equals_labels(brightness, shrunk)
                group.part = members[group.part]
                group.center = group.center * zoom + (box.left, box.top)
                labels.append(group)
        if city.crowded:
            EqualsLabels.joined(labels).save(city, chunk)
    figures = [figure for _, _, figure in found]
    crops = [(figure.crop * STORED_SCALE).astype(np.uint8) for figure in figures]
    centers = [np.multiply(figure.center, zoom) + (box.left, box.top) for _, zoom, figure in found]
    Figures(
        part=np.array([part for part, _, _ in found], int),
        center=np.array(centers, np.float32).reshape(-1, 2),
        zoom=np.array([zoom for _, zoom, _ in found], int),
        strict=np.array([figure.strict for figure in figures], bool),
        second_choice=np.array([figure.second_choice for figure in figures], bool),
        wall_distance=np.array([figure.wall_distance for figure in figures], np.float32),
        part_area=np.array([figure.part_area for figure in figures], np.float32),
        crops=np.array(crops, np.uint8).reshape(-1, CROP_PX, CROP_PX),
    ).save(city, chunk)
    return len(found)


def find_city_figures(city: City) -> None:
    (city.work / "figures").mkdir(exist_ok=True)
    chunks = [chunk for chunk in traced_chunks(city) if not _figures_path(city, chunk).exists()]
    with Pool(PROCESSES) as pool:
        count = sum(pool.imap_unordered(partial(_find_chunk_figures, city), chunks))
    print(f"found {count} clusters of ink")
