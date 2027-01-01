"""Step 2: outline every building part in the map.

Each window is traced on its own, so several can run at once:

1. Sort the pixels into ink, paper and building colors (`colors`).
2. Find the pixels that belong to buildings (`footprints`).
3. Find the walls inside them (`partitions`).
4. Split the buildings along those walls (`regions`).
5. Turn the pixel edges into straight walls (`walls`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import shapely
import shapely.affinity
from rasterio.features import shapes as outline_shapes
from scipy import ndimage as ndi
from shapely.geometry import Polygon, shape
from skimage.segmentation import watershed

from .boxes import absorb_boxes
from .city import Box, City, load_pickle, save_pickle
from .colors import CAMBRIDGE, ColorLayers, ColorLimits, sort_colors, spread_material
from .crosses import MIN_STROKE, find_crosses
from .footprints import find_footprints
from .images import as_bytes, fill_from_nearest, shrink
from .materials import Material
from .originals import find_zooms
from .partitions import find_partitions
from .plan import SHRINK, Plan, chunk_at, planned_chunks
from .regions import CROWDED_WALL_REACH, WALL_REACH, split_into_parts
from .shapes import largest_polygon
from .walls import straighten

WINDOW_MARGIN_PX = 48
MIN_BRICK_RIM = 0.1  # share of a part
MAX_BOX_M2 = 14  # an elevator or a skylight, as drawn on a sheet of the usual scale
MAX_IRON_FRONT_M = 2.5  # a narrower gray strip along a building is its front
MIN_SMALL_STROKE = 50  # of the X across a stable, on a sheet of half the usual scale
ZOOM_CHECK_PX = 200  # how finely to look for sheets of another scale in a window
PROCESSES = 4  # each needs up to about 2 GB of memory


@dataclass
class TracedPart:
    material: Material
    outline: Polygon  # in map pixels


def parts_folder(city: City) -> Path:
    return city.work / "parts"


def load_traced_parts(city: City, chunk: int) -> list[TracedPart]:
    return load_pickle(parts_folder(city) / f"{chunk}.pkl")


def traced_chunks(city: City) -> list[int]:
    """Every traced chunk. The order is fixed so that repeat runs give the same result."""
    return sorted((int(path.stem) for path in parts_folder(city).glob("*.pkl")), key=str)


def trace_image(
    image: np.ndarray,
    is_ours: Callable[[np.ndarray, int], np.ndarray],
    extra_walls: Sequence[Sequence[Sequence[int]]] = (),
    limits: ColorLimits = CAMBRIDGE,
    join_unwalled: bool = False,
    crowded: bool = False,
    zoom: int = 1,
) -> list[TracedPart]:
    """Trace the buildings in an RGB image. Outlines are in pixels of that image.

    `zoom` is how many times larger than usual its sheet is drawn. Dashes are told from lettering,
    and rooms from scraps, by their size. So walls are looked for in a copy of the usual size. The
    outside of each building still comes from the full picture, which has sharper corners.
    """
    colors = sort_colors(image, limits)
    buildings = find_footprints(colors, is_ours)
    if not buildings.any():
        return []
    material = spread_material(colors.material, buildings)
    wall_reach = CROWDED_WALL_REACH if crowded else WALL_REACH
    if zoom == 1:
        walls = find_partitions(_wall_ink(colors, crowded), buildings, extra_walls)
        parts = split_into_parts(buildings, material, walls, join_unwalled, wall_reach)
    else:
        small_buildings = shrink(as_bytes(buildings), zoom) > 0
        small_material = shrink(material, zoom, cv2.INTER_NEAREST)
        small_material = np.where(small_buildings, fill_from_nearest(small_material), 0)
        ink = _wall_ink(sort_colors(shrink(image, zoom), limits), crowded, MIN_SMALL_STROKE)
        small_walls = [np.floor_divide(wall, zoom) for wall in extra_walls]
        walls = find_partitions(ink, small_buildings, small_walls)
        parts = split_into_parts(small_buildings, small_material, walls, join_unwalled, wall_reach)
        parts = _enlarge_parts(parts, buildings, zoom)

    main_material = _main_materials(parts, material, crowded)
    traced = []
    for number, outline in sorted(straighten(_pixel_outlines(parts)).items()):
        if outline.is_empty:
            continue
        traced.append(TracedPart(main_material[number], largest_polygon(outline)))
    return traced


def _wall_ink(colors: ColorLayers, crowded: bool, min_stroke: int = MIN_STROKE) -> np.ndarray:
    """The ink to look for walls in.

    The volumes of a `crowded` city were not all scanned alike. In some, thin walls are so pale
    that only specks of them are as dark as ink.
    """
    if crowded:
        return colors.ink_with_faint_lines & ~find_crosses(colors.faint, min_stroke)
    return colors.ink


def _enlarge_parts(parts: np.ndarray, buildings: np.ndarray, zoom: int) -> np.ndarray:
    """Bring an image of numbered parts back to full size, and out to the edges of the buildings.

    A small stable is cut up so finely by its X that no piece of it counts as a part. Any building
    left without parts becomes a single one.
    """
    large = np.kron(parts, np.ones((zoom, zoom), parts.dtype))
    seeds = np.zeros(buildings.shape, parts.dtype)
    seeds[: large.shape[0], : large.shape[1]] = large
    parts = watershed(np.zeros(buildings.shape, np.uint8), seeds, mask=buildings)
    missing, _ = ndi.label(buildings & (parts == 0))
    return np.where(missing > 0, missing + parts.max(), parts).astype(np.int32)


def _main_materials(parts: np.ndarray, material: np.ndarray, crowded: bool) -> list[Material]:
    """The most common material in each numbered part.

    In a `crowded` city, green with a pink rim is a brick building that holds a fire hazard.
    """
    kinds = len(Material) + 1
    count = parts.max() + 1
    pixels = np.bincount((parts * kinds + material).ravel(), minlength=count * kinds)
    pixels = pixels.reshape(count, kinds)[:, 1:]
    main = pixels.argmax(axis=1) + 1
    if crowded:
        brick_share = pixels[:, Material.BRICK - 1] / np.maximum(pixels.sum(axis=1), 1)
        main[(main == Material.SPECIAL) & (brick_share > MIN_BRICK_RIM)] = Material.BRICK
    return [Material(kind) for kind in main]


def _pixel_outlines(parts: np.ndarray) -> dict[int, Polygon]:
    """The outline of each numbered part, along pixel edges. Stray fragments are dropped."""
    outlines: dict[int, Polygon] = {}
    for geometry, number in outline_shapes(parts, mask=parts > 0):
        outline, number = shape(geometry), int(number)
        if number not in outlines or outline.area > outlines[number].area:
            outlines[number] = outline
    return outlines


def _patch_owner_test(plan: Plan, chunk: int, box: Box) -> Callable[[np.ndarray, int], np.ndarray]:
    """Make the test for which patches in a window belong to its chunk.

    The plan was made on a small, rough copy of the map, so a patch found at full size may cover
    several planned ones. The planned patch it overlaps most decides.
    """
    left, top = plan.corner
    height, width = plan.patches.shape
    rows = np.clip((np.arange(box.height) + box.top - top) // SHRINK, 0, height - 1)
    columns = np.clip((np.arange(box.width) + box.left - left) // SHRINK, 0, width - 1)
    small = plan.patches[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    planned = small[np.ix_(rows - rows[0], columns - columns[0])]

    def is_ours(patches: np.ndarray, count: int) -> np.ndarray:
        ours = np.zeros(count + 1, bool)
        for patch, where in enumerate(ndi.find_objects(patches), start=1):
            overlapping = planned[where][patches[where] == patch]
            overlapping = overlapping[overlapping > 0]
            if len(overlapping):
                ours[patch] = plan.owners[np.bincount(overlapping).argmax()] == chunk
            else:
                middle_x = (where[1].start + where[1].stop) // 2 + box.left
                middle_y = (where[0].start + where[0].stop) // 2 + box.top
                ours[patch] = chunk_at(middle_x, middle_y) == chunk
        return ours

    return is_ours


def trace_chunk(city: City, chunk: int) -> int:
    """Trace one chunk of the plan and save its parts. Returns how many it found."""
    plan = Plan.around_chunk(city, chunk, WINDOW_MARGIN_PX)
    box = plan.windows[chunk].grown(WINDOW_MARGIN_PX)
    corner = (box.left, box.top)
    extra_walls = [np.subtract(wall, corner) for wall in city.read_data("extra_walls.json", [])]
    is_ours = _patch_owner_test(plan, chunk, box)
    image = city.read_map(box)
    found = []
    for zoom in _zooms_in(city, box):
        traced = trace_image(
            image,
            is_ours,
            extra_walls,
            city.colors,
            city.join_unwalled_parts,
            city.crowded,
            zoom,
        )
        # Where sheets of two scales meet, each building is taken at the scale of its own sheet.
        middles = shapely.get_coordinates(shapely.point_on_surface([p.outline for p in traced]))
        zooms = find_zooms(city, middles.reshape(-1, 2) + corner)
        traced = [part for part, own in zip(traced, zooms) if own == zoom]
        found += _without_boxes(city, traced, zoom) if city.crowded else traced
    parts = [
        TracedPart(part.material, shapely.affinity.translate(part.outline, *corner))
        for part in found
    ]
    save_pickle(parts, parts_folder(city) / f"{chunk}.pkl")
    return len(parts)


def _without_boxes(city: City, parts: list[TracedPart], zoom: int) -> list[TracedPart]:
    max_area = MAX_BOX_M2 / city.square_meters(1) * zoom**2
    max_front = MAX_IRON_FRONT_M / city.pixel_m * zoom
    is_iron = [part.material == Material.IRON for part in parts]
    outlines = absorb_boxes([part.outline for part in parts], max_area, is_iron, max_front)
    return [
        TracedPart(part.material, outline)
        for part, outline in zip(parts, outlines)
        if outline is not None
    ]


def _zooms_in(city: City, box: Box) -> list[int]:
    x, y = np.meshgrid(
        np.arange(box.left, box.right, ZOOM_CHECK_PX), np.arange(box.top, box.bottom, ZOOM_CHECK_PX)
    )
    return np.unique(find_zooms(city, np.c_[x.ravel(), y.ravel()])).tolist()


def _trace_one(city: City, chunk: int) -> tuple[int, int, float]:
    cv2.setNumThreads(1)  # the processes already keep the computer busy
    start = time.time()
    return chunk, trace_chunk(city, chunk), time.time() - start


def trace_city(city: City, chunks: Sequence[int] | None = None) -> None:
    """Trace the chunks that haven't been yet, or trace the given ones again."""
    if chunks is None:
        done = set(traced_chunks(city))
        chunks = [chunk for chunk in planned_chunks(city) if chunk not in done]
    total = 0
    with Pool(PROCESSES, maxtasksperchild=20) as pool:
        results = pool.imap_unordered(partial(_trace_one, city), chunks)
        for finished, (chunk, count, seconds) in enumerate(results, start=1):
            total += count
            if finished % 10 == 0 or finished == len(chunks):
                print(
                    f"{finished} of {len(chunks)} windows, {total} parts"
                    f" (chunk {chunk} took {seconds:.0f} s)",
                    flush=True,
                )
