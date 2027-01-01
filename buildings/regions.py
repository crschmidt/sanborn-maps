"""Split building footprints into parts along their walls, then tidy up the pieces."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from .images import as_bytes, distance_to_edge, largest_in_each_label, square
from .materials import Material
from .shapes import DisjointSets

# Sizes are in pixels. At 5 cm per pixel, 400 square pixels is one square meter.
MIN_SEED_AREA = 500
MIN_SEED_RADIUS = 7
MIN_PART_AREA = 900
MIN_PART_RADIUS = 9
STRIP_RADIUS = 22  # a long part narrower than this each side of its middle may be a sliver
STRIP_STRETCH = 10  # how many times its radius squared a strip's area must be
WALL_REACH = 5  # a border's wall is looked for in a strip this wide
CROWDED_WALL_REACH = 13  # where colors are printed a little off their ink lines
MIN_WALL_SHARE = 0.35  # a border with less ink than this is not a wall
MIN_TRIANGLE_FILL = 0.8  # share of its smallest surrounding triangle that a triangle fills

Border = tuple[np.ndarray, np.ndarray]  # rows and columns of the pixels on one side of it


def split_into_parts(
    buildings: np.ndarray,
    material: np.ndarray,
    walls: np.ndarray,
    join_unwalled: bool = False,
    wall_reach: int = WALL_REACH,
) -> np.ndarray:
    """An image with a number for each building part, and 0 outside the buildings.

    Pieces with no wall between them are joined if one is a thin strip, or always if
    `join_unwalled` is set.
    """
    if wall_reach > WALL_REACH:
        # A green room in a brick building has a pink rim inside the walls. Only walls end it.
        material = np.where(material == Material.SPECIAL, Material.BRICK, material)
    parts = _grow_from_seeds(buildings, _open_areas(buildings, material, walls))
    return _merge_parts(parts, walls, join_unwalled, wall_reach)


def _open_areas(buildings: np.ndarray, material: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Number the areas that walls or a change of material separate."""
    open_floor = buildings & (cv2.dilate(walls, square(2)) == 0)
    areas = np.zeros(buildings.shape, np.int32)
    total = 0
    for kind in Material:
        labels, count = ndi.label(open_floor & (material == kind))
        labels[labels > 0] += total
        areas += labels
        total += count
    return areas


def _grow_from_seeds(buildings: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Drop the tiny areas, then let the rest grow until they meet over the walls."""
    count = areas.max() + 1
    size = np.bincount(areas.ravel(), minlength=count)
    radius = largest_in_each_label(distance_to_edge(areas > 0), areas, count)
    is_seed = (size > MIN_SEED_AREA) & (radius > MIN_SEED_RADIUS)
    is_seed[0] = False
    new_number = np.zeros(count, np.int32)
    new_number[is_seed] = np.arange(1, is_seed.sum() + 1)
    seeds = new_number[areas]
    return watershed(distance_to_edge(seeds == 0), seeds, mask=buildings)


def _find_borders(parts: np.ndarray) -> dict[tuple[int, int], Border]:
    """The pixels along the border of each pair of touching parts, keyed by their numbers."""
    pieces = defaultdict(list)
    side_by_side = parts[:, :-1], parts[:, 1:]
    above_and_below = parts[:-1], parts[1:]
    for one, other in (side_by_side, above_and_below):
        rows, columns = np.nonzero((one != other) & (one > 0) & (other > 0))
        pairs = np.sort(np.c_[one[rows, columns], other[rows, columns]], axis=1)
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        rows, columns, pairs = rows[order], columns[order], pairs[order]
        unique_pairs, starts = np.unique(pairs, axis=0, return_index=True)
        for pair, pair_rows, pair_columns in zip(
            unique_pairs, np.split(rows, starts[1:]), np.split(columns, starts[1:])
        ):
            pieces[int(pair[0]), int(pair[1])].append((pair_rows, pair_columns))
    return {pair: tuple(map(np.concatenate, zip(*found))) for pair, found in pieces.items()}


def _find_triangles(parts: np.ndarray, area: np.ndarray) -> set[int]:
    triangles = set()
    for part, where in enumerate(ndi.find_objects(parts), start=1):
        outlines, _ = cv2.findContours(
            as_bytes(parts[where] == part), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        outline = max(outlines, key=len)
        if len(outline) > 30:
            triangle_area, _ = cv2.minEnclosingTriangle(outline)
            if area[part] / max(triangle_area, 1) > MIN_TRIANGLE_FILL:
                triangles.add(part)
    return triangles


def _merge_parts(
    parts: np.ndarray, walls: np.ndarray, join_unwalled: bool, wall_reach: int
) -> np.ndarray:
    """Join up pieces that the map doesn't mean as separate parts."""
    count = parts.max() + 1
    area = np.bincount(parts.ravel(), minlength=count)
    whole_numbers = parts.astype(np.float32)
    away_from_borders = cv2.erode(whole_numbers, np.ones((3, 3))) == cv2.dilate(
        whole_numbers, np.ones((3, 3))
    )
    radius = largest_in_each_label(distance_to_edge(away_from_borders), parts, count)

    borders = _find_borders(parts)
    thick_walls = cv2.dilate(walls, square(wall_reach))
    wall_share = {pair: thick_walls[border].mean() for pair, border in borders.items()}
    border_length: dict[int, dict[int, int]] = defaultdict(dict)
    for (one, other), (rows, _) in borders.items():
        border_length[one][other] = border_length[other][one] = len(rows)
    merged = DisjointSets(count)

    # A big X across a building marks a stable. It cuts the building into triangles.
    triangles = _find_triangles(parts, area)
    for triangle in sorted(triangles):
        touching = [part for part in border_length[triangle] if part in triangles]
        if len(touching) >= 2:
            for part in touching:
                merged.join(part, into=triangle)

    for part in np.argsort(area[1:]) + 1:
        neighbors = border_length[part]
        # Only long strips. Small square boxes, such as porches, are real parts.
        is_strip = radius[part] < STRIP_RADIUS and area[part] > STRIP_STRETCH * radius[part] ** 2
        if join_unwalled or is_strip:
            for neighbor in neighbors:
                pair = (min(part, neighbor), max(part, neighbor))
                if wall_share[pair] < MIN_WALL_SHARE:
                    merged.join(part, into=neighbor)
        too_small = area[part] < MIN_PART_AREA or radius[part] < MIN_PART_RADIUS
        if too_small and merged.find(part) == part and neighbors:
            merged.join(part, into=max(neighbors, key=neighbors.get))

    group = np.array([merged.find(part) for part in range(count)])
    _, new_number = np.unique(group, return_inverse=True)
    return new_number.reshape(-1).astype(np.int32)[parts]
