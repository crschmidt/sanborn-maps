"""What is known about the sheets that the map was joined from: how each was turned and scaled.

Lettering is nearly upright on its own sheet. It is also the same size on every sheet, so on the
map it is twice as large where a sheet was drawn at half the usual scale.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from rasterio.warp import transform_geom

from .city import City


@lru_cache(maxsize=2)
def _read_sheets(path: Path, crs: str) -> tuple[shapely.STRtree, list[dict]]:
    features = json.loads(path.read_text())["features"]
    outlines = [
        shapely.geometry.shape(transform_geom("EPSG:4326", crs, feature["geometry"]))
        for feature in features
    ]
    return shapely.STRtree(outlines), [feature["properties"] for feature in features]


def _look_up(city: City, centers: np.ndarray, name: str, unknown: float) -> np.ndarray:
    """A property of the sheet at each place, given in map pixels."""
    values = np.full(len(centers), unknown, np.float32)
    if city.sheet_outlines and len(centers):
        tree, sheets = _read_sheets(city.folder / city.sheet_outlines, city.crs)
        east = city.origin_x + centers[:, 0] * city.pixel_m
        north = city.origin_y - centers[:, 1] * city.pixel_m
        places, found = tree.query(shapely.points(east, north), "intersects")
        values[places] = np.array([sheet.get(name, unknown) for sheet in sheets])[found]
    return values


def find_sheet_turns(city: City, centers: np.ndarray) -> np.ndarray:
    """How far the sheet at each place was turned, in degrees counterclockwise. 0 if unknown."""
    return _look_up(city, centers, "turn", 0)


def find_zooms(city: City, centers: np.ndarray) -> np.ndarray:
    """How many times larger than usual the sheet at each place is drawn on the map: 1 or more."""
    scales = _look_up(city, centers, "scale", city.pixel_m)
    return np.maximum(np.round(scales / city.pixel_m), 1).astype(int)
