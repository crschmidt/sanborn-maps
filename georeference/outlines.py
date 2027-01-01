"""The outline of each sheet's part of the joined map, its turn and its scale, as GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import shapely
from affine import Affine
from rasterio.features import shapes
from rasterio.warp import transform_geom
from shapely.geometry import MultiPolygon, mapping, shape

from .ground import Placement

LEAST_PIECE = 10  # square meters. Smaller pieces of a sheet are left out.
SMOOTHING = 2  # pixels. This moves the lines about a meter at most.
GEOJSON_CRS = "EPSG:4326"  # longitude and latitude, as the format requires
DECIMALS = 7  # of a degree, which is about a centimeter


def outline_sheets(
    areas: np.ndarray, names: list[str], to_ground: Affine
) -> dict[str, MultiPolygon]:
    """The part of the map that comes from each sheet. ``areas`` numbers the sheets from 1.

    A sheet can have several pieces, where another sheet covers its middle.
    """
    owners, pieces = [], []
    for piece, number in shapes(areas, mask=areas > 0, transform=to_ground):
        polygon = shape(piece)
        if polygon.area >= LEAST_PIECE:
            owners.append(names[int(number) - 1])
            pieces.append(polygon)
    # Leave out the steps around the pixels. Neighbors keep the same line between them, but only
    # if both have every point on it, so first put back the ones along the straight stretches.
    pixel = abs(to_ground.a)
    smooth = shapely.coverage_simplify(
        list(shapely.segmentize(pieces, pixel)), tolerance=SMOOTHING * pixel
    )
    return {
        name: MultiPolygon([piece for owner, piece in zip(owners, smooth) if owner == name])
        for name in names
        if name in owners
    }


def save_outlines(
    path: Path, outlines: dict[str, MultiPolygon], placements: dict[str, Placement], crs: str
) -> None:
    """Each outline gets its sheet's turn to fit the map, in degrees counterclockwise, and its
    scale, in meters for each scan pixel."""
    lines = []
    for name, outline in outlines.items():
        outward = shapely.orient_polygons(outline)
        geometry = transform_geom(crs, GEOJSON_CRS, mapping(outward), precision=DECIMALS)
        placement = placements[name]
        properties = {
            "sheet": name,
            "turn": round(placement.turn, 1),
            "scale": round(placement.scale, 4),
        }
        feature = {"type": "Feature", "properties": properties, "geometry": geometry}
        lines.append(json.dumps(feature, separators=(",", ":")))
    features = ",\n".join(lines)
    path.write_text(
        f'{{"type":"FeatureCollection","features":[\n{features}\n]}}\n', encoding="utf-8"
    )


def read_outlines(path: Path, crs: str) -> dict[str, MultiPolygon]:
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    return {
        feature["properties"]["sheet"]: shape(transform_geom(GEOJSON_CRS, crs, feature["geometry"]))
        for feature in features
    }
