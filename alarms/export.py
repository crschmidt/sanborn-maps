"""Write the boxes as GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rasterio.warp import transform, transform_geom
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from .boxes import Box, Copy

LONGITUDE_LATITUDE = "EPSG:4326"


def read_outlines(path: Path, crs: str) -> dict[str, BaseGeometry]:
    """Each sheet's part of the joined map, in meters. Sheets are named as in ``1-28``."""
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    return {
        feature["properties"]["sheet"]: shape(
            transform_geom(LONGITUDE_LATITUDE, crs, feature["geometry"])
        ).buffer(0)
        for feature in features
    }


def _degrees(ground: tuple[float, float], crs: str) -> list[float]:
    (east,), (north,) = transform(crs, LONGITUDE_LATITUDE, [ground[0]], [ground[1]])
    return [round(east, 7), round(north, 7)]


def _describe_copy(copy: Copy, crs: str) -> dict[str, Any]:
    circle = copy.sighting.circle
    return {
        "sheet": copy.sheet,
        "page": copy.sighting.page,
        "scan": [circle.x, circle.y],
        "position": _degrees(copy.ground, crs),
        "on_map": copy.on_map,
    }


def _describe_box(box: Box, town: str | None, crs: str) -> dict[str, Any]:
    return {
        "type": "Feature",
        "properties": {
            "number": None if box.number is None else int(box.number),
            "town": box.town or town,
            "confidence": box.confidence,
            "read_by": box.copies[0].read_by,
            "sheets": [copy.sheet for copy in box.copies],
            "conflict": box.conflict,
            "copies": [_describe_copy(copy, crs) for copy in box.copies],
        },
        "geometry": {"type": "Point", "coordinates": _degrees(box.position, crs)},
    }


def save_boxes(boxes: list[Box], town: str | None, crs: str, path: Path) -> None:
    """One point for each box. Its position is the copy's that is deepest inside its own sheet."""
    ordered = sorted(boxes, key=lambda box: (box.number is None, int(box.number or 0)))
    lines = [json.dumps(_describe_box(box, town, crs), ensure_ascii=False) for box in ordered]
    start = '{"type":"FeatureCollection","features":[\n'
    path.write_text(start + ",\n".join(lines) + "\n]}\n", encoding="utf-8")
