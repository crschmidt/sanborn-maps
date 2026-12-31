"""Facts about a joined map, and pictures cut from it."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

OVERVIEW_WIDTH = 1600  # pixels
CLOSEUP_SHAPE = 600, 1200  # height and width in pixels
JPEG_QUALITY = 82
LONGITUDE_LATITUDE = "EPSG:4326"


def describe_map(path: Path) -> dict:
    """What someone needs to know to use the file."""
    with open(path, "rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    with rasterio.open(path) as source:
        tags = source.tags(ns="IMAGE_STRUCTURE")
        if tags.get("LAYOUT") != "COG":
            raise SystemExit(f"{path} is not a Cloud Optimized GeoTIFF")
        west, south, east, north = source.bounds
        return {
            "bytes": path.stat().st_size,
            "sha256": sha256,
            "width": source.width,
            "height": source.height,
            "pixel_m": source.res[0],
            "tile": source.block_shapes[0][0],
            "smaller_copies": len(source.overviews(1)),
            "compression": tags["COMPRESSION"],
            "quality": int(tags["WEBP_LEVEL"]),
            "crs": source.crs.to_string(),
            "crs_name": re.search(r'"([^"]+)"', source.crs.to_wkt())[1],
            "bounds": {"west": west, "south": south, "east": east, "north": north},
        }


def to_ground(crs: str, place: dict) -> tuple[float, float]:
    """A place's longitude and latitude, as meters east and north."""
    east, north = transform(LONGITUDE_LATITUDE, crs, [place["longitude"]], [place["latitude"]])
    return east[0], north[0]


def draw_overview(path: Path, picture: Path) -> tuple[int, int]:
    """Save the whole map as a small picture, and return its width and height."""
    with rasterio.open(path) as source:
        shape = round(source.height * OVERVIEW_WIDTH / source.width), OVERVIEW_WIDTH
        bands = source.read(out_shape=(3, *shape), resampling=rasterio.enums.Resampling.average)
    _save_jpeg(bands, picture)
    return shape[1], shape[0]


def draw_closeup(path: Path, place: dict, picture: Path) -> tuple[int, int]:
    """Save the part of the map around a place at full size, and return its width and height."""
    height, width = CLOSEUP_SHAPE
    with rasterio.open(path) as source:
        row, column = source.index(*to_ground(source.crs.to_string(), place))
        window = Window(column - width // 2, row - height // 2, width, height)
        bands = source.read(window=window, boundless=True, fill_value=255)
    _save_jpeg(bands, picture)
    return width, height


def _save_jpeg(bands: np.ndarray, picture: Path) -> None:
    image = cv2.cvtColor(np.moveaxis(bands, 0, 2), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(picture), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"could not write {picture}")
