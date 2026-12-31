"""Today's buildings, streets and parcels, which the sheets are matched to."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import shapefile
from rasterio.warp import transform
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .atlas import Atlas, CornerPoint, Source
from .ground import Grid

STREET_WIDTH = 11.0  # meters that are nearly always free of buildings
LOT_GAP = 0.15  # meters that may lie between parcels of one block
LARGEST_LOT = 40_000  # square meters; larger parcels, and narrow ones, are mostly railroads
NARROWEST_LOT = 1.5  # square meters of area for each meter around the edge
DRIVABLE = {"trunk", "primary", "secondary", "tertiary", "residential", "unclassified"}
_FINE = 4  # extra binary digits for corner positions in OpenCV's drawing functions


def _download(source: Source, folder: Path) -> Path:
    """The local copy of a source file, downloaded if needed and checked by its digest."""
    path = folder / source.url.rpartition("/")[2]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".part")
        request = urllib.request.Request(source.url, headers={"User-Agent": "sanborn-maps"})
        with urllib.request.urlopen(request, timeout=120) as reply, unfinished.open("wb") as file:
            shutil.copyfileobj(reply, file)
        unfinished.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
        raise ValueError(f"{path} is not the expected file")
    return path


def _to_atlas(points: np.ndarray, crs: str, atlas_crs: str) -> np.ndarray:
    east, north = transform(crs, atlas_crs, points[:, 0], points[:, 1])
    return np.column_stack([east, north])


def _read_shapes(path: Path, atlas_crs: str) -> list[list[np.ndarray]]:
    """Every building or parcel in a zipped shapefile, as a list of rings."""
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.endswith(".shp"))[:-4]
        crs = archive.read(f"{name}.prj").decode()
        parts = {kind: io.BytesIO(archive.read(f"{name}.{kind}")) for kind in ("shp", "shx", "dbf")}
    reader = shapefile.Reader(**parts)
    shapes = []
    for index in range(len(reader)):
        try:
            shape = reader.shape(index)
        except shapefile.ShapefileException:
            continue  # a record without an outline
        if len(shape.points) < 3:
            continue
        points = _to_atlas(np.array(shape.points)[:, :2], crs, atlas_crs)
        shapes.append(np.split(points, list(shape.parts)[1:]))
    return shapes


def _read_streets(path: Path, atlas_crs: str) -> list[tuple[str, np.ndarray]]:
    """The name and center line of each street in one of Open Somerville's layer files."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        layer = json.load(file)
    streets = []
    for feature in layer["features"]:
        if feature["kind"] != "line" or feature["tags"].get("highway") not in DRIVABLE:
            continue
        for line in feature["g"]:
            # Tenths of a foot, as x, y, x, y, ...
            points = np.array(line, float).reshape(-1, 2) / 10 + layer["origin"]
            name = feature["tags"].get("name", "")
            streets.append((name, _to_atlas(points, layer["crs"], atlas_crs)))
    return streets


def read_town_buildings(atlas: Atlas) -> list[list[np.ndarray]]:
    """Only the buildings from the first file in ``atlas.json``, which is the town's own."""
    return _read_shapes(_download(atlas.buildings[0], atlas.work / "reference"), atlas.crs)


def read_parcels(atlas: Atlas) -> list[list[np.ndarray]]:
    if not atlas.parcels:
        return []
    return _read_shapes(_download(atlas.parcels, atlas.work / "reference"), atlas.crs)


def _block_edges(parcels: list[list[np.ndarray]]) -> list[np.ndarray]:
    """The outlines of the blocks that parcels make up together, which are the street lines."""
    lots = [Polygon(parcel[0]).buffer(LOT_GAP) for parcel in parcels]
    lots = [lot for lot in lots if lot.area < LARGEST_LOT and lot.area > NARROWEST_LOT * lot.length]
    blocks = unary_union(lots).buffer(-LOT_GAP).simplify(0.2)
    return [
        np.array(ring.coords)
        for block in getattr(blocks, "geoms", [blocks])
        if not block.is_empty
        for ring in (block.exterior, *block.interiors)
    ]


@dataclass(frozen=True)
class Reference:
    buildings: list[list[np.ndarray]]
    streets: list[tuple[str, np.ndarray]]
    parcels: list[list[np.ndarray]] = field(default_factory=list)

    @cached_property
    def blocks(self) -> list[np.ndarray]:
        """The edges of the blocks that the parcels make up."""
        return _block_edges(self.parcels)

    @classmethod
    def load(cls, atlas: Atlas) -> Reference:
        folder = atlas.work / "reference"
        buildings = [
            building
            for source in atlas.buildings
            for building in _read_shapes(_download(source, folder), atlas.crs)
        ]
        streets = [
            street
            for source in atlas.streets
            for street in _read_streets(_download(source, folder), atlas.crs)
        ]
        return cls(buildings, streets, read_parcels(atlas))

    def draw_buildings(self, grid: Grid) -> np.ndarray:
        """1 inside today's buildings and 0 outside."""
        picture = np.zeros((grid.height, grid.width), np.uint8)
        for building in self.buildings:
            if _touches(building[0], grid):
                cv2.fillPoly(picture, [_fine_pixels(ring, grid) for ring in building], 1, 8, _FINE)
        return picture

    def draw_streets(self, grid: Grid) -> np.ndarray:
        """1 along today's streets and 0 elsewhere."""
        picture = np.zeros((grid.height, grid.width), np.uint8)
        width = max(1, round(STREET_WIDTH / grid.pixel))
        for _, line in self.streets:
            if _touches(line, grid):
                cv2.polylines(picture, [_fine_pixels(line, grid)], False, 1, width, 8, _FINE)
        return picture

    def draw_outlines(self, picture: np.ndarray, grid: Grid) -> None:
        """Draw today's buildings in blue and streets in green over an RGB picture."""
        for building in self.buildings:
            if _touches(building[0], grid):
                rings = [_fine_pixels(ring, grid) for ring in building]
                cv2.polylines(picture, rings, True, (0, 60, 255), 1, cv2.LINE_AA, _FINE)
        for _, line in self.streets:
            if _touches(line, grid):
                pixels = _fine_pixels(line, grid)
                cv2.polylines(picture, [pixels], False, (0, 150, 0), 1, cv2.LINE_AA, _FINE)

    def corner_ground(self, corner: CornerPoint) -> np.ndarray:
        if corner.streets:
            return self.street_corner(*corner.streets)
        return np.array(corner.ground)

    def street_corner(self, first: str, second: str) -> np.ndarray:
        """Where the center lines of two streets meet. They have to meet in one place."""
        lines = [
            unary_union([LineString(line) for name, line in self.streets if name == wanted])
            for wanted in (first, second)
        ]
        meeting = lines[0].intersection(lines[1])
        if meeting.is_empty:
            raise ValueError(f"{first} and {second} don't meet")
        west, south, east, north = meeting.bounds
        if np.hypot(east - west, north - south) > 30:
            raise ValueError(f"{first} and {second} meet in more than one place")
        return np.array([(west + east) / 2, (south + north) / 2])


def _touches(points: np.ndarray, grid: Grid) -> bool:
    west, south, east, north = grid.bounds
    low, high = points.min(axis=0), points.max(axis=0)
    return bool(low[0] < east and high[0] > west and low[1] < north and high[1] > south)


def _fine_pixels(points: np.ndarray, grid: Grid) -> np.ndarray:
    return np.round(grid.to_pixels(points) * 2**_FINE).astype(np.int32)
