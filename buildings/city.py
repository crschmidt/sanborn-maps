"""Where a city's files are, and how to read its map."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import rasterio
from rasterio.windows import Window

from .colors import CAMBRIDGE, ColorLimits
from .stories import SizeBonus


class Box(NamedTuple):
    """A rectangle in map pixels. Right and bottom are just outside it."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def middle(self) -> tuple[int, int]:
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2

    def grown(self, margin: int) -> Box:
        return Box(self.left - margin, self.top - margin, self.right + margin, self.bottom + margin)

    def union(self, other: Box) -> Box:
        return Box(
            min(self.left, other.left),
            min(self.top, other.top),
            max(self.right, other.right),
            max(self.bottom, other.bottom),
        )

    @classmethod
    def around(cls, shapes, margin: int = 0) -> Box:
        """The smallest whole-pixel box that holds some shapely shapes."""
        bounds = np.array([shape.bounds for shape in shapes])
        left, top = np.floor(bounds[:, :2].min(axis=0)).astype(int)
        right, bottom = np.ceil(bounds[:, 2:].max(axis=0)).astype(int)
        return cls(int(left), int(top), int(right), int(bottom)).grown(margin)


@dataclass(frozen=True)
class City:
    """One city's folder. ``config.json`` in it names the map and says where it lies on the ground.

    Positions everywhere in this package are in map pixels, counted right and down from the
    map's top left corner.
    """

    folder: Path
    name: str
    map: str  # an address to download it from, or a file, starting from the city's folder
    map_sha256: str | None  # of a map to download
    crs: str
    origin_x: float  # of the map's top left corner, in the units of `crs` (meters)
    origin_y: float
    pixel_m: float  # width of a pixel in meters
    places: tuple[dict[str, Any], ...]  # shortcuts shown on the web page
    colors: ColorLimits = CAMBRIDGE
    # Some atlases show brick veneer as a pink rim inside a yellow building. With this set, colors
    # that meet without an inked line between them are one building part.
    join_unwalled_parts: bool = False
    # Set this for a large city, whose downtown blocks are full of lettering, and of small boxes
    # that stand for elevators and skylights. It changes how steps 2, 4 and 7 tell them apart.
    crowded: bool = False
    # Some atlases tint the water along the shore the same blue as stone. The tint fades out on one
    # side, so a blue area with less of its outline inked than this share is water.
    min_stone_ink: float = 0
    # Take small kinks out of straight walls. Cities made before this existed leave it off, so that
    # building them again gives the same outlines.
    remove_kinks: bool = False
    # Draw large brick buildings taller than small ones with as many stories. Cities without
    # printed heights to measure this on leave it out.
    size_bonus: SizeBonus | None = None
    # The outlines of the atlas's sheets, as a file name from the city's folder. Lettering is
    # nearly upright on its own sheet, so knowing each sheet's turn makes it easier to read.
    sheet_outlines: str | None = None
    area_m: tuple[float, float, float, float] | None = None  # left, top, width, height to trace

    @classmethod
    def load(cls, folder: str | Path) -> City:
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text())
        return cls(
            folder=folder,
            name=config["name"],
            map=config["map"],
            map_sha256=config.get("sha256"),
            crs=config["crs"],
            origin_x=config["origin_x"],
            origin_y=config["origin_y"],
            pixel_m=config["pixel_m"],
            places=tuple(config["places"]),
            colors=ColorLimits(**config.get("colors", {})),
            join_unwalled_parts=config.get("join_unwalled_parts", False),
            crowded=config.get("crowded", False),
            min_stone_ink=config.get("min_stone_ink", 0),
            remove_kinks=config.get("remove_kinks", False),
            size_bonus=SizeBonus(**config["size_bonus"]) if "size_bonus" in config else None,
            sheet_outlines=config.get("sheet_outlines"),
            area_m=tuple(config["area_m"]) if "area_m" in config else None,
        )

    @property
    def data(self) -> Path:
        """Corrections made by hand. These are kept in git."""
        return self.folder / "data"

    @property
    def work(self) -> Path:
        """Files made along the way. These can be deleted and made again."""
        return self.folder / "work"

    @property
    def web(self) -> Path:
        return self.folder / "web"

    @property
    def downloads_map(self) -> bool:
        return "://" in self.map

    @property
    def map_path(self) -> Path:
        return self.work / "map.tif" if self.downloads_map else self.folder / self.map

    def square_meters(self, square_pixels: float) -> float:
        return square_pixels * self.pixel_m * self.pixel_m

    def read_map(self, box: Box) -> np.ndarray:
        """Part of the map as an RGB image. Anything past the map's edge is white."""
        window = Window(box.left, box.top, box.width, box.height)
        with rasterio.open(self.map_path) as source:
            bands = source.read(window=window, boundless=True, fill_value=255)
        return np.moveaxis(bands, 0, 2)

    def read_small_map(self, box: Box, shrink: int) -> np.ndarray:
        """Part of the map, `shrink` times smaller."""
        window = Window(box.left, box.top, box.width, box.height)
        shape = (3, box.height // shrink, box.width // shrink)
        with rasterio.open(self.map_path) as source:
            return np.moveaxis(source.read(window=window, out_shape=shape), 0, 2)

    def traced_area(self) -> Box:
        """The part of the map to trace, in pixels. This is all of it unless config.json says."""
        with rasterio.open(self.map_path) as source:
            whole = Box(0, 0, source.width, source.height)
        if self.area_m is None:
            return whole
        left, top, width, height = (round(length / self.pixel_m) for length in self.area_m)
        return Box(
            max(left, 0),
            max(top, 0),
            min(left + width, whole.right),
            min(top + height, whole.bottom),
        )

    def map_size_m(self) -> tuple[float, float]:
        with rasterio.open(self.map_path) as source:
            return source.width * self.pixel_m, source.height * self.pixel_m

    def check_corner(self) -> None:
        """Stop if config.json is wrong about where the map lies, so that no wrong data is saved."""
        with rasterio.open(self.map_path) as source:
            corner = source.transform.c, source.transform.f
        if not np.allclose(corner, (self.origin_x, self.origin_y), rtol=0, atol=self.pixel_m / 2):
            raise SystemExit(
                f"the top left corner of {self.map_path} is at {corner}, but config.json says"
                f" {(self.origin_x, self.origin_y)}"
            )

    def read_data(self, name: str, default: Any) -> Any:
        """A JSON file from the data folder, or `default` if this city doesn't have one."""
        path = self.data / name
        return json.loads(path.read_text()) if path.exists() else default

    def download_map(self) -> None:
        """Fetch the map unless it is already here, and check that it arrived whole."""
        self.work.mkdir(exist_ok=True)
        if not self.downloads_map:
            if not self.map_path.exists():
                raise SystemExit(f"there is no map at {self.map_path} yet")
            return
        checked = self.work / "map.checked"
        if checked.exists():
            return
        if not self.map_path.exists():
            print("downloading", self.map)
            unfinished = self.map_path.with_suffix(".part")
            with urllib.request.urlopen(self.map) as reply, open(unfinished, "wb") as file:
                shutil.copyfileobj(reply, file)
            unfinished.rename(self.map_path)
        with open(self.map_path, "rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != self.map_sha256:
            raise SystemExit(
                f"{self.map_path} is not the map config.json describes. Delete it and retry."
            )
        checked.touch()


def save_pickle(value: Any, path: Path) -> None:
    """Write a file in one move, so an interrupted run never leaves half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    with open(unfinished, "wb") as file:
        pickle.dump(value, file)
    os.replace(unfinished, path)


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as file:
        return pickle.load(file)


def save_json_rows(rows: list, path: Path) -> None:
    """Write a list as JSON with one item per line, so git shows which items changed."""
    lines = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"[\n{lines}\n]\n")
