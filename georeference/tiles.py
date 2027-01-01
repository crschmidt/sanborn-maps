"""The drawn map in square tiles, which the next ``join`` can use again.

Drawing a whole city takes far longer than fixing one sheet. So each tile has a note of what it
shows, and is only drawn again when that changes. Tiles are at fixed places on the ground, which
keeps them in step when the edges of the map move.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from rasterio.transform import from_origin

from .ground import Grid

SIZE = 4096  # pixels
BLOCK = 1024
QUALITY = 95
STRIP = 6  # tiles
MOST_MOVED = 0.5  # map pixels. A sheet that moves less than this looks the same.


@dataclass(frozen=True)
class Note:
    """What a tile shows."""

    names: np.ndarray  # one for each sheet, with the settings that its picture depends on
    areas: np.ndarray  # numbers of the names, counting from 1. 0 where there is no sheet.
    places: np.ndarray  # for each sheet, where points spread over the tile are on its scan
    scales: np.ndarray  # map pixels for each scan pixel

    def same_as(self, other: Note) -> bool:
        if not (
            np.array_equal(self.names, other.names) and np.array_equal(self.areas, other.areas)
        ):
            return False
        moved = np.linalg.norm(self.places - other.places, axis=-1) * self.scales[:, None]
        return bool((moved < MOST_MOVED).all())


class Tiles:
    """A folder of tiles, named for their places from the coordinate system's origin."""

    def __init__(self, folder: Path, crs: str, pixel: float):
        self.folder, self.crs, self.pixel = folder, crs, pixel
        folder.mkdir(parents=True, exist_ok=True)

    def grid(self, place: tuple[int, int]) -> Grid:
        side = SIZE * self.pixel
        return Grid(place[0] * side, place[1] * side, self.pixel, SIZE, SIZE)

    def covering(self, grid: Grid) -> list[tuple[int, int]]:
        """Tiles that cover some ground, in an order that needs few scans at a time.

        It goes back and forth in strips that are several tiles high, about as high as a sheet.
        """
        west, south, east, north = np.array(grid.bounds) / (SIZE * self.pixel)
        columns = range(int(np.floor(west)), int(np.ceil(east)))
        rows = range(int(np.ceil(north)), int(np.floor(south)), -1)
        places = []
        for index, start in enumerate(range(0, len(rows), STRIP)):
            for column in columns[:: -1 if index % 2 else 1]:
                places += [(column, row) for row in rows[start : start + STRIP]]
        return places

    def picture(self, place: tuple[int, int]) -> Path:
        return self.folder / f"{place[0]}_{place[1]}.tif"

    def has(self, place: tuple[int, int], note: Note) -> bool:
        """Whether a tile is here already, and still right."""
        path = self.picture(place).with_suffix(".npz")
        if not (path.exists() and self.picture(place).exists()):
            return False
        with np.load(path) as saved:
            return note.same_as(Note(**saved))

    def save(self, place: tuple[int, int], note: Note, draw: Callable[[], np.ndarray]) -> None:
        """Draw a tile. Stopping halfway leaves it without a note, to be drawn again."""
        path, grid = self.picture(place), self.grid(place)
        path.with_suffix(".npz").unlink(missing_ok=True)
        settings = dict(driver="GTiff", dtype="uint8", count=3, width=SIZE, height=SIZE)
        settings |= dict(tiled=True, blockxsize=BLOCK, blockysize=BLOCK, compress="jpeg")
        settings |= dict(crs=self.crs, photometric="ycbcr", jpeg_quality=QUALITY)
        settings["transform"] = from_origin(grid.west, grid.north, self.pixel, self.pixel)
        picture = draw()
        with rasterio.open(path, "w", **settings) as file:
            file.write(np.moveaxis(picture, 2, 0))
        unfinished = path.with_suffix(".part.npz")
        np.savez_compressed(unfinished, **vars(note))
        unfinished.rename(path.with_suffix(".npz"))

    def remove_others(self, places: set[tuple[int, int]]) -> None:
        """Delete the tiles of places that the map no longer shows."""
        kept = {self.picture(place).stem for place in places}
        for path in self.folder.iterdir():
            if path.suffix in (".tif", ".npz") and path.name.split(".")[0] not in kept:
                path.unlink()

    def put_together(self, grid: Grid, places: list[tuple[int, int]], title: str) -> Path:
        """One file that stands for all the tiles, cut to a grid, and white between them."""
        size = f'xSize="{SIZE}" ySize="{SIZE}"'
        facts = f'RasterXSize="{SIZE}" RasterYSize="{SIZE}" DataType="Byte"'
        facts += f' BlockXSize="{BLOCK}" BlockYSize="{BLOCK}"'
        bands = []
        for band, color in enumerate(("Red", "Green", "Blue"), 1):
            sources = []
            for place in places:
                tile = self.grid(place)
                left = round((tile.west - grid.west) / self.pixel)
                top = round((grid.north - tile.north) / self.pixel)
                sources.append(
                    f'<SimpleSource><SourceFilename relativeToVRT="1">{self.picture(place).name}'
                    f"</SourceFilename><SourceBand>{band}</SourceBand>"
                    f'<SourceProperties {facts}/><SrcRect xOff="0" yOff="0" {size}/>'
                    f'<DstRect xOff="{left}" yOff="{top}" {size}/></SimpleSource>'
                )
            bands.append(
                f'<VRTRasterBand dataType="Byte" band="{band}"><NoDataValue>255</NoDataValue>'
                f"<HideNoDataValue>1</HideNoDataValue><ColorInterp>{color}</ColorInterp>"
                + "".join(sources)
                + "</VRTRasterBand>"
            )
        path = self.folder / "map.vrt"
        path.write_text(
            f'<VRTDataset rasterXSize="{grid.width}" rasterYSize="{grid.height}">'
            f"<SRS>{escape(self.crs)}</SRS><GeoTransform>{grid.west}, {self.pixel}, 0, "
            f"{grid.north}, 0, {-self.pixel}</GeoTransform><Metadata>"
            f'<MDI key="TIFFTAG_IMAGEDESCRIPTION">{escape(title)}</MDI></Metadata>'
            + "".join(bands)
            + "</VRTDataset>",
            encoding="utf-8",
        )
        return path
