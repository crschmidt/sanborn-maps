"""Look at the joined map in a browser, with its sheets and today's buildings outlined over it."""

from __future__ import annotations

import json
import os
import re
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from shapely.geometry import Polygon
from shapely.ops import polylabel

from .atlas import Atlas
from .outlines import read_outlines
from .reference import read_parcels, read_town_buildings

TOP = Path(__file__).resolve().parent.parent  # of the repository
STEP = 0.1  # meters. Outlines are rounded to this.
WORLD = 20037508.342789244  # meters from the middle of a web map to its edge
LEAST_NAMED = 1000  # square meters. Smaller pieces are outlined without the sheet's name.


def view_atlas(atlas: Atlas, port: int, open_page: bool) -> None:
    folder = atlas.folder.resolve()
    if not folder.is_relative_to(TOP):
        raise SystemExit(f"the atlas has to be in a folder in {TOP}")
    if not atlas.map_file.exists():
        raise SystemExit(f"there is no {atlas.map_file} yet: run the join command first")
    folder_for_data = atlas.work / "view"
    map_address = os.path.relpath(atlas.map_file, folder_for_data)
    write_page_data(atlas, folder_for_data, map_address, atlas.title, with_google=True)

    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.page = f"/viewer/map/?atlas={folder.relative_to(TOP)}"
    address = f"http://127.0.0.1:{port}{server.page}"
    print(f"look at {address}\npress Control-C to stop", flush=True)
    if open_page:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def write_page_data(
    atlas: Atlas,
    folder: Path,
    map_address: str,
    title: str,
    start: tuple[float, float] | None = None,
    with_google: bool = False,
) -> None:
    """Write what the page loads: a few facts, and the outlines to draw over the map.

    The page opens at ``start``, in the map's coordinates, or else in the middle of the map.
    ``with_google`` lets it show Google's map, which only a page on your own computer should do.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with rasterio.open(atlas.map_file) as file:
        west, south, east, north = file.bounds
    meta = {
        "title": title,
        "width": east - west,
        "height": north - south,
        "map": map_address,
    }
    if start:
        meta["start"] = {"x": round(start[0] - west, 1), "y": round(north - start[1], 1)}

    if with_google:
        meta["world"] = fit_world((west, south, east, north), atlas.crs)

    def pack(shapes: list[list[np.ndarray]]) -> list[list[list[int]]]:
        return [
            [pack_ring(ring, west, north) for ring in shape]
            for shape in shapes
            if _touches_map(shape[0], (west, south, east, north))
        ]

    buildings, parcels = pack(read_town_buildings(atlas)), pack(read_parcels(atlas))
    outlines = read_outlines(atlas.outlines_file, atlas.crs)
    sheets = [
        pack_piece(name, piece, west, north)
        for name, outline in outlines.items()
        for piece in outline.geoms
    ]
    contents = {"meta": meta, "buildings": buildings, "parcels": parcels, "sheets": sheets}
    for name, content in contents.items():
        text = json.dumps(content, separators=(",", ":"))
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
    print(f"{len(buildings)} of today's buildings and {len(parcels)} parcels")


def fit_world(bounds: tuple[float, float, float, float], crs) -> dict:
    """How to get from meters on the page to a place on a web map, and back.

    A web map's places run from 0 to 1, from west to east and from north to south.
    """
    west, south, east, north = bounds
    x, y = (side.ravel() for side in np.meshgrid(*np.linspace((west, south), (east, north), 9).T))
    on_page = np.column_stack([x - west, north - y])
    meters = np.array(transform(crs, "EPSG:3857", x, y)).T
    in_world = (meters * [1, -1] / WORLD + 1) / 2
    return {
        "fromMap": fit_polynomial(on_page, in_world),
        "toMap": fit_polynomial(in_world, on_page),
    }


def fit_polynomial(points: np.ndarray, values: np.ndarray, degree: int = 3) -> dict:
    """The polynomial that turns points into values, for ``evaluate`` in viewer/map/google.js."""
    low, high = points.min(axis=0), points.max(axis=0)
    middle, half = (low + high) / 2, (high - low) / 2
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    across, down = ((points - middle) / half).T
    terms = np.column_stack([across**i * down**j for i, j in powers])
    factors = np.linalg.lstsq(terms, values, rcond=None)[0]
    parts = {"middle": middle, "half": half, "powers": np.array(powers), "factors": factors.T}
    return {name: part.tolist() for name, part in parts.items()}


def pack_piece(name: str, piece: Polygon, west: float, north: float) -> dict:
    """One piece of a sheet. ``middle`` is where the page writes the sheet's name."""
    middle = None
    if piece.area >= LEAST_NAMED:
        point = polylabel(piece, tolerance=5)  # the point that is farthest from the edges
        middle = [round(point.x - west, 1), round(north - point.y, 1)]
    rings = [np.array(ring.coords) for ring in (piece.exterior, *piece.interiors)]
    return {
        "name": name,
        "middle": middle,
        "rings": [pack_ring(ring, west, north) for ring in rings],
    }


def _touches_map(ring: np.ndarray, bounds: tuple[float, float, float, float]) -> bool:
    west, south, east, north = bounds
    low, high = ring.min(axis=0), ring.max(axis=0)
    return bool((high >= [west, south]).all() and (low <= [east, north]).all())


def pack_ring(ring: np.ndarray, west: float, north: float) -> list[int]:
    """A ring as whole steps from the map's top left corner: the first point, then each move.

    ``unpackRing`` in viewer/3d/js/parts.js reads these.
    """
    points = np.round((ring - [west, north]) * [1, -1] / STEP).astype(int)
    if (points[0] == points[-1]).all():
        points = points[:-1]  # the first point again
    return np.vstack([points[:1], np.diff(points, axis=0)]).ravel().tolist()


class PartialFileHandler(SimpleHTTPRequestHandler):
    """Serves files, or parts of them. The pages read the map piece by piece."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not wanted or not path.is_file():
            super().do_GET()
            return
        size = path.stat().st_size
        first = int(wanted[1])
        last = min(int(wanted[2] or size - 1), size - 1)
        if first > last:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return
        with path.open("rb") as file:
            file.seek(first)
            part = file.read(last - first + 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)

    def end_headers(self) -> None:
        # Joining the sheets again changes the map, so the browser has to ask each time.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *_) -> None:
        pass


class _Handler(PartialFileHandler):
    """Serves the repository, and sends visitors to the viewer."""

    def __init__(self, *args, **options):
        super().__init__(*args, directory=str(TOP), **options)

    def do_GET(self) -> None:
        if self.path != "/":
            super().do_GET()
            return
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", self.server.page)
        self.send_header("Content-Length", "0")
        self.end_headers()
