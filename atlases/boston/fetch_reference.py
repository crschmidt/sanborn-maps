"""Download today's buildings, parcels and streets for the volumes of the Boston atlas.

MassGIS publishes files for whole towns. This cuts them to the ``area`` in each volume's
``atlas.json``, and in the whole ``map``'s, and saves them the way that ``georeference`` reads them.
It also writes their digests to ``atlas.json``. Run it as
``python atlases/boston/fetch_reference.py [VOLUME ...]``, where a volume is 1 to 8 or ``map``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import ssl
import struct
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import numpy as np
import shapefile
from rasterio.crs import CRS
from rasterio.warp import transform

ATLAS_CRS = "EPSG:26986"
CITY = (-71.20, 42.22, -70.97, 42.41)  # west, south, east and north, in degrees
HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "work" / "towns"

MASSGIS = "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles"
BUILDINGS = [  # Boston and Brookline, and Milton and Newton, which a few sheets reach into
    f"{MASSGIS}/structures/structures_poly_{town}.zip" for town in (35, 46, 189, 207)
]
PARCELS = [f"{MASSGIS}/l3parcels/L3_SHP_{town}.zip" for town in ("M035_BOSTON", "M046_BROOKLINE")]
LOTS = {"FEE", "TAX"}  # the other kinds are rights of way, water and so on

OVERPASS = "https://overpass-api.de/api/interpreter"
STREETS_DATE = "2026-12-30T00:00:00Z"
HIGHWAYS = "trunk|primary|secondary|tertiary|residential|unclassified"

SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def _fetch(url: str, form: dict[str, str] | None = None) -> bytes:
    data = urllib.parse.urlencode(form).encode() if form else None
    request = urllib.request.Request(url, data, headers={"User-Agent": "map-reference-fetch"})
    with urllib.request.urlopen(request, timeout=180, context=SSL_CTX) as reply:
        return reply.read()


def _to_atlas(points: np.ndarray, crs: str) -> np.ndarray:
    return np.column_stack(transform(crs, ATLAS_CRS, points[:, 0], points[:, 1]))


def _keep(url: str, form: dict[str, str] | None = None) -> bytes:
    """A file from an earlier run, or a new download."""
    path = DOWNLOADS / (url.rpartition("/")[2] if form is None else "streets.json")
    if not path.exists():
        data = _fetch(url, form)
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.read_bytes()


def _window(area: list[float]) -> tuple[np.ndarray, np.ndarray]:
    west, south, east, north = area
    corners = np.array([[west, south], [east, south], [east, north], [west, north]])
    ground = _to_atlas(corners, "EPSG:4326")
    return ground.min(axis=0), ground.max(axis=0)


def _read_shapes(archive_bytes: bytes) -> list[list[np.ndarray]]:
    """The outlines in a town's file, as lists of rings."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = [name[:-4] for name in archive.namelist() if name.endswith(".shp")]
        # A town's parcel file also has layers of other things, which come with it.
        name = next((name for name in names if "TaxPar" in name), names[0])
        crs = archive.read(f"{name}.prj").decode()
        parts = {kind: io.BytesIO(archive.read(f"{name}.{kind}")) for kind in ("shp", "shx", "dbf")}
    reader = shapefile.Reader(**parts, encodingErrors="replace")
    has_kinds = any(field[0] == "POLY_TYPE" for field in reader.fields)
    kinds = [row[0] for row in reader.iterRecords(fields=["POLY_TYPE"])] if has_kinds else None
    shapes, lines = [], []
    for index, shape in enumerate(reader.iterShapes()):
        if len(shape.points) >= 3 and (not kinds or kinds[index] in LOTS):
            lines.append(np.array(shape.points)[:, :2])
            shapes.append(list(shape.parts)[1:])
    moved = _to_atlas(np.vstack(lines), crs)
    ends = np.cumsum([len(line) for line in lines])[:-1]
    return [np.split(line, parts) for line, parts in zip(np.split(moved, ends), shapes)]


def _inside(points: np.ndarray, window: tuple[np.ndarray, np.ndarray]) -> bool:
    low, high = window
    return bool((points.min(axis=0) < high).all() and (points.max(axis=0) > low).all())


def _digest(path: Path, summary: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path.name}: {summary}, sha256 {digest}", flush=True)
    return digest


def _write_shapes(shapes: list[list[np.ndarray]], path: Path) -> str:
    name = path.stem
    files = {kind: io.BytesIO() for kind in ("shp", "shx", "dbf")}
    writer = shapefile.Writer(**files, shapeType=shapefile.POLYGON)
    writer.field("ID", "N")
    for index, rings in enumerate(shapes):
        writer.poly([ring.round(2).tolist() for ring in rings])
        writer.record(index)
    writer.close()
    contents = {kind: file.getvalue() for kind, file in files.items()}
    # The table's header has today's date in it. Fix it, so that the digest only follows the data.
    contents["dbf"] = contents["dbf"][:1] + struct.pack("3B", 126, 1, 1) + contents["dbf"][4:]
    contents["prj"] = CRS.from_string(ATLAS_CRS).to_wkt().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for kind, data in contents.items():
            entry = zipfile.ZipInfo(f"{name}.{kind}")  # always dated 1980
            archive.writestr(entry, data, zipfile.ZIP_DEFLATED)
    return _digest(path, f"{len(shapes)} outlines")


def _read_streets(answer: bytes) -> list[tuple[dict[str, str], np.ndarray]]:
    streets = []
    for way in sorted(json.loads(answer)["elements"], key=lambda way: way["id"]):
        points = np.array([[point["lon"], point["lat"]] for point in way["geometry"]])
        tags = {key: way["tags"][key] for key in ("highway", "name") if key in way["tags"]}
        streets.append((tags, _to_atlas(points, "EPSG:4326")))
    return streets


def _write_streets(streets: list[tuple[dict[str, str], np.ndarray]], path: Path) -> str:
    features = [
        {"kind": "line", "tags": tags, "g": [(line * 10).round().astype(int).ravel().tolist()]}
        for tags, line in streets
    ]
    layer = {"crs": ATLAS_CRS, "origin": [0, 0], "features": features}
    path.write_bytes(gzip.compress(json.dumps(layer, separators=(",", ":")).encode(), mtime=0))
    return _digest(path, f"{len(features)} pieces of street")


def main() -> None:
    volumes = sys.argv[1:] or ["map", *"12345678"]
    west, south, east, north = CITY
    query = (
        f'[out:json][timeout:170][date:"{STREETS_DATE}"];'
        f'way["highway"~"^({HIGHWAYS})$"]({south},{west},{north},{east});out geom;'
    )
    with ThreadPoolExecutor(6) as workers:
        answer = workers.submit(_keep, OVERPASS, {"data": query})
        files = {url: workers.submit(_keep, url) for url in BUILDINGS + PARCELS}
        streets = _read_streets(answer.result())
        shapes = {
            name: [shape for url in urls for shape in _read_shapes(files[url].result())]
            for name, urls in (("buildings", BUILDINGS), ("parcels", PARCELS))
        }
    for volume in volumes:
        folder = HERE / volume if volume == "map" else HERE / "volumes" / volume
        settings = json.loads((folder / "atlas.json").read_text(encoding="utf-8"))
        window = _window(settings["area"])
        reference = folder / "work" / "reference"
        reference.mkdir(parents=True, exist_ok=True)
        print(f"volume {volume}")
        digests = {
            name: _write_shapes(
                [shape for shape in shapes[name] if _inside(shape[0], window)],
                reference / f"{name}.zip",
            )
            for name in shapes
        }
        near = [street for street in streets if _inside(street[1], window)]
        digest = _write_streets(near, reference / "streets.json.gz")
        settings["buildings"] = [
            {"url": f"{MASSGIS}/structures/buildings.zip", "sha256": digests["buildings"]}
        ]
        settings["streets"] = [{"url": f"{OVERPASS}/streets.json.gz", "sha256": digest}]
        settings["parcels"] = {
            "url": f"{MASSGIS}/l3parcels/parcels.zip",
            "sha256": digests["parcels"],
        }
        text = json.dumps(settings, indent=2)
        text = re.sub(
            r'("area": )\[([^\]]*)\]',
            lambda m: m[1] + "[" + ", ".join(m[2].split()).replace(",,", ",") + "]",
            text,
        )
        (folder / "atlas.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
