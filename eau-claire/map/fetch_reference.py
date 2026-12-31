"""Download Eau Claire buildings, parcels, and streets from Eau Claire County GIS."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import ssl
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

ATLAS_CRS = "EPSG:26915"
# Covers the entire City of Eau Claire (with margin around 1883 Sanborn extent)
BBOX_4326 = (-91.56, 44.78, -91.45, 44.85)
OUT_DIR = Path(__file__).resolve().parent / "work" / "reference"

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

BUILDINGS_URL = (
    "https://gis.eauclairecounty.gov/agsserver/rest/services/"
    "BaseLayers/Building_Footprints/FeatureServer/0/query"
)
PARCELS_URL = (
    "https://services.arcgis.com/KGqoLspjDtQs0VXD/arcgis/rest/services/"
    "EauClaire_Parcels/FeatureServer/0/query"
)
ROADS_URL = (
    "https://gis.eauclairecounty.gov/agsserver/rest/services/"
    "BaseLayers/Road_Centerline/FeatureServer/0/query"
)

ROAD_CLASS_TO_HIGHWAY = {
    "Freeway": "trunk",
    "Highway": "trunk",
    "Major Arterial": "primary",
    "Minor Arterial": "secondary",
    "Collector": "tertiary",
    "Local": "residential",
    "County": "secondary",
    "Town": "unclassified",
}


def _fetch_json(url: str, params: dict[str, str]) -> dict:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"User-Agent": "sanborn-maps"})
    with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as reply:
        return json.loads(reply.read())


def _query_all(url: str, out_fields: str = "", page_size: int = 2000) -> list[dict]:
    bbox_str = ",".join(str(v) for v in BBOX_4326)
    base_params = {
        "geometry": bbox_str,
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outSR": "26915",
        "outFields": out_fields,
        "f": "json",
    }
    count_resp = _fetch_json(url, {**base_params, "returnCountOnly": "true"})
    total = count_resp["count"]
    print(f"  {url.split('/services/')[1].split('/query')[0]}: {total} features", flush=True)

    offsets = list(range(0, total, page_size))

    def fetch_page(offset: int) -> list[dict]:
        resp = _fetch_json(
            url,
            {
                **base_params,
                "resultOffset": str(offset),
                "resultRecordCount": str(page_size),
                "orderByFields": "OBJECTID ASC",
            },
        )
        return resp.get("features", [])

    features: list[dict] = []
    with ThreadPoolExecutor(4) as pool:
        for batch in pool.map(fetch_page, offsets):
            features.extend(batch)
    return features


def _write_polygon_zip(features: list[dict], zip_path: Path, stem: str) -> str:
    shp_buf, shx_buf, dbf_buf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    writer = shapefile.Writer(shp=shp_buf, shx=shx_buf, dbf=dbf_buf, shapeType=shapefile.POLYGON)
    writer.field("ID", "N")
    count = 0
    for idx, feat in enumerate(features):
        geom = feat.get("geometry")
        if not geom or not geom.get("rings"):
            continue
        rings = [ring for ring in geom["rings"] if len(ring) >= 3]
        if not rings:
            continue
        writer.poly(rings)
        writer.record(idx)
        count += 1
    writer.close()

    prj_wkt = CRS.from_string(ATLAS_CRS).to_wkt()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{stem}.shp", shp_buf.getvalue())
        zf.writestr(f"{stem}.shx", shx_buf.getvalue())
        zf.writestr(f"{stem}.dbf", dbf_buf.getvalue())
        zf.writestr(f"{stem}.prj", prj_wkt)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    print(f"  wrote {zip_path.name}: {count} polygons, sha256={digest}", flush=True)
    return digest


def _write_streets_gz(features: list[dict], out_path: Path) -> str:
    layer_features = []
    for feat in features:
        attrs = feat.get("attributes") or {}
        geom = feat.get("geometry") or {}
        paths = geom.get("paths")
        if not paths:
            continue
        road_class = (attrs.get("RoadClass") or "").strip()
        highway = ROAD_CLASS_TO_HIGHWAY.get(road_class)
        if not highway:
            continue
        name = (attrs.get("FullStNm") or "").strip()
        encoded_lines = []
        for path in paths:
            if len(path) < 2:
                continue
            pts = np.round(np.array(path, float)[:, :2] * 10).astype(int).ravel().tolist()
            encoded_lines.append(pts)
        if not encoded_lines:
            continue
        tags = {"highway": highway}
        if name:
            tags["name"] = name
        layer_features.append({"kind": "line", "tags": tags, "g": encoded_lines})

    payload = {"crs": ATLAS_CRS, "origin": [0, 0], "features": layer_features}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"  wrote {out_path.name}: {len(layer_features)} streets, sha256={digest}", flush=True)
    return digest


def main() -> None:
    print("Fetching Eau Claire reference data...", flush=True)
    buildings = _query_all(BUILDINGS_URL)
    b_sha = _write_polygon_zip(buildings, OUT_DIR / "buildings.zip", "buildings")

    parcels = _query_all(PARCELS_URL)
    p_sha = _write_polygon_zip(parcels, OUT_DIR / "parcels.zip", "parcels")

    roads = _query_all(ROADS_URL, out_fields="FullStNm,RoadClass")
    s_sha = _write_streets_gz(roads, OUT_DIR / "streets.json.gz")

    print("\nDigests for atlas.json:")
    print(f"  buildings.zip:  {b_sha}")
    print(f"  parcels.zip:    {p_sha}")
    print(f"  streets.json.gz: {s_sha}")


if __name__ == "__main__":
    main()
