"""Step 9: write the results for other people to use.

* ``buildings.geojson``: every part, in longitude and latitude
* ``totals.csv``: square feet by type of construction
* ``web/parts.json`` and ``web/meta.json``: the web page's data
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import shapely
from rasterio.warp import transform
from shapely.geometry import Polygon

from .buildings import BuildingPart, Source, load_buildings
from .city import City
from .materials import Material
from .shapes import ring_points

LONGITUDE_LATITUDE = "EPSG:4326"
SQUARE_FEET_PER_M2 = 10.7639
WEB_STEP_M = 0.1  # the web page's outlines are rounded to this
SURE = 0.8  # network readings below this confidence are marked as less certain

CONSTRUCTION_NAMES = {
    Material.WOOD: "Wood frame",
    Material.BRICK: "Brick",
    Material.SPECIAL: "Special (green on the map)",
    Material.STONE: "Stone",
    Material.FIREPROOF: "Fireproof (tan on the map)",
    Material.IRON: "Iron (gray on the map)",
}


@dataclass
class Total:
    name: str
    parts: int
    ground: int  # square feet
    floor: int  # square feet over all stories, without basements
    material: str | None = None


def _square_feet(city: City, part: BuildingPart) -> float:
    return city.square_meters(part.outline.area) * SQUARE_FEET_PER_M2


def _add_up(
    city: City, name: str, parts: Iterable[BuildingPart], material: Material | None = None
) -> Total:
    parts = list(parts)
    ground = sum(_square_feet(city, part) for part in parts)
    floor = sum(_square_feet(city, part) * part.stories.count for part in parts)
    label = material.label if material else None
    return Total(name, len(parts), round(ground), round(floor), label)


def _totals(city: City, parts: list[BuildingPart]) -> list[Total]:
    """One line per material, largest first, then everything together."""
    totals = [
        _add_up(city, name, (part for part in parts if part.material == material), material)
        for material, name in CONSTRUCTION_NAMES.items()
        if material != Material.IRON or city.colors.max_iron_brightness
    ]
    totals.sort(key=lambda total: -total.floor)
    return [*totals, _add_up(city, "Total", parts)]


def _write_totals(totals: list[Total], path) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["construction", "building_parts", "ground_sq_ft", "all_stories_sq_ft"])
        for total in totals:
            writer.writerow([total.name, total.parts, total.ground, total.floor])


# ---- Web page ----


def _compact_rings(outline: Polygon, pixel_m: float) -> list[list[int]]:
    """Rings in tenths of a meter from the map's top left: the first point, then steps from it.

    Whole-number steps take about a third of the space that full coordinates would.
    """
    rings = []
    for points in ring_points(outline):
        # Without the last point, which repeats the first.
        tenths = np.round(points[:-1] * pixel_m / WEB_STEP_M).astype(int)
        tenths = tenths[np.any(tenths != np.roll(tenths, 1, axis=0), axis=1)]
        if len(tenths) >= 3:
            rings.append(np.vstack([tenths[:1], np.diff(tenths, axis=0)]).ravel().tolist())
    return rings


def _certainty(part: BuildingPart) -> int:
    """0 if the number is sure, 1 if it is less certain, 2 if it is a guess."""
    if part.source == Source.GUESS:
        return 2
    return int(part.source == Source.NETWORK and part.confidence < SURE)


def _write_web_parts(city: City, parts: list[BuildingPart]) -> int:
    """Write one row per part. `loadParts` in web/js/parts.js reads them. Returns the size.

    A row is [material, certainty, stories, wall height, spire height, ring, ring, ...]. Heights
    are in tenths of a meter. Material is a position in the order that `Material` lists them.
    A part with a French roof has "wood", "iron", "wood 2" or "iron 2" before its first ring.
    """
    rows = []
    for part in parts:
        rings = _compact_rings(part.outline, city.pixel_m)
        if rings:
            heights = [round(part.height_m * 10), round(part.spire_m * 10)]
            roof = [str(part.mansard)] if part.mansard else []
            row = [part.material - 1, _certainty(part), part.label, *heights, *roof, *rings]
            rows.append(row)
    text = json.dumps(rows, separators=(",", ":"))
    (city.web / "parts.json").write_text(text)
    return len(text)


def _write_web_meta(
    city: City, parts: list[BuildingPart], totals: list[Total], parts_size: int
) -> None:
    longitudes = [place["longitude"] for place in city.places]
    latitudes = [place["latitude"] for place in city.places]
    east, north = transform(LONGITUDE_LATITUDE, city.crs, longitudes, latitudes)
    places = [
        {
            "name": place["name"],
            "x": round(x - city.origin_x),
            "y": round(city.origin_y - y),
            "width": place["width_m"],
        }
        for place, x, y in zip(city.places, east, north)
    ]
    width, height = city.map_size_m()
    meta = {
        "width": width,  # of the map, in meters
        "height": height,
        "map": city.map if city.downloads_map else os.path.relpath(city.map_path, city.web),
        "partsMegabytes": round(parts_size / 1e6, 1),
        "parts": len(parts),
        "guessed": round(sum(part.source == Source.GUESS for part in parts), -2),
        "noted": sum(part.source == Source.MAP_NOTE for part in parts),
        "totals": [asdict(total) for total in totals],
        "places": places,
    }
    (city.web / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


# ---- GeoJSON ----


def _on_the_globe(city: City, outlines: np.ndarray) -> np.ndarray:
    """Outlines in longitude and latitude. Converting every point in one go is much faster."""
    pixels = shapely.get_coordinates(outlines)
    x = city.origin_x + pixels[:, 0] * city.pixel_m
    y = city.origin_y - pixels[:, 1] * city.pixel_m
    longitude, latitude = transform(city.crs, LONGITUDE_LATITUDE, x.tolist(), y.tolist())
    # Seven decimals are about a centimeter.
    return shapely.set_coordinates(outlines, np.round(np.c_[longitude, latitude], 7))


def _write_geojson(city: City, parts: list[BuildingPart], path) -> None:
    outlines = _on_the_globe(city, np.array([part.outline for part in parts]))
    features = []
    for number, (part, outline) in enumerate(zip(parts, outlines)):
        properties = {
            "id": number,
            "group": part.group,
            "material": part.material.label,
            "stories": part.stories.count,
            "basement": part.stories.basement,
            "height_m": max(part.height_m, part.spire_m),
            "spire": part.spire_m > 0,
            "mansard": part.mansard.frame if part.mansard else None,
            "mansard_stories": part.mansard.stories if part.mansard else 0,
            "ground_sq_ft": round(_square_feet(city, part)),
            "stories_source": part.source,
            "confidence": round(part.confidence, 2),
        }
        features.append(
            f'{{"type":"Feature","properties":{json.dumps(properties)},'
            f'"geometry":{shapely.to_geojson(outline)}}}'
        )
    # One feature per line keeps changes readable in git.
    lines = ",\n".join(features)
    path.write_text(f'{{"type":"FeatureCollection","features":[\n{lines}\n]}}\n')


def export_city(city: City) -> None:
    city.check_corner()
    city.web.mkdir(exist_ok=True)
    parts = load_buildings(city)
    totals = _totals(city, parts)
    _write_geojson(city, parts, city.folder / "buildings.geojson")
    _write_totals(totals, city.folder / "totals.csv")
    _write_web_meta(city, parts, totals, _write_web_parts(city, parts))
    for total in totals:
        print(
            f"{total.name}: {total.parts:,} parts, {total.ground:,} sq ft of ground,"
            f" {total.floor:,} sq ft over all stories"
        )
