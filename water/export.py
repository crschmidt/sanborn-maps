"""Write the results as GeoJSON, in longitude and latitude."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.warp import transform_geom
from shapely.geometry import Point, mapping
from shapely.geometry.base import BaseGeometry

from .letters import TYPES
from .links import Link
from .merge import Hydrant, Main

GEOJSON_CRS = "EPSG:4326"
DECIMALS = 7  # of a degree, which is about a centimeter
FAR_FROM_STREET = 16.0  # meters. Streets have moved since, so this is only a warning.

DRAWN, INFERRED = "drawn", "inferred"
NOTE = (
    "From Sanborn fire insurance maps, read by machine. A street without hydrants or pipes "
    "here does not mean that there were none: the maps leave many out, and some were missed."
)
LINK_NOTE = (
    "Guesses. The map does not draw these stretches. Each connects two drawn pipes that face each "
    "other and have the same printed size. " + NOTE
)


def write_geojson(
    path: Path, note: str, crs: str, features: Iterable[tuple[BaseGeometry, dict[str, Any]]]
) -> None:
    lines = []
    for shape, properties in features:
        geometry = transform_geom(crs, GEOJSON_CRS, mapping(shape), precision=DECIMALS)
        feature = {"type": "Feature", "properties": properties, "geometry": geometry}
        lines.append(json.dumps(feature, separators=(",", ":"), ensure_ascii=False))
    head = json.dumps({"type": "FeatureCollection", "note": note})[:-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + ', "features": [\n' + ",\n".join(lines) + "\n]}\n", encoding="utf-8")


def _place_warning(distance: float) -> dict[str, Any]:
    return {"far_from_street": True} if distance > FAR_FROM_STREET else {}


def hydrant_features(hydrants: list[Hydrant], from_streets: np.ndarray):
    for index, (hydrant, distance) in enumerate(zip(hydrants, from_streets)):
        properties = {
            "id": f"h{index + 1}",
            "evidence": DRAWN,
            "type": TYPES.get(hydrant.kind),
            "type_confidence": round(hydrant.kind_sure, 2),
            "confidence": round(hydrant.sure, 2),
            "sheet": hydrant.sheet,
            "also_on": hydrant.also_on,
            "dot": hydrant.name,
        }
        if hydrant.other_kinds:
            properties["type_on_other_sheets"] = [TYPES[kind] for kind in hydrant.other_kinds]
        yield Point(hydrant.place), properties | _place_warning(distance)


def pipe_confidence(main: Main) -> float:
    """Higher for longer, more regular pipes, with a label, or drawn on two sheets.

    This ranks the pipes. It is not a measured chance of being right.
    """
    sure = 0.45 + 0.05 * min(main.pairs, 6) + 0.15 * (main.filled - 0.45)
    sure += 0.15 if main.size else 0
    sure += 0.1 if main.also_on else 0
    return round(min(sure, 0.99), 2)


def main_features(mains: list[Main], from_streets: np.ndarray):
    for index, (main, distance) in enumerate(zip(mains, from_streets)):
        properties = {
            "id": f"p{index + 1}",
            "evidence": DRAWN,
            "size_inches": main.size,
            "size_confidence": round(main.size_sure, 2),
            "service": main.service,
            "label": main.label,
            "length_m": round(main.line.length, 1),
            "confidence": pipe_confidence(main),
            "sheet": main.sheet,
            "also_on": main.also_on,
        }
        yield main.line, properties | _place_warning(distance)


def link_confidence(link: Link, mains: list[Main]) -> float:
    """Ranks the links. Short, well aimed ones between two printed sizes come first."""
    one, other = (mains[index] for index in link.mains)
    sure = 0.85 - 0.0015 * link.line.length - 0.04 * link.aside
    sure -= 0.15 if link.follows == "street" else 0
    sure -= 0.1 if not (one.size and other.size) else 0
    return round(float(np.clip(sure, 0.1, 0.9)), 2)


def link_features(links: list[Link], mains: list[Main]):
    for index, link in enumerate(links):
        one, other = (mains[end] for end in link.mains)
        yield (
            link.line,
            {
                "id": f"i{index + 1}",
                "evidence": INFERRED,
                "size_inches": link.size,
                "service": one.service or other.service,
                "sizes_printed": int(bool(one.size)) + int(bool(other.size)),
                "follows": link.follows,
                "connects": [f"p{end + 1}" for end in link.mains],
                "length_m": round(link.line.length, 1),
                "confidence": link_confidence(link, mains),
                "sheets": sorted({one.sheet, other.sheet}),
            },
        )
