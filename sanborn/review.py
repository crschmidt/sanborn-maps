"""Read doubtful story numbers by eye, and check the tracing against the map."""

from __future__ import annotations

import json

import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi

from .buildings import BuildingPart, Source, load_buildings
from .city import City, save_json_rows
from .export import SURE
from .materials import Material
from .plan import SHRINK, Plan
from .shapes import ring_points
from .sheets import contact_sheet, crop_around, crop_of_part, save_image, square_around
from .stories import Stories

PARTS_PER_SHEET = 150
SHEET_COLUMNS = 15
CROP_SIZE = 104
VIEW_SIZE = 1500
MIN_MISSED_M2 = 20

VIEW_COLORS = {
    Material.WOOD: (0, 40, 220),
    Material.BRICK: (90, 0, 150),
    Material.SPECIAL: (0, 0, 0),
    Material.STONE: (220, 0, 0),
    Material.FIREPROOF: (0, 130, 0),
}


def _is_doubtful(part: BuildingPart) -> bool:
    unsure = part.source == Source.NETWORK and part.confidence < SURE
    return unsure or part.source == Source.GUESS


def make_review_sheets(city: City, min_area_m2: float) -> None:
    """Draw every part whose number is missing or unclear, largest first."""
    doubtful = [
        part
        for part in load_buildings(city)
        if _is_doubtful(part) and city.square_meters(part.outline.area) >= min_area_m2
    ]
    doubtful.sort(key=lambda part: -part.outline.area)
    folder = city.work / "review"
    for number, start in enumerate(range(0, len(doubtful), PARTS_PER_SHEET)):
        some = doubtful[start : start + PARTS_PER_SHEET]
        crops = [crop_of_part(city, part.outline, CROP_SIZE) for part in some]
        save_image(contact_sheet(crops, SHEET_COLUMNS), folder / f"{number}.jpg")
        middles = [part.outline.representative_point() for part in some]
        points = [[round(middle.x, 1), round(middle.y, 1)] for middle in middles]
        (folder / f"{number}.json").write_text(json.dumps(points))
    print(f"drew {len(doubtful)} parts in {folder}")


def save_answers(city: City, sheet: int, answers: list[str]) -> None:
    """Save readings such as "12=2.5B" for a sheet, or "12=none" if there is no number."""
    points = json.loads((city.work / "review" / f"{sheet}.json").read_text())
    readings = city.read_data("stories_by_eye.json", [])
    for answer in answers:
        crop, _, text = answer.partition("=")
        x, y = points[int(crop)]
        stories = None if text == "none" else str(Stories.parse(text))
        # Drop any older reading of the same spot.
        readings = [reading for reading in readings if (reading["x"], reading["y"]) != (x, y)]
        readings.append({"x": x, "y": y, "stories": stories})
    save_json_rows(readings, city.data / "stories_by_eye.json")
    print(f"{len(readings)} readings saved. Run assemble and export to use them.")


def draw_view(city: City, x_m: float, y_m: float, width_m: float) -> None:
    """Draw the finished outlines over one square of the map, to see what was missed."""
    x, y, width = (int(value / city.pixel_m) for value in (x_m, y_m, width_m))
    box = square_around(x, y, width)
    image = crop_around(city, x, y, width, VIEW_SIZE)
    scale = VIEW_SIZE / width
    for part in load_buildings(city):
        if part.outline.intersects(shapely.box(*box)):
            rings = [
                ((ring - (box.left, box.top)) * scale).astype(np.int32)
                for ring in ring_points(part.outline)
            ]
            cv2.polylines(image, rings, True, VIEW_COLORS[part.material], 2, cv2.LINE_AA)
    path = city.work / "view.jpg"
    save_image(image, path)
    print("drew", path)


def list_missed(city: City) -> None:
    """List the largest areas of building color that no finished part covers."""
    colored = np.asarray(Plan.load(city).patches) > 0
    covered = np.zeros(colored.shape, np.uint8)
    for part in load_buildings(city):
        outer_ring = (ring_points(part.outline)[0] / SHRINK).astype(np.int32)
        cv2.fillPoly(covered, [outer_ring], 1)
    near_covered = cv2.dilate(covered, np.ones((5, 5), np.uint8)) > 0
    missed = ndi.binary_opening(colored & ~near_covered, np.ones((3, 3)))

    labels, count = ndi.label(missed)
    pixel_m = SHRINK * city.pixel_m
    area_m2 = np.bincount(labels.ravel(), minlength=count + 1) * pixel_m**2
    area_m2[0] = 0
    places = ndi.find_objects(labels)
    print("  x (m)   y (m)  area (m2)")
    for area in np.argsort(-area_m2)[:40]:
        if area_m2[area] > MIN_MISSED_M2:
            rows, columns = places[area - 1]
            x = (columns.start + columns.stop) / 2 * pixel_m
            y = (rows.start + rows.stop) / 2 * pixel_m
            print(f"{x:7.0f} {y:7.0f} {area_m2[area]:10.0f}")
