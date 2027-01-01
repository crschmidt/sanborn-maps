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
from .plan import SHRINK, Plan, chunk_at, load_plans, region_of
from .shapes import ring_points
from .sheets import contact_sheet, crop_around, crop_of_part, save_image, square_around
from .stories import parse_label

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
    Material.IRON: (0, 190, 190),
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
    """Save readings such as "12=2.5B" or "12=1=3". "12=none" says that there is no number."""
    points = json.loads((city.work / "review" / f"{sheet}.json").read_text())
    readings = city.read_data("stories_by_eye.json", [])
    for answer in answers:
        crop, _, text = answer.partition("=")
        x, y = points[int(crop)]
        stories = None if text == "none" else text
        if stories:
            parse_label(stories)  # stops here if it isn't a story number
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
    outer_rings = [ring_points(part.outline)[0] for part in load_buildings(city)]
    missed = [found for plan in load_plans(city) for found in _missed_in_region(plan, outer_rings)]
    pixel_m = SHRINK * city.pixel_m
    print("  x (m)   y (m)  area (m2)")
    for area, x, y in sorted(missed, reverse=True)[:40]:
        if area * pixel_m**2 > MIN_MISSED_M2:
            print(f"{x * city.pixel_m:7.0f} {y * city.pixel_m:7.0f} {area * pixel_m**2:10.0f}")


def _missed_in_region(plan: Plan, outer_rings: list[np.ndarray]) -> list[tuple[int, float, float]]:
    """Each missed area whose middle is in the plan's region: its size in pixels of the small copy,
    and where its middle is, in map pixels."""
    colored = np.asarray(plan.patches) > 0
    covered = np.zeros(colored.shape, np.uint8)
    for ring in outer_rings:
        cv2.fillPoly(covered, [((ring - plan.corner) / SHRINK).astype(np.int32)], 1)
    near_covered = cv2.dilate(covered, np.ones((5, 5), np.uint8)) > 0
    labels, count = ndi.label(ndi.binary_opening(colored & ~near_covered, np.ones((3, 3))))
    area = np.bincount(labels.ravel(), minlength=count + 1)
    found = []
    for number, (rows, columns) in enumerate(ndi.find_objects(labels), start=1):
        x = plan.corner[0] + (columns.start + columns.stop) / 2 * SHRINK
        y = plan.corner[1] + (rows.start + rows.stop) / 2 * SHRINK
        if region_of(chunk_at(int(x), int(y))) == plan.region:
            found.append((int(area[number]), x, y))
    return found
