"""Find heights that the map writes out, such as "SPIRE 120'" or "30' TO EAVES".

Text recognition works on straight lines of lettering, and the map turns its lettering to follow
each building. So this takes three steps:

1. `crop_buildings` cuts out each large building, turned square to its longest wall.
2. `ocr.swift` reads the crops, using the text recognition built into macOS.
3. `collect_notes` picks out the words that go with heights, and draws each spot on numbered
   sheets to check by eye.

What you find goes into `height_notes.json` or `towers.json` by hand. Many matches are false:
"POWER" looks a lot like "TOWER".
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from .buildings import BuildingPart, load_buildings
from .city import Box, City
from .sheets import contact_sheet, crop_around, save_image

ENLARGE = 1.5  # small lettering reads better enlarged
MARGIN_PX = 130  # some notes are written just outside the building
MAX_CROP_PX = 4200
MIN_BUILDING_M2 = 100
LONG_ROW_PARTS = 60  # a group with more parts than this is cropped building by building
MIN_BUILDING_IN_ROW_M2 = 150
PROCESSES = 4

HEIGHT_WORDS = ["SPIRE", "TOWER", "STEEPLE", "BELFRY", "CUPOLA", "DOME", "EAVES"]
LOOKALIKES = re.compile("P[O0]WER|SQU|EMPIRE|STEE[LR]|ORPHAN|TEMPLE|WATCHM|AVEN|TEVENS|TENEM")
SAME_NOTE_PX = 70  # the same words found twice, from two crops or two directions

SHEET_COLUMNS = 6
NOTES_PER_SHEET = 36
CROP_WIDTH_M = 17
CROP_SIZE = 300


@dataclass
class _TurnedCrop:
    """A rectangle of map, turned by an angle."""

    name: str
    center: np.ndarray
    angle: float  # degrees
    width: float
    height: float


def crop_buildings(city: City) -> None:
    folder = city.work / "notes"
    folder.mkdir(exist_ok=True)
    groups: dict[int, list[BuildingPart]] = defaultdict(list)
    for part in load_buildings(city):
        groups[part.group].append(part)
    crops = [crop for number, group in groups.items() for crop in _plan_crops(city, number, group)]
    with Pool(PROCESSES) as pool:
        placed = dict(pool.imap_unordered(partial(_save_crop, city, folder), crops, chunksize=8))
    (folder / "crops.json").write_text(json.dumps(placed))
    print(f"saved {len(crops)} crops in {folder}")


def _plan_crops(city: City, number: int, group: list[BuildingPart]) -> list[_TurnedCrop]:
    """One crop for the whole group, or one for each large building in a long row."""
    is_long_row = len(group) > LONG_ROW_PARTS
    min_area = MIN_BUILDING_IN_ROW_M2 if is_long_row else MIN_BUILDING_M2
    large = [part for part in group if city.square_meters(part.outline.area) >= min_area]
    if not large:
        return []
    if is_long_row:
        return [
            _square_up(f"{number}_{index}", part.outline, part.outline)
            for index, part in enumerate(large)
        ]
    everything = shapely.union_all([part.outline for part in group])
    main_building = max(large, key=lambda part: part.outline.area).outline
    return [_square_up(f"{number}_0", everything, main_building)]


def _square_up(name: str, shape, building: Polygon) -> _TurnedCrop:
    """A crop that holds all of `shape`, turned to line up with one wall of `building`."""
    start, end = np.array(building.minimum_rotated_rectangle.exterior.coords)[:2]
    angle = np.arctan2(end[1] - start[1], end[0] - start[0])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    turned = shapely.get_coordinates(shape) @ turn
    low, high = turned.min(axis=0) - MARGIN_PX, turned.max(axis=0) + MARGIN_PX
    width, height = np.minimum(high - low, MAX_CROP_PX)
    return _TurnedCrop(name, turn @ ((low + high) / 2), float(np.degrees(angle)), width, height)


def _save_crop(city: City, folder: Path, crop: _TurnedCrop) -> tuple[str, dict]:
    """Save one crop. Returns its name, its size and how to get from it back to the map."""
    cv2.setNumThreads(1)
    reach = int(np.hypot(crop.width, crop.height) / 2) + 8
    x, y = (int(value) for value in crop.center)
    image = city.read_map(Box(x, y, x, y).grown(reach))
    size = int(crop.width * ENLARGE), int(crop.height * ENLARGE)
    to_crop = cv2.getRotationMatrix2D((reach, reach), crop.angle, ENLARGE)
    to_crop[:, 2] += np.array([crop.width, crop.height]) * ENLARGE / 2 - reach
    white = (255, 255, 255)
    turned = cv2.warpAffine(image, to_crop, size, flags=cv2.INTER_CUBIC, borderValue=white)
    save_image(turned, folder / f"{crop.name}.jpg")
    to_map = cv2.invertAffineTransform(to_crop)
    to_map[:, 2] += (x - reach, y - reach)
    return crop.name, {"width": size[0], "height": size[1], "to_map": to_map.tolist()}


@dataclass
class _Note:
    word: str
    point: np.ndarray  # in map pixels
    texts: set[str] = field(default_factory=set)


def _height_word(text: str) -> str | None:
    """The height word in some recognized text, allowing for a letter or two read wrong."""
    if "TOWER" not in text and LOOKALIKES.search(text):
        return None
    for word in re.findall("[A-Z]{4,}", text):
        close = difflib.get_close_matches(word, HEIGHT_WORDS, n=1, cutoff=0.72)
        if close:
            return close[0]
    has_feet_to_eaves = re.search("T[O0] ?E", text) and re.search(r"\d", text)
    return "EAVES" if has_feet_to_eaves else None


def _unturned(turn: int, x: float, y: float) -> tuple[float, float]:
    """Where a point on a crop that was read turned by `turn` degrees lies on the crop itself."""
    return {0: (x, y), 90: (y, 1 - x), 180: (1 - x, 1 - y), 270: (1 - y, x)}[turn]


def collect_notes(city: City) -> None:
    folder = city.work / "notes"
    crops = json.loads((folder / "crops.json").read_text())
    found = []
    for path in sorted(folder.glob("*.tsv")):
        with open(path, errors="replace", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
                text = row["text"].upper()
                word = _height_word(text)
                if word:
                    crop = crops[Path(row["file"]).stem]
                    x, y = _unturned(int(row["turn"]), float(row["x"]), float(row["y"]))
                    point = np.array(crop["to_map"]) @ [x * crop["width"], y * crop["height"], 1]
                    found.append((float(row["confidence"]), word, point, text))

    notes: list[_Note] = []
    for _, word, point, text in sorted(found, key=lambda match: -match[0]):
        for note in notes:
            same_kind = (note.word == "EAVES") == (word == "EAVES")
            if same_kind and np.hypot(*(note.point - point)) < SAME_NOTE_PX:
                break
        else:
            note = _Note(word, point)
            notes.append(note)
        note.texts.add(text)
    notes.sort(key=lambda note: (note.word == "EAVES", note.point[1]))
    _draw_notes(city, notes)
    for number, note in enumerate(notes):
        x, y = note.point
        print(f"{number:3} {note.word:8} x={x:.0f} y={y:.0f}  {' | '.join(sorted(note.texts)[:4])}")


def _draw_notes(city: City, notes: list[_Note]) -> None:
    width = int(CROP_WIDTH_M / city.pixel_m)
    for sheet, start in enumerate(range(0, len(notes), NOTES_PER_SHEET)):
        some = notes[start : start + NOTES_PER_SHEET]
        crops = [crop_around(city, *note.point, width, CROP_SIZE) for note in some]
        path = city.work / "notes" / "sheets" / f"{sheet}.jpg"
        save_image(contact_sheet(crops, SHEET_COLUMNS, first_number=start), path)
