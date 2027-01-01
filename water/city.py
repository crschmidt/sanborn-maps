"""Gather what was found on every sheet of a city, and lay it on the ground."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import rasterio
import shapely
from rasterio.windows import Window
from shapely import STRtree
from shapely.geometry import LineString

from georeference.atlas import Atlas
from georeference.bend import BentSheet
from georeference.outlines import read_outlines
from georeference.place import read_bend
from georeference.sheets import read_scan

from .labels import ORDINARY, Label, Text, is_water_main, own_labels, read_strips
from .letters import CLASSES, INPUT, NOT_HYDRANT, TYPES, LetterReader, score
from .merge import Hydrant, Main
from .pipes import Pipe, split_pipe
from .sheets import VERSION, dot_name, is_done, read_marks, sheet_list, write_json

ROADS = ("residential", "primary", "secondary", "tertiary", "unclassified", "trunk", "motorway")
ROADS += ("living_street", "pedestrian", "service")
NEAR_CORNER = 30  # scan pixels from another pipe's end
MIN_HYDRANT = 0.5
MIN_LETTER = 0.6

PAINT_COLOR = 14  # in Lab units
LOOK = 0.4  # meters for each pixel of the map, when looking for paint
MAX_PAINTED = 0.12  # share of a link that may cross painted buildings


@dataclass(frozen=True)
class City:
    """The joined map, and the folder that keeps the progress."""

    atlas: Atlas
    folder: Path

    @property
    def marks(self) -> Path:
        return self.folder / "marks"

    @property
    def labels(self) -> Path:
        return self.folder / "labels"

    def sheets(self) -> list[str]:
        return [sheet for _, _, sheet in sheet_list(self.atlas)]

    @cached_property
    def positions(self) -> dict[str, BentSheet]:
        return {
            f"{volume.folder.name}-{name}": place
            for volume in self.atlas.volumes
            for name, place in read_bend(volume).positions().items()
        }

    @cached_property
    def outlines(self) -> tuple[list[str], STRtree]:
        outlines = read_outlines(self.atlas.outlines_file, self.atlas.crs)
        pieces = [(name, part) for name, shape in outlines.items() for part in shape.geoms]
        return [name for name, _ in pieces], STRtree([part for _, part in pieces])

    def owners(self, places: np.ndarray) -> list[str | None]:
        """The sheet that the joined map shows at each place."""
        names, tree = self.outlines
        owners: list[str | None] = [None] * len(places)
        for place, piece in tree.query(shapely.points(places), predicate="intersects").T:
            owners[place] = names[piece]
        return owners

    @cached_property
    def streets(self) -> list[tuple[str, np.ndarray]]:
        """Today's streets. Those without a name get one that no other has."""
        path = self.atlas.work / "reference" / "streets.json.gz"
        with gzip.open(path) as file:
            saved = json.load(file)
        streets = []
        for index, feature in enumerate(saved["features"]):
            if feature["kind"] == "line" and feature["tags"].get("highway") in ROADS:
                name = feature["tags"].get("name", f"#{index}")
                points = np.array(feature["g"][0], float).reshape(-1, 2) / 10 + saved["origin"]
                if len(points) > 1:
                    streets.append((name, points))
        return streets

    def from_streets(self, shapes: list) -> np.ndarray:
        """Meters from each shape to the nearest street of today."""
        tree = STRtree([LineString(points) for _, points in self.streets])
        nearest = tree.query_nearest(shapes, all_matches=False, return_distance=True)
        return nearest[1]


def read_labels(city: City, ocr: Path) -> None:
    """Read the lettering along every pipe. Like the search, this can stop and go on later."""
    for volume, name, sheet in sheet_list(city.atlas):
        path = city.labels / f"{sheet}.json"
        if is_done(path) or not (city.marks / f"{sheet}.json").exists():
            continue
        pipes = read_marks(city.marks, sheet).pipes
        scan = read_scan(volume, name) if pipes else np.zeros((1, 1, 3), np.uint8)
        texts = read_strips(ocr, city.folder / "strips", scan, pipes)
        rows = [[[t.along, t.above, t.sure, t.text] for t in some] for some in texts]
        write_json(path, {"version": VERSION, "texts": rows})
        print(f"{sheet}: lettering near {sum(map(bool, texts))} of {len(pipes)} pipes", flush=True)


def read_by_hand(city: City) -> dict[str, str]:
    """What was judged by eye: one of CLASSES for each dot, by its name."""
    path = city.folder.parent / "by_hand.json"
    by_hand = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if wrong := [name for name, kind in by_hand.items() if kind not in CLASSES]:
        raise ValueError(f"{path}: use one of {', '.join(CLASSES)} for {', '.join(wrong)}")
    return by_hand


def gather_labels(city: City) -> tuple[np.ndarray, list[str], list[str]]:
    """The pictures, kinds and names of the dots that were judged by eye, to train with."""
    by_hand = read_by_hand(city)
    crops, kinds, names = [], [], []
    for sheet in city.sheets():
        if not any(name.startswith(f"{sheet}-") for name in by_hand):
            continue
        marks = read_marks(city.marks, sheet)
        for dot, crop in zip(marks.dots, marks.crops):
            if (name := dot_name(sheet, dot)) in by_hand:
                crops.append(cv2.resize(crop, (INPUT, INPUT), interpolation=cv2.INTER_AREA))
                kinds.append(by_hand[name])
                names.append(name)
    return np.array(crops, np.uint8).reshape(-1, INPUT, INPUT), kinds, names


def find_hydrants(city: City, networks: list[LetterReader]) -> list[Hydrant]:
    hydrants = []
    by_hand = read_by_hand(city)
    for sheet in city.sheets():
        marks = read_marks(city.marks, sheet)
        if not marks.dots:
            continue
        chances = score(networks, marks.crops)
        sure = 1 - chances[:, CLASSES.index(NOT_HYDRANT)]
        ground = city.positions[sheet].to_ground(np.array([dot[:2] for dot in marks.dots]))
        for dot, place, chance, certain in zip(marks.dots, ground, chances, sure):
            name = dot_name(sheet, dot)
            if name in by_hand:
                kind = by_hand[name]
                if kind != NOT_HYDRANT:
                    hydrants.append(Hydrant(place, kind, 1.0, float(kind in TYPES), sheet, name))
                continue
            if certain < MIN_HYDRANT:
                continue
            letters = chance[2:] / max(certain, 1e-6)
            best = int(letters.argmax())
            kind = CLASSES[2 + best] if letters[best] > MIN_LETTER else "unknown"
            kind_sure = float(letters[best]) if kind != "unknown" else 0.0
            hydrants.append(Hydrant(place, kind, float(certain), kind_sure, sheet, name))
    return hydrants


def split_at_labels(
    pipe: Pipe, labels: list[Label], corners: np.ndarray
) -> list[tuple[Pipe, Label | None]]:
    """Cut a pipe between labels with different sizes, at the corner nearest to the middle."""
    labels = [label for label in labels if label.size or label.service != ORDINARY]
    if not labels:
        return [(pipe, None)]
    first = labels[0]
    for after in labels[1:]:
        if after.size and first.size and after.size != first.size:
            line, meeting = LineString(pipe.points), shapely.points(corners)
            middle = (first.along + after.along) / 2
            near = shapely.line_locate_point(line, meeting)[
                shapely.distance(line, meeting) < NEAR_CORNER
            ]
            near = [at for at in near if first.along < at < after.along]
            parts = split_pipe(pipe, min(near, key=lambda at: abs(at - middle)) if near else middle)
            if parts is None:
                continue
            length = line.length - parts[1].length
            rest = [
                Label(label.along - length, label.size, label.service, label.sure, label.text)
                for label in labels
                if label.along >= after.along
            ]
            return [(parts[0], first), *split_at_labels(parts[1], rest, corners)]
        if after.sure > first.sure and after.size:
            first = after
    return [(pipe, first)]


def find_mains(city: City) -> list[Main]:
    mains = []
    for sheet in city.sheets():
        pipes = read_marks(city.marks, sheet).pipes
        if not pipes:
            continue
        saved = json.loads((city.labels / f"{sheet}.json").read_text(encoding="utf-8"))["texts"]
        for index, pipe in enumerate(pipes):
            texts = [Text(*row) for row in saved[index]]
            if not is_water_main(texts):
                continue
            labels = own_labels(texts)
            corners = [other.points[[0, -1]] for other in pipes if other is not pipe]
            corners = np.vstack(corners) if corners else np.zeros((0, 2))
            for part, label in split_at_labels(pipe, labels, corners):
                line = LineString(city.positions[sheet].to_ground(part.points))
                mains.append(
                    Main(
                        line.simplify(0.15),
                        label.size if label else None,
                        label.service if label else None,
                        label.sure if label else 0.0,
                        label.text if label else "",
                        part.pairs,
                        part.filled,
                        sheet,
                    )
                )
    return mains


class MapPaint:
    """Tells which lines cross painted buildings on the joined map."""

    def __init__(self, atlas: Atlas):
        self.map = rasterio.open(atlas.map_file)
        small = self.map.read(out_shape=(3, self.map.height // 64, self.map.width // 64))
        lab = cv2.cvtColor(np.moveaxis(small, 0, 2).copy(), cv2.COLOR_RGB2LAB)
        drawn = small.min(axis=0) < 250
        self.paper = np.median(lab[drawn][:, 1:], axis=0)

    def blocks(self, line: LineString) -> bool:
        west, south, east, north = line.buffer(2).bounds
        pixel = self.map.res[0]
        left, top = (west - self.map.bounds.left) / pixel, (self.map.bounds.top - north) / pixel
        width, height = (east - west) / pixel, (north - south) / pixel
        shape = max(int((north - south) / LOOK), 1), max(int((east - west) / LOOK), 1)
        picture = self.map.read(
            window=Window(left, top, width, height), out_shape=(3, *shape), boundless=False
        )
        lab = cv2.cvtColor(np.moveaxis(picture, 0, 2).copy(), cv2.COLOR_RGB2LAB).astype(float)
        steps = np.linspace(0, 1, max(int(line.length), 2))
        points = shapely.get_coordinates(
            shapely.line_interpolate_point(line, steps, normalized=True)
        )
        columns = np.clip(((points[:, 0] - west) / LOOK).astype(int), 0, picture.shape[2] - 1)
        rows = np.clip(((north - points[:, 1]) / LOOK).astype(int), 0, picture.shape[1] - 1)
        color = np.hypot(*(lab[rows, columns, 1:] - self.paper).T)
        return float((color > PAINT_COLOR).mean()) > MAX_PAINTED
