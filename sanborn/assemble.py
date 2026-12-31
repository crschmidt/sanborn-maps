"""Step 6: combine the outlines, the story numbers and the corrections into finished buildings.

Corrections made by hand are tied to a point on the map, not to a part's number. They stay right
when a change to the tracing numbers the parts differently.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from .buildings import BuildingPart, Source, save_buildings
from .city import City
from .materials import Material
from .measure import load_appearances
from .reader import CLASSES, Readings
from .shapes import DisjointSets, largest_polygon
from .stories import METERS_PER_FOOT, ONE_STORY, Stories
from .trace import load_traced_parts, traced_chunks

# Areas are in square pixels unless the name says otherwise. 400 of them make a square meter.
MIN_PART_AREA = 250

MIN_INKED_SHARE = 0.3  # an outline with less ink than this is water or a stain

MIN_DUPLICATE_OVERLAP = 0.5  # of the smaller part
SIMILAR_SIZE = 1.02

STONE_GAP_PX = 14  # blue ink is mottled: close gaps in it up to twice this wide
MIN_STONE_COURTYARD_AREA = 8000
MIN_COURTYARD_AREA = 2400

MIN_NUMBER_SCORE = 0.35  # the least chance of being any number at all for a cluster to count
MIN_SECOND_SCORE = 0.6

MIN_SHARED_WALL_PX = 12
MIN_NUMBERED_AREA_M2 = 14  # parts smaller than this are taken to have one story

STAIN_TRIM_PX = 40
SPIRE_WALL_SHARE = 0.45  # how far up a spire starts, where the map gives only its full height
MIN_TOWER_OVERLAP = 0.02  # of the tower's own area
MIN_LEFTOVER_M2 = 3


class PartFinder:
    """Finds parts by position. It keeps the outlines as they were when it was made."""

    def __init__(self, parts: list[BuildingPart]):
        self._tree = shapely.STRtree([part.outline for part in parts])

    def at(self, x: float, y: float) -> list[int]:
        return [int(index) for index in self._tree.query(Point(x, y), predicate="within")]

    def touching(self, shape: Polygon) -> list[int]:
        return [int(index) for index in self._tree.query(shape, predicate="intersects")]


def _outlines(parts: list[BuildingPart]) -> np.ndarray:
    return np.array([part.outline for part in parts])


def _touching_pairs(parts: list[BuildingPart]) -> tuple[np.ndarray, np.ndarray]:
    """The positions of every two parts that touch or overlap, each pair once."""
    outlines = _outlines(parts)
    first, second = shapely.STRtree(outlines).query(outlines, predicate="intersects")
    once = first < second
    return first[once], second[once]


# ---- Outlines ----


def _load_parts(city: City) -> list[BuildingPart]:
    parts = []
    for chunk in traced_chunks(city):
        for index, traced in enumerate(load_traced_parts(city, chunk)):
            outline = traced.outline
            if not outline.is_valid:
                outline = largest_polygon(outline.buffer(0))
            if outline.area >= MIN_PART_AREA:
                parts.append(BuildingPart(traced.material, outline, (chunk, index)))
    return parts


def _without_stains(city: City, parts: list[BuildingPart]) -> list[BuildingPart]:
    """Drop shoreline tint and paper stains: areas of color that nobody outlined in ink."""
    appearances = load_appearances(city)

    def is_building(part: BuildingPart) -> bool:
        look = appearances[part.traced_as]
        too_pale = part.material == Material.STONE and look.red > city.colors.max_stone_red
        return look.inked_share >= MIN_INKED_SHARE and not too_pale

    return [part for part in parts if is_building(part)]


def _without_duplicates(parts: list[BuildingPart]) -> list[BuildingPart]:
    """Drop second copies. A building near the edge of two windows can be traced in both."""
    first, second = _touching_pairs(parts)
    chunk = np.array([part.traced_as[0] for part in parts])
    different_windows = chunk[first] != chunk[second]
    first, second = first[different_windows], second[different_windows]
    outlines = _outlines(parts)
    area = shapely.area(outlines)
    overlap = shapely.area(shapely.intersection(outlines[first], outlines[second]))

    dropped: set[int] = set()
    for pair in np.argsort(-overlap, kind="stable"):
        one, other = int(first[pair]), int(second[pair])
        if one in dropped or other in dropped:
            continue
        if overlap[pair] >= MIN_DUPLICATE_OVERLAP * min(area[one], area[other]):
            dropped.add(other if area[other] <= area[one] * SIMILAR_SIZE else one)
    return [part for index, part in enumerate(parts) if index not in dropped]


def _mend_stone(parts: list[BuildingPart]) -> None:
    """Close the ragged pinholes that mottled blue ink leaves in stone buildings."""
    stone = [part for part in parts if part.material == Material.STONE]
    for part in stone:
        mended = part.outline.buffer(STONE_GAP_PX, join_style="mitre")
        mended = largest_polygon(mended.buffer(-STONE_GAP_PX, join_style="mitre"))
        courtyards = [
            hole for hole in mended.interiors if Polygon(hole).area > MIN_STONE_COURTYARD_AREA
        ]
        part.outline = Polygon(mended.exterior, courtyards)
    # Mending can make neighbors overlap a little.
    for index, part in enumerate(stone):
        for earlier in stone[:index]:
            if part.outline.intersects(earlier.outline):
                part.outline = largest_polygon(part.outline.difference(earlier.outline))


def _fill_letter_holes(parts: list[BuildingPart]) -> None:
    """Fill small holes that large lettering leaves, unless another part sits inside."""
    middles = shapely.STRtree([part.outline.representative_point() for part in parts])

    def is_real(hole) -> bool:
        area = Polygon(hole)
        return area.area > MIN_COURTYARD_AREA or len(middles.query(area, predicate="contains")) > 0

    for part in parts:
        if part.outline.interiors:
            holes = [hole for hole in part.outline.interiors if is_real(hole)]
            part.outline = Polygon(part.outline.exterior, holes)


# ---- Story numbers ----


def _apply_readings(city: City, parts: list[BuildingPart]) -> None:
    """Give each part the most convincing number the network found in it."""
    readings = Readings.load(city)
    part_at = {part.traced_as: part for part in parts}
    number_scores = readings.scores[:, 1:]  # the first class is "not a number"
    best = number_scores.argmax(axis=1)

    found = defaultdict(list)
    for cluster in np.flatnonzero(1 - readings.scores[:, 0] > MIN_NUMBER_SCORE):
        part = part_at.get((int(readings.chunk[cluster]), int(readings.part[cluster])))
        if part is not None:
            score = float(number_scores[cluster, best[cluster]])
            found[part.traced_as].append((score, CLASSES[best[cluster] + 1]))

    for traced_as, numbers in found.items():
        numbers.sort(reverse=True)
        confidence, number = numbers[0]
        if number == "1":
            # Roof lines and wall ticks look like a 1, so any other clear number beats it.
            others = [n for score, n in numbers if n != "1" and score > MIN_SECOND_SCORE]
            number = others[0] if others else number
        part = part_at[traced_as]
        part.stories = Stories.parse(number)
        part.confidence = confidence
        part.source = Source.NETWORK


def _apply_readings_by_eye(city: City, parts: list[BuildingPart], finder: PartFinder) -> None:
    """These win over the network. A reading of `null` means that there is no number."""
    for reading in city.read_data("stories_by_eye.json", []):
        for index in finder.at(reading["x"], reading["y"]):
            part = parts[index]
            if reading["stories"] is None:
                part.stories, part.confidence, part.source = None, 0.0, Source.GUESS
            else:
                part.stories = Stories.parse(reading["stories"])
                part.confidence, part.source = 1.0, Source.EYE


def _group_and_find_neighbors(parts: list[BuildingPart]) -> dict[int, list[tuple[float, int]]]:
    """Number the groups of parts that share walls.

    Returns each part's neighbors as (length of shared wall, position of the neighbor).
    """
    outlines = _outlines(parts)
    first, second = _touching_pairs(parts)
    shared = shapely.length(shapely.intersection(outlines[first], outlines[second]))
    groups = DisjointSets(len(parts))
    neighbors = defaultdict(list)
    for one, other, length in zip(first.tolist(), second.tolist(), shared.tolist()):
        if length > MIN_SHARED_WALL_PX:
            groups.join(one, into=other)
            neighbors[one].append((length, other))
            neighbors[other].append((length, one))
    for index, part in enumerate(parts):
        part.group = groups.find(index)
    return neighbors


def _guess_missing_stories(
    city: City, parts: list[BuildingPart], neighbors: dict[int, list[tuple[float, int]]]
) -> None:
    """Small parts get one story. Others copy the neighbor they share the most wall with."""
    unread = [index for index, part in enumerate(parts) if part.stories is None]
    for _ in range(3):  # a guess can be passed on to the next part along
        for index in unread:
            part = parts[index]
            if part.stories is not None:
                continue
            if city.square_meters(part.outline.area) < MIN_NUMBERED_AREA_M2:
                part.stories = ONE_STORY
                continue
            alike = [
                (length, str(parts[other].stories), parts[other].stories)
                for length, other in neighbors[index]
                if parts[other].stories and parts[other].material == part.material
            ]
            if alike:
                part.stories = max(alike, key=lambda neighbor: neighbor[:2])[2]
    for index in unread:
        parts[index].stories = parts[index].stories or ONE_STORY


# ---- Corrections and heights ----


def _apply_fixes(city: City, parts: list[BuildingPart], finder: PartFinder) -> set[int]:
    """Make the one-off corrections in `fixes.json`. Returns the positions of parts to remove."""
    remove = set()
    for fix in city.read_data("fixes.json", []):
        for index in finder.at(fix["x"], fix["y"]):
            part = parts[index]
            match fix["fix"]:
                case "remove":
                    remove.add(index)
                case "set_wood":
                    part.material = Material.WOOD
                case "set_fireproof":
                    part.material = Material.FIREPROOF
                case "set_one_story":
                    part.stories, part.source = ONE_STORY, Source.GUESS
                case "trim":  # cut off a thin stain that got traced with the building
                    trimmed = part.outline.buffer(-STAIN_TRIM_PX, join_style="mitre")
                    part.outline = largest_polygon(
                        trimmed.buffer(STAIN_TRIM_PX, join_style="mitre")
                    )
                case unknown:
                    raise ValueError(f"fixes.json has an unknown fix: {unknown}")
    return remove


def _feet(feet: float) -> float:
    return round(feet * METERS_PER_FOOT, 2)


def _apply_height_notes(city: City, parts: list[BuildingPart], finder: PartFinder) -> None:
    """Use the heights that the map writes out, which are better than counting stories."""
    for note in city.read_data("height_notes.json", []):
        for index in finder.at(note["x"], note["y"]):
            part = parts[index]
            part.source = Source.MAP_NOTE
            if "as_tall_as" in note:  # "1=2" on the map: one story as tall as two
                part.stories = Stories.parse(note["stories"])
                part.height_m = Stories.parse(note["as_tall_as"]).height_m(part.material)
            elif "spire_ft" in note:
                part.height_m = _feet(note["spire_ft"] * SPIRE_WALL_SHARE)
                part.spire_m = _feet(note["spire_ft"])
            else:
                part.height_m = _feet(note["wall_ft"])


def _add_towers(city: City, parts: list[BuildingPart], finder: PartFinder) -> set[int]:
    """Cut out the towers that the map draws inside a larger building, as parts of their own.

    Returns the positions of parts that a tower covers completely.
    """
    covered = set()
    for tower in city.read_data("towers.json", []):
        outline = Polygon(tower["corners"])
        overlap = {
            index: parts[index].outline.intersection(outline).area
            for index in finder.touching(outline)
        }
        under = [index for index in overlap if overlap[index] > MIN_TOWER_OVERLAP * outline.area]
        if not under:
            print(f"no building found under the tower {tower['name']}")
            continue
        for index in under:
            rest = largest_polygon(parts[index].outline.difference(outline))
            if city.square_meters(rest.area) < MIN_LEFTOVER_M2:
                covered.add(index)
            else:
                parts[index].outline = rest
        body = parts[max(under, key=overlap.get)]
        parts.append(
            replace(
                body,
                material=Material.from_label(tower["material"]),
                outline=outline,
                stories=Stories.parse(tower["stories"]) if "stories" in tower else body.stories,
                source=Source.MAP_NOTE,
                confidence=1.0,
                height_m=_feet(tower["wall_ft"]),
                spire_m=_feet(tower.get("spire_ft", 0)),
            )
        )
    return covered


def assemble_city(city: City) -> None:
    traced = _load_parts(city)
    parts = _without_stains(city, traced)
    print(f"dropped {len(traced) - len(parts)} stains and patches of water")
    before = len(parts)
    parts = _without_duplicates(parts)
    print(f"dropped {before - len(parts)} duplicates")
    _mend_stone(parts)
    _fill_letter_holes(parts)
    parts = [part for part in parts if part.outline.area >= MIN_PART_AREA]

    finder = PartFinder(parts)
    _apply_readings(city, parts)
    _apply_readings_by_eye(city, parts, finder)
    neighbors = _group_and_find_neighbors(parts)
    _guess_missing_stories(city, parts, neighbors)

    remove = _apply_fixes(city, parts, finder)
    for part in parts:
        part.height_m = part.stories.height_m(part.material)
    _apply_height_notes(city, parts, finder)
    remove |= _add_towers(city, parts, finder)
    parts = [part for index, part in enumerate(parts) if index not in remove]

    save_buildings(city, parts)
    sources = Counter(part.source for part in parts)
    print(f"{len(parts)} building parts in {len({part.group for part in parts})} groups")
    print("heights:", ", ".join(f"{count} {source}" for source, count in sources.most_common()))
