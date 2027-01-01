"""Step 8: combine the outlines, the story numbers and the corrections into finished buildings.

Corrections made by hand are tied to a point on the map, not to a part's number. They stay right
when a change to the tracing numbers the parts differently.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.affinity import scale
from shapely.geometry import Point, Polygon

from .buildings import BuildingPart, Mansard, Source, save_buildings
from .city import City
from .feet import FeetMark, load_feet_marks
from .fronts import are_front_and_rear, choose_front
from .kinks import remove_kinks
from .mansards import load_mansard_marks
from .materials import Material
from .measure import load_appearances
from .originals import find_zooms
from .reader import Readings, load_equals, model_for
from .shapes import DisjointSets, largest_polygon
from .stories import METERS_PER_FOOT, ONE_STORY, Stories, parse_label
from .trace import load_traced_parts, traced_chunks

# Areas are in square pixels unless the name says otherwise. 400 of them make a square meter.
MIN_PART_AREA = 250

MIN_INKED_SHARE = 0.3  # an outline with less ink than this is water or a stain

MIN_DUPLICATE_OVERLAP = 0.5  # of the smaller part
SIMILAR_SIZE = 1.02

STONE_GAP_PX = 14  # blue ink is mottled: close gaps in it up to twice this wide
MIN_STONE_COURTYARD_AREA = 8000
MIN_COURTYARD_AREA = 2400

ALARM_BOX_RADIUS_M = (1.5, 2.8)  # as drawn on the map, on a sheet of the usual scale
MIN_ALARM_BOX_ROUNDNESS = 0.73  # share of the smallest circle around it. A square has 0.64

MIN_NUMBER_SCORE = 0.35  # the least chance of being any number at all for a cluster to count
MIN_SECOND_SCORE = 0.6
MIN_SCORE_AGAINST_WEAK_ONE = 0.4  # instead of that, where the 1 isn't clear either
WEAK_ONE_SCORE = 0.8
LOOK_LIKE_LETTERS = ("5", "6")  # the S of a shed or of flats, and an O
MIN_END_SCORE = 0.9  # for the numbers at the front and the rear of a building
MIN_BASEMENT_SCORE = 0.5
MIN_HALF_STORY_SCORE = 0.7

MAX_FRONT_WIDTH_M = 3.5
FRONT_REACH_PX = 5
MIN_FRONT_SHARED = 0.3  # of the front's outline, along the building behind it

# Heights in feet that the network read. Anything doubtful is left out.
FEET_LIMITS = (12, 200)
MIN_FEET_SCORE = 0.9
MAX_ODD_FEET = 100  # a height that doesn't suit the stories is a tower's or a dome's above this
MIN_FEET_PER_STORY = 8.5
MAX_FEET_PER_STORY, MAX_FEET_BESIDES = 14, 20
MAX_FEET_SPREAD = 1.1  # between the largest and smallest of several heights in one part
SAME_INK_PX = 14  # a story number this close to the middle of a height is one of its digits

MIN_SHARED_WALL_PX = 12
MIN_NUMBERED_AREA_M2 = 14  # parts smaller than this are taken to have one story
MAX_PORCH_WIDTH_M = 3.2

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
        if part.material != Material.STONE:
            return look.inked_share >= MIN_INKED_SHARE
        pale = look.red > city.colors.max_stone_red
        return look.inked_share >= max(MIN_INKED_SHARE, city.min_stone_ink) and not pale

    return [part for part in parts if is_building(part)]


def _without_alarm_boxes(city: City, parts: list[BuildingPart]) -> list[BuildingPart]:
    """Drop the red circles that mark fire alarm boxes, and close the holes they leave."""
    outlines = _outlines(parts)
    zooms = find_zooms(city, shapely.get_coordinates(shapely.centroid(outlines)))
    low, high = ALARM_BOX_RADIUS_M
    largest = np.pi * (high * zooms / city.pixel_m) ** 2
    is_brick = np.array([part.material == Material.BRICK for part in parts])
    small = np.flatnonzero(is_brick & (shapely.area(outlines) < largest))
    # A line through the number can split a circle, so look at touching pairs as well. Large
    # chimneys are circles too, but cut into more pieces.
    joined = shapely.get_parts(shapely.union_all(shapely.buffer(outlines[small], 2)))
    whole, _ = shapely.STRtree(outlines[small]).query(joined, "contains")
    pairs = joined[np.bincount(whole, minlength=len(joined)) == 2]
    shapes = np.r_[outlines[small], shapely.buffer(pairs, -2)]
    radius = shapely.minimum_bounding_radius(shapes)
    with np.errstate(divide="ignore", invalid="ignore"):
        roundness = shapely.area(shapes) / (np.pi * radius**2)
    radius_m = radius * city.pixel_m
    radius_m /= find_zooms(city, shapely.get_coordinates(shapely.centroid(shapes)))
    alarm_boxes = shapes[
        (radius_m > low) & (radius_m < high) & (roundness > MIN_ALARM_BOX_ROUNDNESS)
    ]

    dropped = set()
    tree = shapely.STRtree(outlines)
    for alarm_box in alarm_boxes:
        around = alarm_box.buffer(3)
        for index in tree.query(around).tolist():
            whole = parts[index].outline
            if around.covers(whole):
                dropped.add(index)
            else:
                holes = [ring for ring in whole.interiors if not _fits_around(ring, alarm_box)]
                parts[index].outline = Polygon(whole.exterior, holes)
    return [part for index, part in enumerate(parts) if index not in dropped]


def _fits_around(ring, shape: Polygon) -> bool:
    """Whether a hole is there for this shape, and isn't a courtyard that it stands in."""
    hole = Polygon(ring)
    return hole.contains(shape.centroid) and hole.area < 1.5 * shape.area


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


def _straighten_kinks(city: City, parts: list[BuildingPart]) -> int:
    """Take small kinks out of the walls, and return how many there were.

    What counts as small depends on how large the sheet was drawn.
    """
    total = 0
    zooms = find_zooms(city, shapely.get_coordinates(shapely.point_on_surface(_outlines(parts))))
    for zoom in np.unique(zooms).tolist():
        members = np.flatnonzero(zooms == zoom).tolist()
        # Sizes are halved and doubled exactly, so walls that parts share stay shared.
        as_drawn = [
            scale(parts[index].outline, 1 / zoom, 1 / zoom, origin=(0, 0)) for index in members
        ]
        outlines, count = remove_kinks(as_drawn)
        for index, outline in zip(members, outlines):
            parts[index].outline = scale(outline, zoom, zoom, origin=(0, 0))
        total += count
    return total


# ---- Story numbers ----


class _Number(NamedTuple):
    score: float
    text: str
    place: tuple[float, float]  # in map pixels


def _in_heights(city: City, centers: np.ndarray, marks: list[FeetMark]) -> np.ndarray:
    """Which clusters of ink are the digits of a height in feet, and not a number of stories."""
    clear = [mark.center for mark in marks if mark.score >= MIN_FEET_SCORE]
    if not clear:
        return np.zeros(len(centers), bool)
    distance, _ = cKDTree(clear).query(centers)
    return distance < SAME_INK_PX * find_zooms(city, centers)


def _find_heights(finder: PartFinder, marks: list[FeetMark]) -> dict[int, FeetMark]:
    """The best height in feet for each part, by its position. None where two of them disagree."""
    found = defaultdict(list)
    for mark in marks:
        if mark.score >= MIN_FEET_SCORE and FEET_LIMITS[0] <= mark.feet <= FEET_LIMITS[1]:
            for index in finder.at(*mark.center):
                found[index].append(mark)
    heights = {}
    for index, inside in found.items():
        feet = [mark.feet for mark in inside]
        if max(feet) <= MAX_FEET_SPREAD * min(feet):
            heights[index] = max(inside, key=lambda mark: mark.score)
    return heights


def _is_too_low(feet: int, stories: Stories) -> bool:
    """Whether a building can't be this low. That catches 84' read as 24' in a 6B building."""
    return feet < MIN_FEET_PER_STORY * stories.count


def _is_too_high(feet: int, stories: Stories) -> bool:
    return feet > MAX_FEET_PER_STORY * stories.count + MAX_FEET_BESIDES


def _apply_readings(
    city: City, parts: list[BuildingPart], marks: list[FeetMark], heights: dict[int, FeetMark]
) -> None:
    """Give each part the most convincing number the network found in it.

    Where its height in feet is known, a number that suits the height beats one that doesn't.
    """
    readings = Readings.load(city)
    classes = model_for(city).classes
    part_at = {part.traced_as: part for part in parts}
    height_at = {parts[index].traced_as: mark.feet for index, mark in heights.items()}
    number_scores = readings.scores[:, 1:]  # the first class is "not a number"
    best = number_scores.argmax(axis=1)

    found = defaultdict(list)
    is_number = 1 - readings.scores[:, 0] > MIN_NUMBER_SCORE
    is_number &= ~_in_heights(city, readings.center, marks)
    for cluster in np.flatnonzero(is_number):
        part = part_at.get((int(readings.chunk[cluster]), int(readings.part[cluster])))
        if part is not None:
            score = float(number_scores[cluster, best[cluster]])
            place = tuple(readings.center[cluster].tolist())
            found[part.traced_as].append(_Number(score, classes[best[cluster] + 1], place))

    tree = shapely.STRtree(_outlines(parts))
    for traced_as, numbers in found.items():
        part = part_at[traced_as]
        numbers.sort(reverse=True)
        if traced_as in height_at:
            feet = height_at[traced_as]
            stories = [Stories.parse(number.text) for number in numbers]
            suits = [not (_is_too_low(feet, s) or _is_too_high(feet, s)) for s in stories]
            numbers = [number for number, fits in zip(numbers, suits) if fits] or numbers
        if city.crowded:
            numbers = _front_first(city, part.outline, _most_telling(numbers), tree)
        confidence, number, _ = numbers[0]
        if number == "1":
            others = [n for n in numbers if n.text != "1" and _beats_a_one(city, n, confidence)]
            number = others[0].text if others else number
        part.stories = Stories.parse(number)
        part.confidence = confidence
        part.source = Source.NETWORK
    if city.crowded:
        _read_fronts(city, parts, tree)

    for label in sorted(load_equals(city), key=lambda label: label.score):
        part = part_at.get((label.chunk, label.part))
        if part is not None:
            part.stories, part.as_tall_as = label.stories, label.as_tall_as
            part.confidence, part.source = label.score, Source.NETWORK


def _beats_a_one(city: City, number: _Number, one_score: float) -> bool:
    """Roof lines and wall ticks look like a 1, so any other clear number beats it."""
    is_sure_digit = number.text not in LOOK_LIKE_LETTERS
    if city.crowded and one_score < WEAK_ONE_SCORE and is_sure_digit:
        return number.score > MIN_SCORE_AGAINST_WEAK_ONE
    return number.score > MIN_SECOND_SCORE


def _most_telling(numbers: list[_Number]) -> list[_Number]:
    """Among clear numbers, prefer a basement or a half story.

    Notes such as "offices 2nd to 5th" put plain digits inside a building. Hardly anything but a
    story number looks like 4B or 2½.
    """
    for mark, least in (("B", MIN_BASEMENT_SCORE), (".5", MIN_HALF_STORY_SCORE)):
        telling = [n for n in numbers if mark in n.text and n.score > least]
        if telling:
            return telling
    return numbers


def _front_first(
    city: City, outline: Polygon, numbers: list[_Number], tree: shapely.STRtree
) -> list[_Number]:
    """Where a building has one number at the front and another at the rear, use the front one."""
    clear = [n for n in numbers if n.text != "1" and n.score > MIN_END_SCORE]
    for other in clear[1:]:
        ends = clear[0].place, other.place
        if other.text == clear[0].text or _may_be_a_letter(clear[0], other):
            continue
        if are_front_and_rear(*ends, outline, city.pixel_m):
            front = choose_front([(n.text, n.place) for n in (clear[0], other)], tree, city.pixel_m)
            return [other, *numbers] if front == other.text else numbers
    return numbers


def _read_fronts(city: City, parts: list[BuildingPart], tree: shapely.STRtree) -> None:
    """Give a building the number that is written on its stone or iron front.

    Such a front is a narrow strip, and may be traced as a part of its own.
    """
    half_width = MAX_FRONT_WIDTH_M / 2 / city.pixel_m
    for front in parts:
        if front.material in (Material.WOOD, Material.BRICK) or front.source != Source.NETWORK:
            continue
        if front.stories == ONE_STORY or not front.outline.buffer(-half_width).is_empty:
            continue
        near = [parts[i] for i in tree.query(front.outline, "dwithin", FRONT_REACH_PX)]
        near = [part for part in near if part is not front]
        edge = front.outline.exterior
        shared = [edge.intersection(part.outline.buffer(FRONT_REACH_PX)).length for part in near]
        if not near or max(shared) < MIN_FRONT_SHARED * edge.length:
            continue
        building = near[int(np.argmax(shared))]
        if building.stories is None:
            building.stories = front.stories
            building.confidence, building.source = front.confidence, Source.NETWORK


def _may_be_a_letter(one: _Number, other: _Number) -> bool:
    """Whether one of two numbers is only a letter. Real ones are mostly one story apart."""
    counts = [Stories.parse(number.text).count for number in (one, other)]
    return abs(counts[0] - counts[1]) > 1 and any(
        number.text in LOOK_LIKE_LETTERS for number in (one, other)
    )


def _apply_readings_by_eye(city: City, parts: list[BuildingPart], finder: PartFinder) -> None:
    """These win over the network. A reading of `null` means that there is no number."""
    for reading in city.read_data("stories_by_eye.json", []):
        for index in finder.at(reading["x"], reading["y"]):
            part = parts[index]
            part.as_tall_as = None
            if reading["stories"] is None:
                part.stories, part.confidence, part.source = None, 0.0, Source.GUESS
            else:
                part.stories, part.as_tall_as = parse_label(reading["stories"])
                part.confidence, part.source = 1.0, Source.EYE


def _apply_mansards(city: City, parts: list[BuildingPart], finder: PartFinder) -> None:
    """Note the French roofs. This doesn't change any height."""
    for mark in load_mansard_marks(city):
        for index in finder.at(*mark.center):
            parts[index].mansard = mark.mansard
    for reading in city.read_data("mansards_by_eye.json", []):
        for index in finder.at(reading["x"], reading["y"]):
            roof = reading["mansard"]
            parts[index].mansard = Mansard.parse(roof) if roof else None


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


def _is_porch(city: City, part: BuildingPart) -> bool:
    """Whether a part is a narrow wooden strip. The map rarely numbers porches, which are low."""
    inner = part.outline.buffer(-MAX_PORCH_WIDTH_M / 2 / city.pixel_m)
    return part.material == Material.WOOD and inner.is_empty


def _guess_missing_stories(
    city: City, parts: list[BuildingPart], neighbors: dict[int, list[tuple[float, int]]]
) -> None:
    """Small parts and porches get one story. Others copy the neighbor that shares most wall."""
    unread = [index for index, part in enumerate(parts) if part.stories is None]
    for _ in range(3):  # a guess can be passed on to the next part along
        for index in unread:
            part = parts[index]
            if part.stories is not None:
                continue
            is_small = city.square_meters(part.outline.area) < MIN_NUMBERED_AREA_M2
            if is_small or (city.crowded and _is_porch(city, part)):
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
                part.height_m = part.estimate_height(city, Stories.parse(note["as_tall_as"]))
            elif "spire_ft" in note:
                part.height_m = _feet(note["spire_ft"] * SPIRE_WALL_SHARE)
                part.spire_m = _feet(note["spire_ft"])
            else:
                part.height_m = _feet(note["wall_ft"])


def _apply_feet(parts: list[BuildingPart], heights: dict[int, FeetMark]) -> None:
    """Use the heights in feet that the network read, where they are likely."""
    for index, mark in heights.items():
        part = parts[index]
        stories = part.as_tall_as or part.stories
        is_read = part.source != Source.GUESS
        if is_read and _is_too_low(mark.feet, stories):
            continue
        # Where a height is too much, the number of stories is usually the wrong one.
        is_odd = not is_read or _is_too_high(mark.feet, stories)
        if is_odd and mark.feet > MAX_ODD_FEET:
            continue
        part.height_m = _feet(mark.feet)
        part.source = Source.MAP_NOTE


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
                mansard=None,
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
    if city.crowded:
        before = len(parts)
        parts = _without_alarm_boxes(city, parts)
        print(f"dropped {before - len(parts)} fire alarm boxes")
    _mend_stone(parts)
    _fill_letter_holes(parts)
    parts = [part for part in parts if part.outline.area >= MIN_PART_AREA]
    if city.remove_kinks:
        print(f"took {_straighten_kinks(city, parts)} small kinks out of walls")

    finder = PartFinder(parts)
    marks = load_feet_marks(city)
    heights = _find_heights(finder, marks)
    _apply_readings(city, parts, marks, heights)
    _apply_readings_by_eye(city, parts, finder)
    _apply_mansards(city, parts, finder)
    neighbors = _group_and_find_neighbors(parts)
    _guess_missing_stories(city, parts, neighbors)

    remove = _apply_fixes(city, parts, finder)
    for part in parts:
        part.height_m = part.estimate_height(city)
    _apply_feet(parts, heights)
    _apply_height_notes(city, parts, finder)
    remove |= _add_towers(city, parts, finder)
    parts = [part for index, part in enumerate(parts) if index not in remove]

    save_buildings(city, parts)
    sources = Counter(part.source for part in parts)
    print(f"{len(parts)} building parts in {len({part.group for part in parts})} groups")
    print(f"{sum(part.mansard is not None for part in parts)} parts with a French roof")
    print("heights:", ", ".join(f"{count} {source}" for source, count in sources.most_common()))
