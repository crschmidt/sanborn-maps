"""Put the boxes on the ground, and join the copies that neighboring sheets have of one box."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
import shapely
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from georeference.atlas import Atlas
from georeference.place import read_bend

from .search import Sighting

# Copies of one box lie this close together, in meters. Nearly all are within 30, but streets on two
# sheets don't always meet, and each draftsman put the circle on whichever corner had room for it.
SAME_BOX = 60
FAR_APART = 30  # meters: copies farther apart than this are joined, but noted
# Different numbers this close together on two sheets are probably one box, and one sheet is wrong.
ALONGSIDE = 25  # meters


@dataclass(frozen=True)
class Copy:
    """One sheet's drawing of a box."""

    sighting: Sighting
    sheet: str  # such as 4-34
    ground: tuple[float, float]  # meters east and north
    radius: float  # meters on the ground
    number: str | None
    confidence: float
    on_map: bool  # whether the joined map takes this spot from this sheet
    read_by: str = "machine"
    town: str | None = None  # another town's box, which has a number of that town's own


@dataclass(frozen=True)
class Box:
    copies: tuple[Copy, ...]  # the one that gives the position comes first
    conflict: str | None = None

    @property
    def number(self) -> str | None:
        return self.copies[0].number

    @property
    def town(self) -> str | None:
        return self.copies[0].town

    @property
    def position(self) -> tuple[float, float]:
        return self.copies[0].ground

    @property
    def confidence(self) -> float:
        return max(copy.confidence for copy in self.copies)


def sheet_at(atlas: Atlas, page: str, x: float, y: float) -> str | None:
    """The sheet that a spot on a page belongs to. A page can hold insets of other ground."""
    on_page = [name for name in atlas.sheet_names() if atlas.page(name).name == page]
    for name in on_page:
        inset = atlas.inset(name)
        if inset is not None and cv2.pointPolygonTest(inset.astype(np.float32), (x, y), False) > 0:
            return name
    return next((name for name in on_page if atlas.inset(name) is None), None)


def place_volume(
    atlas: Atlas,
    volume: str,
    sightings: list[Sighting],
    numbers: dict[str, tuple[str | None, float, str]],
    outlines: dict[str, BaseGeometry],
    towns: dict[str, str],
) -> tuple[list[Copy], list[Sighting]]:
    """The volume's copies on the ground, and the ones on pages that aren't placed.

    ``numbers`` has each sighting's number, confidence and reader. ``outlines`` has each sheet's
    part of the joined map, in meters. ``towns`` names the sightings that are other towns' boxes.
    """
    positions = read_bend(atlas).positions()
    copies, unplaced = [], []
    for sighting in sightings:
        circle = sighting.circle
        name = sheet_at(atlas, sighting.page, circle.x, circle.y)
        if name is None or name not in positions:
            unplaced.append(sighting)
            continue
        middle = np.array([circle.x, circle.y])
        edges = circle.radius * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        ground = positions[name].to_ground(middle + edges)
        radius = float(np.hypot(*(ground[1:] - ground[0]).T).mean())
        sheet = f"{volume}-{name}"
        number, confidence, reader = numbers.get(sighting.name, (None, 0.0, "nobody"))
        copies.append(
            Copy(
                sighting=sighting,
                sheet=sheet,
                ground=(round(float(ground[0, 0]), 2), round(float(ground[0, 1]), 2)),
                radius=round(radius, 2),
                number=number,
                confidence=confidence,
                on_map=sheet in outlines and outlines[sheet].contains(Point(ground[0])),
                read_by=reader,
                town=towns.get(sighting.name),
            )
        )
    return copies, unplaced


def _distance(first: Copy, second: Copy) -> float:
    return float(np.hypot(*np.subtract(first.ground, second.ground)))


def _same_number(first: Copy | Box, second: Copy | Box) -> bool:
    """Whether two have one number in one town. Brookline's 15 isn't Boston's 15."""
    return first.number is not None and (first.number, first.town) == (second.number, second.town)


def _share_a_sheet(first: Box, second: Box) -> bool:
    return bool({copy.sheet for copy in first.copies} & {copy.sheet for copy in second.copies})


def join_copies(copies: list[Copy], outlines: dict[str, BaseGeometry]) -> list[Box]:
    """One box for each group of copies with the same number, near each other.

    Copies on one sheet are never joined, because nobody draws a box twice on one sheet. Copies
    without a number are left alone: there is nothing to say that they are the same.
    """

    def depth(copy: Copy) -> float:
        """How far inside its own sheet's part of the map a copy is. Below 0 is outside."""
        part = outlines.get(copy.sheet)
        if part is None or part.is_empty:
            return -np.inf
        edge = shapely.distance(part.boundary, Point(copy.ground))
        return edge if copy.on_map else -edge

    groups: list[list[Copy]] = [[copy] for copy in copies]
    pairs = [
        (_distance(a, b), i, j)
        for (i, a), (j, b) in combinations(enumerate(copies), 2)
        if _same_number(a, b) and _distance(a, b) <= SAME_BOX
    ]
    of = list(range(len(copies)))
    for _, i, j in sorted(pairs):
        first, second = of[i], of[j]
        sheets = [copy.sheet for copy in groups[first] + groups[second]]
        if first == second or len(set(sheets)) < len(sheets):
            continue
        groups[first] += groups[second]
        groups[second] = []
        of = [first if group == second else group for group in of]
    return [Box(tuple(sorted(group, key=depth, reverse=True))) for group in groups if group]


def flag_conflicts(boxes: list[Box]) -> list[Box]:
    """Note what is odd: one number in two places, two numbers in one, or copies far apart."""
    notes: dict[int, list[str]] = {index: [] for index in range(len(boxes))}
    for index, box in enumerate(boxes):
        spread = max((_distance(a, b) for a, b in combinations(box.copies, 2)), default=0)
        if spread > FAR_APART:
            notes[index].append(f"its copies are up to {spread:.0f} m apart")
    for (i, a), (j, b) in combinations(enumerate(boxes), 2):
        meters = float(np.hypot(*np.subtract(a.position, b.position)))
        if _same_number(a, b):
            notes[i].append(f"{b.number} is also on sheet {b.copies[0].sheet}, {meters:.0f} m away")
            notes[j].append(f"{a.number} is also on sheet {a.copies[0].sheet}, {meters:.0f} m away")
        elif meters < ALONGSIDE and not _share_a_sheet(a, b):
            for index, other in ((i, b), (j, a)):
                name = f"{other.number or 'an unread box'} on sheet {other.copies[0].sheet}"
                notes[index].append(f"{name} is {meters:.0f} m away")
    return [Box(box.copies, "; ".join(notes[i]) or None) for i, box in enumerate(boxes)]
