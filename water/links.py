"""Guess the stretches that the map leaves out between two drawn pipes.

Mains are usually drawn only near the street corners, so most of a main is missing in the middle
of each block. Where two drawn ends face each other along a street, and their printed sizes are
the same, they are probably the same main. These links are guesses. They are kept in a file of
their own, and never joined to what is drawn.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import networkx as nx
import numpy as np
import shapely
import shapely.ops
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString

from .merge import Main

MAX_GAP = 200.0  # meters
# Over a shorter gap, such as a street corner, only one side needs a size.
SHORT_GAP = 18.0
MAX_ASIDE, MAX_ASIDE_SHARE = 1.5, 0.04  # of the gap, how far off its line a pipe may aim
MIN_FACING = np.cos(np.radians(12))

# A curved street takes the shape of today's street of that name.
MAX_FROM_STREET = 14.0
MIN_FACING_STREET = np.cos(np.radians(30))
MAX_DETOUR = 1.35  # the way along the street, over the straight way
MAX_SIDE_CHANGE = 6.0  # how much nearer to the middle of the street one end may be
AIM = 12.0  # meters of pipe that show which way it points


@dataclass(frozen=True)
class End:
    main: int
    place: np.ndarray
    way: np.ndarray  # a unit vector that points off the end


@dataclass(frozen=True)
class Link:
    line: LineString
    mains: tuple[int, int]
    follows: str  # "straight" or "street"
    aside: float  # meters off the aim of the two ends
    size: int | None  # inches, as printed on both sides


def find_ends(mains: list[Main]) -> list[End]:
    ends = []
    for index, main in enumerate(mains):
        for line in (main.line, shapely.reverse(main.line)):
            last = np.array(line.coords[-1])
            before = np.array(line.interpolate(max(line.length - AIM, 0)).coords[0])
            way = (last - before) / max(np.hypot(*(last - before)), 1e-6)
            ends.append(End(index, last, way))
    return ends


def _straight(one: End, other: End) -> float | None:
    """How far off its aim the worse end is, in meters, if the two face each other."""
    between = other.place - one.place
    gap = np.hypot(*between)
    if gap > MAX_GAP or one.way @ other.way > -MIN_FACING:
        return None
    if between @ one.way < 0.9 * gap or -between @ other.way < 0.9 * gap:
        return None
    aside = max(abs(between[0] * end.way[1] - between[1] * end.way[0]) for end in (one, other))
    return float(aside) if aside < max(MAX_ASIDE, MAX_ASIDE_SHARE * gap) else None


class Streets:
    """Today's streets, as a guide around curves."""

    def __init__(self, lines: list[tuple[str, np.ndarray]]):
        self.names = [name for name, _ in lines]
        self.lines = np.array([LineString(points) for _, points in lines], object)
        self.tree = STRtree(self.lines)
        self.ways: dict[str, nx.Graph] = {}
        for name, points in lines:
            way = self.ways.setdefault(name, nx.Graph())
            for start, end in zip(points[:-1], points[1:]):
                length = float(np.hypot(*(end - start)))
                way.add_edge(tuple(start), tuple(end), weight=length)

    def _near(self, place: np.ndarray) -> dict[str, tuple[int, float]]:
        """Each street that passes near a point, and the nearest line of it."""
        point = shapely.Point(place)
        found: dict[str, tuple[int, float]] = {}
        for index in self.tree.query(point, predicate="dwithin", distance=MAX_FROM_STREET):
            distance = self.lines[index].distance(point)
            name = self.names[index]
            if name not in found or distance < found[name][1]:
                found[name] = int(index), distance
        return found

    def between(self, one: End, other: End) -> LineString | None:
        """The way from one end to the other along a street, as far to its side as they are."""
        near, far = self._near(one.place), self._near(other.place)
        # The nearest street comes first. The name settles ties, so that every run gives the same.
        both = sorted(
            near.keys() & far.keys(), key=lambda name: (near[name][1] + far[name][1], name)
        )
        for name in both:
            path = self._path(name, near[name][0], far[name][0], one.place, other.place)
            if path is None or not 2 < path.length < MAX_GAP:
                continue
            if path.length > MAX_DETOUR * np.hypot(*(other.place - one.place)):
                continue
            step = min(AIM, path.length / 2)
            start = np.array(path.interpolate(step).coords[0]) - path.coords[0]
            finish = np.array(path.interpolate(path.length - step).coords[0]) - path.coords[-1]
            if start @ one.way < MIN_FACING_STREET * np.hypot(*start):
                continue
            if finish @ other.way < MIN_FACING_STREET * np.hypot(*finish):
                continue
            moved = _shift(path, one.place, other.place)
            if moved is not None:
                return moved
        return None

    def _path(
        self, name: str, first: int, last: int, start: np.ndarray, end: np.ndarray
    ) -> LineString | None:
        at, until = (
            line.project(shapely.Point(place))
            for line, place in ((self.lines[first], start), (self.lines[last], end))
        )
        if first == last:
            line = shapely.ops.substring(self.lines[first], at, until)
            return line if line.geom_type == "LineString" else None
        way = self.ways[name]
        best = None
        for leaving in (0, -1):
            for arriving in (0, -1):
                a, b = self.lines[first].coords[leaving], self.lines[last].coords[arriving]
                try:
                    length, corners = nx.single_source_dijkstra(way, a, b, cutoff=MAX_GAP)
                except nx.NetworkXNoPath:
                    continue
                before = at if leaving == 0 else self.lines[first].length - at
                after = until if arriving == 0 else self.lines[last].length - until
                if best is None or before + length + after < best[0]:
                    best = before + length + after, leaving, arriving, corners
        if best is None:
            return None
        _, leaving, arriving, corners = best
        head = shapely.ops.substring(
            self.lines[first], at, 0 if leaving == 0 else self.lines[first].length
        )
        tail = shapely.ops.substring(
            self.lines[last], 0 if arriving == 0 else self.lines[last].length, until
        )
        points = [*head.coords, *corners, *tail.coords]
        steps = np.hypot(*np.diff(points, axis=0).T)
        kept = [points[0], *(point for point, step in zip(points[1:], steps) if step > 0.01)]
        return LineString(kept) if len(kept) > 1 else None


def _shift(path: LineString, start: np.ndarray, end: np.ndarray) -> LineString | None:
    """Move a path sideways so that it starts and ends where the pipes do."""
    even = np.linspace(0, 1, max(int(path.length / 4), 2) + 1)
    points = shapely.get_coordinates(shapely.line_interpolate_point(path, even, normalized=True))
    way = np.gradient(points, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    left = np.column_stack([-way[:, 1], way[:, 0]])
    first, last = (start - points[0]) @ left[0], (end - points[-1]) @ left[-1]
    if abs(first - last) > MAX_SIDE_CHANGE:
        return None
    points += left * np.linspace(first, last, len(points))[:, None]
    points[0], points[-1] = start, end
    return LineString(points).simplify(0.2)


class _Runs:
    """Pipes joined over short gaps, which share the sizes printed on any of them."""

    def __init__(self, mains: list[Main]):
        self.run = list(range(len(mains)))
        self.sizes: list[set[int]] = [{main.size} - {None} for main in mains]
        self.services = [{main.service} - {None} for main in mains]

    def find(self, main: int) -> int:
        while self.run[main] != main:
            main = self.run[main]
        return main

    def size(self, main: int) -> int | None:
        sizes = self.sizes[self.find(main)]
        return next(iter(sizes)) if sizes else None

    def agree(self, one: int, other: int, need_both: bool) -> bool:
        first, second = self.find(one), self.find(other)
        known = self.sizes[first], self.sizes[second]
        if need_both and not all(known):
            return False
        services = self.services[first] | self.services[second]
        return len(known[0] | known[1]) <= 1 and len(services) <= 1

    def join(self, one: int, other: int) -> None:
        first, second = self.find(one), self.find(other)
        if first != second:
            self.run[second] = first
            self.sizes[first] |= self.sizes[second]
            self.services[first] |= self.services[second]


def find_links(
    mains: list[Main], streets: Streets, is_blocked: Callable[[LineString], bool]
) -> list[Link]:
    """Each end is linked at most once, to the nearest end that it faces.

    ``is_blocked`` tells whether a line crosses buildings on the map.
    """
    ends = find_ends(mains)
    options = _face_to_face(ends, streets)
    runs = _Runs(mains)
    taken: set[int] = set()
    links = []
    for cost, a, b, line, aside in options:
        if a in taken or b in taken:
            continue
        # The nearest end that faces this one settles it, even if their sizes don't agree: then
        # the main changes somewhere, or ends, and nobody can tell where.
        taken |= {a, b}
        pair = ends[a].main, ends[b].main
        # Options come from the nearest to the farthest, so runs are complete before long gaps.
        is_short = cost <= SHORT_GAP
        if not runs.agree(*pair, need_both=not is_short) or is_blocked(line):
            continue
        if is_short:
            runs.join(*pair)
        follows = "street" if aside is None else "straight"
        links.append(Link(line, pair, follows, aside or 0.0, None))
    sized = [replace(link, size=runs.size(link.mains[0])) for link in links]
    return [link for link in sized if link.size]


def _face_to_face(
    ends: list[End], streets: Streets
) -> list[tuple[float, int, int, LineString, float | None]]:
    """Every two ends that could be linked, nearest first."""
    options = []
    places = np.array([end.place for end in ends])
    for a, b in cKDTree(places).query_pairs(MAX_GAP, output_type="ndarray"):
        one, other = ends[a], ends[b]
        if one.main == other.main:
            continue
        between = other.place - one.place
        gap = float(np.hypot(*between))
        if min(one.way @ between, -other.way @ between) <= 0.5 * gap:
            continue
        aside = _straight(one, other)
        if aside is not None:
            options.append((gap + 8 * aside, a, b, LineString([one.place, other.place]), aside))
        elif gap > 5 and (line := streets.between(one, other)) is not None:
            options.append((line.length + 30, a, b, line, None))
    return sorted(options, key=lambda option: option[:3])
