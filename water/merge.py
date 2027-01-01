"""Put the sheets' finds on the ground, and make one of the copies that neighboring sheets share.

Every sheet also draws the streets around its edge, with their pipes and hydrants. The same things
are on the next sheet over, a meter or a few away after both are placed on the ground. A copy is
only ever joined to one on another sheet, never to something else on its own.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString

from .labels import ORDINARY

# Meters.
HYDRANT_REACH = 12.0
# Neighboring sheets now and then print different types for what must be the same hydrant.
OTHER_TYPE_REACH = 5.0
PIPE_REACH = 6.0  # sideways
SAMPLE = 1.5

MIN_OVERLAP = 0.35  # share of the shorter pipe
MIN_COVERED = 0.6  # share of a leftover piece that has to lie along its copy
MAX_TURN = np.radians(14)
SIZES_AGREE, SIZES_DIFFER = -6.0, 200.0  # added to square meters
MAX_OWN_SHORTER = 0.8  # of the longest copy


@dataclass
class Hydrant:
    place: np.ndarray  # meters east and north
    kind: str  # L, B, P or unknown
    sure: float  # that it is a hydrant
    kind_sure: float
    sheet: str
    name: str = ""  # of the dot on the scan
    also_on: list[str] = field(default_factory=list)
    other_kinds: list[str] = field(default_factory=list)  # that other sheets print


@dataclass
class Main:
    """A stretch of pipe that a sheet draws."""

    line: LineString  # meters east and north
    size: int | None  # inches
    service: str | None  # None where no label was read
    size_sure: float
    label: str
    pairs: int
    filled: float
    sheet: str
    also_on: list[str] = field(default_factory=list)


class _Groups:
    """Sets of copies. Two things on one sheet can't be copies of each other."""

    def __init__(self, sheets: Sequence[str]):
        self.group = list(range(len(sheets)))
        self.members = {index: [index] for index in self.group}
        self.sheets = sheets

    def share_sheet(self, one: int, other: int) -> bool:
        first, second = (
            {self.sheets[index] for index in self.members[self.group[item]]}
            for item in (one, other)
        )
        return bool(first & second)

    def join(self, one: int, other: int) -> None:
        kept, gone = self.group[one], self.group[other]
        if kept == gone:
            return
        for index in self.members[gone]:
            self.group[index] = kept
        self.members[kept] += self.members.pop(gone)


def merge_hydrants(found: list[Hydrant], owners: Sequence[str | None]) -> list[Hydrant]:
    """``owners`` has the sheet that the joined map shows at each hydrant."""
    places = np.array([hydrant.place for hydrant in found])
    near = cKDTree(places).query_pairs(HYDRANT_REACH, output_type="ndarray")
    distance = np.hypot(*(places[near[:, 0]] - places[near[:, 1]]).T)
    groups = _Groups([hydrant.sheet for hydrant in found])
    for index in np.argsort(distance, kind="stable"):
        one, other = near[index]
        kinds = {
            found[item].kind
            for start in (one, other)
            for item in groups.members[groups.group[start]]
        } - {"unknown"}
        if len(kinds) > 1 and distance[index] > OTHER_TYPE_REACH:
            continue
        if not groups.share_sheet(one, other):
            groups.join(one, other)
    merged = []
    for members in groups.members.values():
        own = [index for index in members if found[index].sheet == owners[index]]
        best = found[max(own or members, key=lambda index: found[index].sure)]
        # The sheet that the map shows has the say, if its letter was read.
        lettered = [index for index in members if found[index].kind != "unknown"]
        first = max(
            lettered, key=lambda index: (index in own, found[index].kind_sure), default=None
        )
        kind, kind_sure = "unknown", 0.0
        if first is not None:
            kind, kind_sure = found[first].kind, found[first].kind_sure
        other_kinds = sorted({found[index].kind for index in lettered} - {kind})
        doubt = np.prod([1 - found[index].sure for index in members])
        others = sorted({found[index].sheet for index in members} - {best.sheet})
        merged.append(
            Hydrant(
                best.place,
                kind,
                float(1 - doubt),
                kind_sure,
                best.sheet,
                best.name,
                others,
                other_kinds,
            )
        )
    return merged


@dataclass(frozen=True)
class _Fit:
    """How well one pipe lies along another."""

    aside: float  # meters
    covered: float  # share of the first pipe that is next to the second


def lie_along(one: LineString, other: LineString) -> _Fit | None:
    """None if they don't run the same way, side by side."""
    steps = np.linspace(0, 1, max(int(one.length / SAMPLE), 4) + 1)
    points = shapely.line_interpolate_point(one, steps, normalized=True)
    along = shapely.line_locate_point(other, points)
    inside = (along > 0.01) & (along < other.length - 0.01)
    if inside.sum() < 2:
        return None
    nearest = shapely.line_interpolate_point(other, along[inside])
    here, there = (shapely.get_coordinates(some) for some in (points[inside], nearest))
    way, other_way = here[-1] - here[0], there[-1] - there[0]
    turn = np.arctan2(*way[::-1]) - np.arctan2(*other_way[::-1])
    if abs((turn + np.pi / 2) % np.pi - np.pi / 2) > MAX_TURN:
        return None
    return _Fit(float(np.median(np.hypot(*(here - there).T))), float(inside.mean()))


def _cost(one: Main, other: Main) -> float | None:
    """Square meters apart, so that side by side pipes keep their order. None if not copies."""
    short, long = sorted((one, other), key=lambda main: main.line.length)
    fit = lie_along(short.line, long.line)
    if fit is None or fit.covered < MIN_OVERLAP or fit.aside > PIPE_REACH:
        return None
    cost = fit.aside**2
    if one.size and other.size:
        cost += SIZES_AGREE if one.size == other.size else SIZES_DIFFER
    if one.service and other.service and one.service != other.service:
        cost += SIZES_DIFFER / 2
    return cost


def merge_mains(found: list[Main], owners: Sequence[str | None]) -> list[Main]:
    """``owners`` has the sheet that the joined map shows at the middle of each pipe."""
    lines = np.array([main.line for main in found], object)
    near = STRtree(lines).query(lines, predicate="dwithin", distance=PIPE_REACH).T
    between: dict[tuple[str, str], dict[tuple[int, int], float]] = defaultdict(dict)
    for one, other in near:
        if found[one].sheet < found[other].sheet:
            cost = _cost(found[one], found[other])
            if cost is not None:
                between[found[one].sheet, found[other].sheet][one, other] = cost

    groups = _Groups([main.sheet for main in found])
    leftover = []
    limit = PIPE_REACH**2
    for costs in between.values():
        firsts, seconds = (sorted({pair[side] for pair in costs}) for side in (0, 1))
        table = np.full((len(firsts), len(seconds)), 1e6)
        for (one, other), cost in costs.items():
            # Leaving a pair apart costs as much as the farthest copies.
            table[firsts.index(one), seconds.index(other)] = cost - 2 * limit
        rows, columns = linear_sum_assignment(np.minimum(table, 0))
        chosen = {(firsts[r], seconds[c]) for r, c in zip(rows, columns) if table[r, c] < -limit}
        for one, other in sorted(chosen, key=costs.__getitem__):
            if not groups.share_sheet(one, other):
                groups.join(one, other)
        leftover += [(cost, pair) for pair, cost in costs.items() if pair not in chosen]
    _add_pieces(found, groups, leftover, limit)
    return [_best_copy(found, owners, members) for members in groups.members.values()]


def _add_pieces(
    found: list[Main], groups: _Groups, leftover: list[tuple[float, tuple[int, int]]], limit: float
) -> None:
    """One sheet can show in several pieces what another shows whole."""
    for cost, pair in sorted(leftover):
        for piece, whole in (pair, pair[::-1]):
            if len(groups.members[groups.group[piece]]) > 1 or cost > limit / 2:
                continue
            fit = lie_along(found[piece].line, found[whole].line)
            if fit is None or fit.covered < MIN_COVERED:
                continue
            siblings = [
                found[index].line
                for index in groups.members[groups.group[whole]]
                if found[index].sheet == found[piece].sheet
            ]
            if not any(lie_along(found[piece].line, line) for line in siblings):
                groups.join(whole, piece)
                break


def _best_copy(found: list[Main], owners: Sequence[str | None], members: list[int]) -> Main:
    longest = max(members, key=lambda index: found[index].line.length)
    own = [
        index
        for index in members
        if found[index].sheet == owners[index]
        and found[index].line.length >= MAX_OWN_SHORTER * found[longest].line.length
    ]
    best = found[own[0] if own else longest]
    votes: dict[int, float] = defaultdict(float)
    for index in members:
        if size := found[index].size:
            votes[size] += found[index].size_sure
    size = max(votes, key=votes.__getitem__) if votes else None
    sized = [found[index] for index in members if found[index].size == size and size]
    label = max(sized, key=lambda main: main.size_sure) if sized else best
    services = {found[index].service for index in members} - {None}
    special = sorted(services - {ORDINARY})
    return Main(
        best.line,
        size,
        special[0] if special else ORDINARY if services else None,
        label.size_sure if size else 0.0,
        label.label,
        max(found[index].pairs for index in members),
        max(found[index].filled for index in members),
        best.sheet,
        sorted({found[index].sheet for index in members} - {best.sheet}),
    )
