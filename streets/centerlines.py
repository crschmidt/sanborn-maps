"""Draw one line down the middle of each street, and leave out the ground that only looks like one.

The fill still runs into open lots, yards without a front line, and along railroads. So each branch
of the thinned network has to show that it is a street: a name lettered along it, a modern street
in the same place, or two edges that keep their distance, as they do along a real street or alley.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from . import space
from .space import CELL, THIN, Branch

STEP = 2.0  # meters between the places where a street is measured
REACH = 45.0  # meters to look for an edge on each side
LOOSE = 0.1  # share of a street's width that it can vary by
SMOOTH = 14.0  # meters of street that settle the direction of its middle line
NEAR_MODERN = 9.0  # meters a modern street can lie from the old one
BRIDGE = 32.0  # meters: the widest break in a street to join
SAME_WAY = 25.0  # degrees


@dataclass(frozen=True)
class Modern:
    """Points along today's streets, with their directions and names."""

    points: np.ndarray
    ways: np.ndarray  # degrees, 0 to 180
    names: np.ndarray
    lines: list

    @classmethod
    def from_lines(cls, lines: list[tuple[str, np.ndarray]]) -> Modern:
        points, ways, names = [np.zeros((0, 2))], [np.zeros(0)], []
        for name, line in lines:
            for start, end in zip(line, line[1:]):
                length = np.hypot(*(end - start))
                count = max(2, int(length / 3))
                points.append(np.linspace(start, end, count))
                way = np.degrees(np.arctan2(*(end - start)[::-1])) % 180
                ways.append(np.full(count, way))
                names += [name] * count
        return cls(
            np.vstack(points),
            np.concatenate(ways),
            np.array(names, dtype=object),
            [line for _, line in lines],
        )

    def beside(self, line: np.ndarray) -> list[str | None]:
        """The name of the modern street at each point of a line, "" if nameless, None if none."""
        if not len(self.points):
            return [None] * len(line)
        tree = cKDTree(self.points)
        found = []
        for point, way in zip(line, directions(line)):
            near = np.array(tree.query_ball_point(point, NEAR_MODERN), int)
            near = near[apart(self.ways[near], way) < SAME_WAY] if len(near) else near
            if not len(near):
                found.append(None)
                continue
            far = np.hypot(*(self.points[near] - point).T)
            found.append(self.names[near[far.argmin()]] or "")
        return found


def apart(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Degrees between two directions, when either way along a line is the same."""
    return np.abs((np.asarray(first) - second + 90) % 180 - 90)


def directions(line: np.ndarray) -> np.ndarray:
    """The direction at each point of a line, in degrees from 0 to 180."""
    return np.degrees(np.arctan2(*np.gradient(line, axis=0).T[::-1])) % 180


def resample(line: np.ndarray, step: float = STEP) -> np.ndarray:
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    places = np.linspace(0, along[-1], max(3, int(along[-1] / step) + 1))
    return np.column_stack([np.interp(places, along, line[:, axis]) for axis in (0, 1)])


def _blur(line: np.ndarray, reach: float) -> np.ndarray:
    """Smooth a line without pulling in its ends."""
    size = len(line)
    offsets = np.arange(size)[:, None] - np.arange(size)[None]
    spare = np.minimum(np.arange(size), np.arange(size)[::-1])[:, None] * STEP
    weight = np.exp(-0.5 * (offsets * STEP / np.clip(spare, 0.1, reach)) ** 2)
    return weight @ line / weight.sum(axis=1, keepdims=True)


def measure(barrier: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Meters to the edge on the left and right of each point, and the directions to the left.

    Lines here are in meters right and down from the corner of the barrier.
    """
    ahead = np.gradient(line, axis=0)
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    left = np.column_stack([ahead[:, 1], -ahead[:, 0]])
    steps = np.arange(0, REACH, CELL)
    sides = []
    for side in (left, -left):
        places = (line[:, None] + side[:, None] * steps[None, :, None]) / CELL
        x, y = np.floor(places).astype(int).transpose(2, 0, 1)
        inside = (x >= 0) & (y >= 0) & (x < barrier.shape[1]) & (y < barrier.shape[0])
        hit = barrier[np.where(inside, y, 0), np.where(inside, x, 0)].astype(bool) & inside
        sides.append(np.where(hit.any(axis=1), steps[hit.argmax(axis=1)], np.inf))
    return sides[0], sides[1], left


def usual_width(widths: np.ndarray) -> float:
    """The width that the most places share. Side streets and gaps only make others wider."""
    widths = widths[np.isfinite(widths) & (widths > 1.5)]
    if not len(widths):
        return np.nan
    near = np.abs(widths[:, None] - widths[None]) < np.maximum(0.6, LOOSE * widths[:, None] / 2)
    votes = near.sum(axis=1) / (1 + widths / 60)
    return float(np.median(widths[near[votes.argmax()]]))


def _settle(middles: np.ndarray, good: np.ndarray, reach: float) -> np.ndarray:
    """A smooth line through the good points, carried straight on where there are none."""
    along = np.arange(len(middles)) * STEP
    line = np.empty_like(middles)
    known, points = along[good], middles[good]
    for place, here in enumerate(along):
        gap = np.sort(np.abs(known - here))[min(5, len(known) - 1)]
        weight = np.exp(-0.5 * ((known - here) / max(reach, gap)) ** 2)
        center = np.average(known, weights=weight)
        spread = np.average((known - center) ** 2, weights=weight)
        mean = np.average(points, axis=0, weights=weight)
        slope = (weight * (known - center)) @ (points - mean) / weight.sum() / max(spread, 1e-6)
        line[place] = mean + slope * (here - center)
    return line


def fit(barrier: np.ndarray, line: np.ndarray, guide: np.ndarray | None = None) -> Branch:
    """Move a line to the middle between the street's edges, and measure how steady they are."""
    if len(line) < 2:
        return Branch(np.zeros((2, 2)))  # nothing to fit, and no width, so it will be dropped
    line = resample(line)
    line = _blur(line, SMOOTH) if guide is None else resample(guide)
    branch, begun = Branch(line), line
    for reach in (SMOOTH, SMOOTH, SMOOTH / 1.5):
        left, right, sideways = measure(barrier, line)
        width = usual_width(left + right)
        if np.isnan(width):
            return branch
        slack = max(0.6, LOOSE * width)
        good = np.abs(left + right - width) < slack
        if good.sum() < 4:
            break
        shift = np.where(good, np.where(good, left, 0) - np.where(good, right, 0), 0) / 2
        middles = line + sideways * shift[:, None]
        moved = _settle(middles, good, reach)
        if cKDTree(begun).query(moved)[0].max() > max(5, 0.7 * width):
            break  # the good places are too few to lead the rest
        line = resample(moved)
    left, right, _ = measure(barrier, line)
    branch.line, branch.width = line, usual_width(left + right)
    branch.blocked = float((np.minimum(left, right) < 0.1 * np.fmax(branch.width, 3)).mean())
    if np.isnan(branch.width):
        return branch
    # Crossing streets open up both ends, so judge the edges between them if there's enough.
    spare = int(min(branch.width * 0.6 / STEP, len(line) * 0.3))
    inner = slice(spare, len(line) - spare)
    half, slack = branch.width / 2, max(0.6, LOOSE * branch.width)
    both = np.abs(left + right - branch.width)[inner] < slack
    sides = [np.abs(side - half)[inner] < slack for side in (left, right)]
    branch.steady = float(both.mean())
    branch.one_sided = float(max(side.mean() for side in sides))
    branch.beside_tracks = _beside_tracks(barrier, line[inner], branch.width / 2)
    return branch


def fit_best(pages: list[np.ndarray], line: np.ndarray) -> Branch:
    """Fit a street on each page, and take the one where its edges hold best.

    Pages differ by a meter or so. All of them together show the most, but a little too narrow.
    """
    if len(pages) == 2:
        pages = pages[1:]
    return max(
        (fit(page, line) for page in pages),
        key=lambda branch: -1 if np.isnan(branch.width) else branch.steady + 0.3 * branch.one_sided,
    )


def _beside_tracks(barrier: np.ndarray, line: np.ndarray, half: float) -> bool:
    """Whether several thin lines run along one side, as rails do."""
    _, _, left = measure(barrier, line)
    steps = np.arange(half - 1, half + 9, CELL)
    for side in (left, -left):
        x, y = (
            np.floor((line[:, None] + side[:, None] * steps[None, :, None]) / CELL)
            .astype(int)
            .transpose(2, 0, 1)
        )
        inside = (x >= 0) & (y >= 0) & (x < barrier.shape[1]) & (y < barrier.shape[0])
        solid = barrier[np.where(inside, y, 0), np.where(inside, x, 0)].astype(bool) & inside
        starts = (solid[:, 1:] & ~solid[:, :-1]).sum(axis=1)
        if np.mean((starts >= 3) & (solid.mean(axis=1) < 0.4)) > 0.5:
            return True
    return False


def is_street(branch: Branch, dead_end: bool) -> bool:
    """Whether what is known about a branch says that it is a street."""
    if np.isnan(branch.width) or branch.blocked > 0.3:
        return False
    if not branch.labels and dead_end and (branch.width < 3 or branch.length < 12):
        return False
    if not dead_end and branch.modern > 0.6 and branch.length < 35:
        return True  # a short link between two junctions has little edge to judge
    if branch.labels and max(branch.steady, branch.one_sided) > 0.25:
        return True
    if branch.modern > 0.6:
        return branch.width < 50 and max(branch.steady, 0.8 * branch.one_sided) > 0.3
    if branch.beside_tracks:
        return False
    # Nothing vouches for it, so its own edges have to.
    if not 3 <= branch.width <= 26 or branch.length < max(20, 2.2 * branch.width):
        return False
    return branch.steady > (0.8 if dead_end else 0.65)


def trace(
    pages: list[np.ndarray], corner: np.ndarray, modern: Modern, labels: list, rounds: int = 14
) -> nx.MultiGraph:
    """The streets on a piece of ground whose top left corner is at ``corner``.

    ``pages`` has the barriers of each page that shows some of it, without lettering. Each of the
    ``labels`` has a ``point`` on the ground, a ``way`` in degrees and a ``name``. Edges of the
    graph have a ``branch``, with its line on the ground.
    """
    barrier = np.max(pages, axis=0)
    flip = np.array([1, -1])
    seeds = [(modern.points - corner) * flip / CELL]
    seeds += [
        np.repeat((np.array([label["point"]]) - corner) * flip / CELL, 10, 0) for label in labels
    ]
    lines, depth = space.thin(space.open_ground(barrier, np.vstack(seeds)))
    graph = space.network(lines, depth)
    scale = CELL * THIN

    def look(data: dict) -> Branch:
        branch = fit_best([barrier, *pages], (data["line"] + 0.5) * scale)
        branch.line = branch.line * flip + corner
        _gather(branch, modern, labels)
        return branch

    for turn in range(rounds):
        space.drop_spurs(graph, scale)
        space.merge_nodes(graph, scale)
        space.join_through(graph)
        space.split_corners(graph, scale)
        weak, through = _doubtful(graph, look)
        if not weak and not through:
            break
        # Dead ends go first. What they branched from may look better without them.
        if not weak or turn == rounds - 1:
            weak += sorted(through)[: None if turn == rounds - 1 else 1 + len(through) // 2]
        graph.remove_edges_from([edge for _, edge in weak])
        graph.remove_nodes_from(list(nx.isolates(graph)))
    cut_unsupported(graph, barrier, corner, scale)
    bridge_gaps(graph, scale)
    add_lines(graph, barrier, modern.lines + _along(labels), corner, scale)
    # What was cut or added has to pass too, and taking out one piece can expose another.
    for _ in range(4):
        space.join_through(graph)
        space.split_corners(graph, scale)
        weak = sum(_doubtful(graph, look), [])
        if not weak:
            break
        graph.remove_edges_from([edge for _, edge in weak])
        graph.remove_nodes_from(list(nx.isolates(graph)))
    _doubtful(graph, look)
    drop_strays(graph)
    tidy_ends(graph, corner, scale)
    return graph


def _doubtful(graph: nx.MultiGraph, look) -> tuple[list, list]:
    """Measure what is new, and give the edges that don't look like streets.

    Dead ends come first, then the rest, each with how steady it is.
    """
    dead_ends, through = [], []
    for first, second, key, data in graph.edges(keys=True, data=True):
        if "branch" not in data:
            data["branch"] = look(data)
        dead_end = min(graph.degree(first), graph.degree(second)) == 1
        if not is_street(data["branch"], dead_end):
            edge = (data["branch"].steady, (first, second, key))
            (dead_ends if dead_end else through).append(edge)
    return dead_ends, through


def cut_unsupported(
    graph: nx.MultiGraph, barrier: np.ndarray, corner: np.ndarray, scale: float
) -> None:
    """Take out long stretches with no edge on either side, where a street ran into open ground."""
    flip = np.array([1, -1])
    spare = max(graph.nodes, default=0) + 1
    for first, second, key, data in list(graph.edges(keys=True, data=True)):
        branch = data["branch"]
        local = (branch.line - corner) * flip
        left, right, _ = measure(barrier, local)
        half, slack = branch.width / 2, max(0.8, 1.5 * LOOSE * branch.width)
        held = (np.abs(left - half) < slack) | (np.abs(right - half) < slack)
        # Crossings are open too, so only longer stretches count.
        least = int(max(24, 1.6 * branch.width) / STEP)
        runs = np.split(np.arange(len(held)), np.flatnonzero(np.diff(held)) + 1)
        loose = [run for run in runs if not held[run[0]] and len(run) > least]
        if not loose:
            continue
        raw = (data["line"] + 0.5) * scale
        marks = [int(np.hypot(*(raw - local[i]).T).argmin()) for run in loose for i in run[[0, -1]]]
        marks = sorted([0, len(raw) - 1, *marks])
        graph.remove_edge(first, second, key)
        start = graph.nodes[first]["point"]
        ends = [first, second]
        if np.hypot(*(data["line"][0] - start)) > np.hypot(*(data["line"][-1] - start)):
            ends = ends[::-1]
        for low, high in zip(marks[::2], marks[1::2]):
            line = data["line"][low : high + 1]
            if _meters(line, scale) < 15:
                continue
            nodes = []
            for index, node in ((low, ends[0]), (high, ends[1])):
                if index in (0, len(raw) - 1):
                    nodes.append(node)
                else:
                    graph.add_node(spare, point=data["line"][index], depth=half)
                    nodes.append(spare)
                    spare += 1
            graph.add_edge(*nodes, line=line)
    graph.remove_nodes_from(list(nx.isolates(graph)))


def _meters(line: np.ndarray, scale: float) -> float:
    return float(np.hypot(*np.diff(line, axis=0).T).sum()) * scale


def _along(labels: list[dict]) -> list[np.ndarray]:
    """A line through each street name, in the direction of its lettering."""
    lines = []
    for label in labels:
        if label.get("alike", 1) > 0.94:
            way = np.radians(label["way"])
            lines.append(label["point"] + np.outer([-45, 45], [np.cos(way), np.sin(way)]))
    return lines


def add_lines(
    graph: nx.MultiGraph, barrier: np.ndarray, lines: list, corner: np.ndarray, scale: float
) -> None:
    """Add streets that the map has edges for, but that the thinning missed.

    Lettering, a scale bar or a broken edge can block a street that is plainly there, or open
    ground beside it can swallow it. Modern streets and lettered names tell where to look again,
    and the map's own edges still have to agree.
    """
    flip = np.array([1, -1])
    size = np.array(barrier.shape[::-1]) * CELL
    for line in lines:
        local = resample((line - corner) * flip, 3.0)
        drawn = [data["line"] for *_, data in graph.edges(data=True)]
        if not drawn:
            return
        tree = cKDTree((np.vstack(drawn) + 0.5) * scale)
        inside = ((local > 2) & (local < size - 2)).all(axis=1)
        free = inside & (tree.query(local)[0] > NEAR_MODERN + 1)
        for run in np.split(np.arange(len(free)), np.flatnonzero(np.diff(free)) + 1):
            if not free[run[0]] or len(run) < 7:
                continue
            path = local[max(0, run[0] - 4) : run[-1] + 5]
            path = path[((path > 1) & (path < size - 1)).all(axis=1)]
            branch = fit(barrier, path, path)
            if np.isnan(branch.width) or not 3 <= branch.width <= 45:
                continue
            if branch.steady < 0.5 and branch.one_sided < 0.75:
                continue
            if cKDTree(path).query(branch.line)[0].max() > NEAR_MODERN:
                continue
            pixels = branch.line / scale - 0.5
            nodes = [_attach(graph, pixels[end], 16 / scale) for end in (0, -1)]
            if nodes[0] != nodes[1]:
                points = [graph.nodes[node]["point"] for node in nodes]
                graph.add_edge(*nodes, line=np.vstack([points[0], pixels[1:-1], points[1]]))


def _attach(graph: nx.MultiGraph, point: np.ndarray, reach: float) -> int:
    """The junction to end a new street at. Cuts a street nearby in two, or makes a new end."""
    near = min(graph.nodes, key=lambda node: np.hypot(*(graph.nodes[node]["point"] - point)))
    if np.hypot(*(graph.nodes[near]["point"] - point)) < reach:
        return near
    new = max(graph.nodes) + 1
    best = None
    for first, second, key, data in graph.edges(keys=True, data=True):
        far = np.hypot(*(data["line"] - point).T)
        if far.min() < reach and (best is None or far.min() < best[0]):
            best = far.min(), int(far.argmin()), (first, second, key)
    if best is None:
        graph.add_node(new, point=point, depth=0.0)
        return new
    _, cut, (first, second, key) = best
    line = graph.edges[first, second, key]["line"]
    if np.hypot(*(line[0] - graph.nodes[first]["point"])) > np.hypot(
        *(line[-1] - graph.nodes[first]["point"])
    ):
        line, cut = line[::-1], len(line) - 1 - cut
    if cut < 2 or cut > len(line) - 3:
        return first if cut < 2 else second
    graph.remove_edge(first, second, key)
    graph.add_node(new, point=line[cut], depth=0.0)
    graph.add_edge(first, new, line=line[: cut + 1])
    graph.add_edge(new, second, line=line[cut:])
    return new


def _loose_ends(graph: nx.MultiGraph, scale: float) -> dict:
    """The direction and width of each street at its dead end, by node."""
    ends = {}
    for node in graph.nodes:
        if graph.degree(node) != 1:
            continue
        _, _, data = next(iter(graph.edges(node, data=True)))
        line, width = data["line"], data["branch"].width if "branch" in data else np.nan
        point = graph.nodes[node]["point"]
        if np.hypot(*(line[0] - point)) < np.hypot(*(line[-1] - point)):
            line = line[::-1]
        back = line[max(0, len(line) - int(25 / scale)) : max(2, len(line) - int(6 / scale))]
        ahead = back[-1] - back[0]
        if np.hypot(*ahead) * scale > 5:
            ends[node] = ahead / np.hypot(*ahead), width
    return ends


def bridge_gaps(graph: nx.MultiGraph, scale: float) -> None:
    """Join streets that stop short of each other, as at a railroad or a compass rose."""
    ends = _loose_ends(graph, scale)
    pairs = []
    for first, (ahead, width) in ends.items():
        for second, (other, opposite) in ends.items():
            gap = graph.nodes[second]["point"] - graph.nodes[first]["point"]
            length = np.hypot(*gap)
            if first < second and 0 < length * scale < BRIDGE and ahead @ other < -0.9:
                alike = not abs(width - opposite) > 0.35 * max(width, opposite)
                if ahead @ gap / length > 0.9 and alike:
                    pairs.append((length, first, second))
    joined = set()
    for _, first, second in sorted(pairs):
        if not joined & {first, second}:
            points = [graph.nodes[node]["point"] for node in (first, second)]
            graph.add_edge(first, second, line=np.linspace(*points, 5))
            joined |= {first, second}


def drop_strays(graph: nx.MultiGraph) -> None:
    """Drop pieces that touch no street with a name or a modern street in its place."""
    for nodes in list(nx.connected_components(graph)):
        branches = [branch for *_, branch in graph.subgraph(nodes).edges(data="branch")]
        if not any(branch.labels or branch.modern > 0.6 for branch in branches):
            graph.remove_nodes_from(nodes)


def _gather(branch: Branch, modern: Modern, labels: list) -> None:
    beside = modern.beside(branch.line[:: max(1, len(branch.line) // 40)])
    branch.modern = float(np.mean([name is not None for name in beside]))
    names = [name for name in beside if name]
    branch.modern_names = sorted(set(names), key=lambda name: -names.count(name))
    ways = directions(branch.line)
    for label in labels:
        far = np.hypot(*(branch.line - label["point"]).T)
        nearest = int(far.argmin())
        half = 6 if np.isnan(branch.width) else branch.width / 2
        if far[nearest] < half + 1 and apart(ways[nearest], label["way"]) < 30:
            branch.labels.append(label)


def tidy_ends(graph: nx.MultiGraph, corner: np.ndarray, scale: float) -> None:
    """Bring the streets at each junction straight to one point."""
    flip = np.array([1, -1])
    for _, data in graph.nodes(data=True):
        data["place"] = (data["point"] + 0.5) * scale * flip + corner
    for node, data in graph.nodes(data=True):
        branches = [branch for *_, branch in graph.edges(node, data="branch")]
        data["place"] = _meeting_place(branches, data["place"], max(8, data["depth"]))
    for first, second, data in graph.edges(data=True):
        branch = data["branch"]
        ends = [graph.nodes[node]["place"] for node in (first, second)]
        line = branch.line
        if first != second and np.hypot(*(line[0] - ends[0])) > np.hypot(*(line[-1] - ends[0])):
            line = line[::-1]
        for turn, node in enumerate((first, second)):
            line = line[::-1] if turn else line
            if graph.degree(node) > 1 and len(line) > 3:
                cut = min(int(branch.width * 0.6 / STEP) + 1, len(line) // 3)
                line = np.vstack([ends[turn], line[cut:]])
            line = line[::-1] if turn else line
        branch.line = simplify(line)


def _meeting_place(branches: list[Branch], place: np.ndarray, reach: float) -> np.ndarray:
    """Where the middle lines of the streets at a junction cross."""
    rows, goals = [], []
    for branch in branches:
        line = _leading_from(branch, place)
        skip = min(len(line) - 2, int(branch.width * 0.6 / STEP) if branch.width > 0 else 0)
        start, ahead = line[skip], line[min(len(line) - 1, skip + 6)] - line[skip]
        length = np.hypot(*ahead)
        if length > 1:
            normal = np.array([-ahead[1], ahead[0]]) / length
            rows.append(normal)
            goals.append(normal @ start)
    if len(rows) < 2:
        return place
    # A weak pull to the old place settles streets that run nearly straight through.
    rows += [np.array([0.1, 0]), np.array([0, 0.1])]
    goals += list(0.1 * place)
    found = np.linalg.lstsq(np.array(rows), np.array(goals))[0]
    return found if np.hypot(*(found - place)) < reach else place


def _leading_from(branch: Branch, place: np.ndarray) -> np.ndarray:
    line = branch.line
    return line if np.hypot(*(line[0] - place)) < np.hypot(*(line[-1] - place)) else line[::-1]


def simplify(line: np.ndarray, loose: float = 0.35) -> np.ndarray:
    """Fewer points for the same line, within ``loose`` meters."""
    origin = line[0]
    short = cv2.approxPolyDP((line - origin).astype(np.float32)[:, None], loose, False)[:, 0]
    return short + origin
