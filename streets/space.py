"""Find the ground that streets take up, and thin it to a first network of lines."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

CELL = 0.2  # meters for each pixel of the barrier
THIN = 2  # the network is thinned on pixels this many times larger
MARK = 7.0  # meters: a barrier smaller than this, standing free, is lettering and not an edge
DRAWING = 30.0  # meters: the same for compass roses and sheet numbers, which have no paint
BAR = 80.0, 5.0, 0.9  # meters: a scale bar's most length and breadth, and least solid breadth
SPECK = 40.0  # square meters: smaller islands in a street are filled
WIDEST = 16.0  # meters from the middle of a crossing to the junctions that it was split into
NARROWEST = 2.4  # meters: narrower passages are left out


@dataclass
class Branch:
    """A stretch of street between two junctions or ends. Points are on the ground, in meters."""

    line: np.ndarray
    width: float = np.nan  # meters, from edge to edge
    steady: float = 0.0  # share of its length where both edges stay that far apart
    one_sided: float = 0.0  # the same for the better one of its two edges
    beside_tracks: bool = False
    blocked: float = 0.0  # share of its length where the middle is no open ground
    modern: float = 0.0  # share of its length along a modern street
    modern_names: list[str] = field(default_factory=list)
    labels: list = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.line, axis=0).T).sum())


def remove_marks(barrier: np.ndarray) -> np.ndarray:
    """Drop lettering, compass roses and other marks that stand free. Gives 1 for what is left."""
    solid = (barrier > 0).astype(np.uint8)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    painted = np.bincount(labels.ravel(), weights=(barrier == 2).ravel()) / boxes[:, 4]
    sides = np.sort(boxes[:, 2:4] * CELL, axis=1)
    size = np.hypot(*sides.T)
    # A piece of a lot line stands free too, but it is long and narrow.
    drawing = (size < DRAWING) & (painted < 0.1) & (sides[:, 0] > 0.3 * sides[:, 1])
    drawing &= boxes[:, 4] * CELL**2 > 0.06 * sides[:, 0] * sides[:, 1]
    bar = (size > MARK) & (size < BAR[0]) & (painted < 0.1)
    for number in np.flatnonzero(bar):
        x, y, width, height, area = boxes[number]
        rows, columns = np.nonzero(labels[y : y + height, x : x + width] == number)
        _, sizes, _ = cv2.minAreaRect(np.column_stack([columns, rows]).astype(np.float32))
        narrow, long = sorted(side * CELL + CELL for side in sizes)
        bar[number] = narrow < BAR[1] and area * CELL**2 / long > BAR[2]
    keep = (size > MARK) & ~drawing & ~bar
    keep[0] = False
    return keep[labels].astype(np.uint8)


def open_ground(barrier: np.ndarray, seeds: np.ndarray, least: int = 8) -> np.ndarray:
    """1 on the open ground that at least ``least`` of the seed pixels (x, y) fall in."""
    _, labels = cv2.connectedComponents(1 - barrier, connectivity=4)
    x, y = np.asarray(seeds, int).reshape(-1, 2).T
    inside = (x >= 0) & (y >= 0) & (x < barrier.shape[1]) & (y < barrier.shape[0])
    hits = np.bincount(labels[y[inside], x[inside]], minlength=labels.max() + 1)
    hits[0] = 0
    return (hits >= least)[labels].astype(np.uint8)


def thin(space: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle lines of the space and the distance to its edge, in ``THIN`` times larger ones."""
    size = space.shape[1] // THIN, space.shape[0] // THIN
    small = (cv2.resize(space * 255, size, interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    cell = CELL * THIN
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(1 - small, connectivity=8)
    small[(boxes[:, 4] * cell**2 < SPECK)[labels]] = 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(NARROWEST / cell) | 1,) * 2)
    small = cv2.morphologyEx(small, cv2.MORPH_OPEN, disk)
    return skeletonize(small > 0), cv2.distanceTransform(small, cv2.DIST_L2, 5) * cell


def _neighbors(lines: np.ndarray) -> np.ndarray:
    return ndimage.convolve(lines.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")


def _walk(pixels: np.ndarray) -> np.ndarray:
    """Put a branch's pixels in order, from one end to the other."""
    here = {tuple(pixel) for pixel in pixels}
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]

    def near(pixel):
        return [q for a, b in steps if (q := (pixel[0] + a, pixel[1] + b)) in here]

    start = next((pixel for pixel in sorted(here) if len(near(pixel)) <= 1), min(here))
    order = [start]
    here.discard(start)
    while ahead := near(order[-1]):
        # Prefer a straight step, so that corners aren't cut and left behind.
        ahead.sort(key=lambda q: abs(q[0] - order[-1][0]) + abs(q[1] - order[-1][1]))
        order.append(ahead[0])
        here.discard(ahead[0])
    return np.array(order)


def network(lines: np.ndarray, depth: np.ndarray) -> nx.MultiGraph:
    """Thinned lines as a graph. Nodes have a ``point``, edges a ``line``, in thin pixels (x, y)."""
    crossing = lines & (_neighbors(lines) >= 4)
    _, nodes = cv2.connectedComponents(crossing.astype(np.uint8), connectivity=8)
    body = lines & ~crossing
    _, pieces = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    graph = nx.MultiGraph()
    for node, box in enumerate(ndimage.find_objects(nodes), 1):
        rows, columns = np.nonzero(nodes[box] == node)
        point = np.array([columns.mean() + box[1].start, rows.mean() + box[0].start])
        graph.add_node(node, point=point)
    spare = int(nodes.max()) + 1
    for piece, box in enumerate(ndimage.find_objects(pieces), 1):
        pixels = np.argwhere(pieces[box] == piece) + [box[0].start, box[1].start]
        order = _walk(pixels)
        ends = []
        for row, column in (order[0], order[-1]):
            around = nodes[max(0, row - 1) : row + 2, max(0, column - 1) : column + 2]
            touching = [int(node) for node in np.unique(around) if node and node not in ends]
            if touching:
                ends.append(touching[0])
            else:
                graph.add_node(spare, point=np.array([column, row], float))
                ends.append(spare)
                spare += 1
        line = order[:, ::-1].astype(float)
        line = np.vstack([graph.nodes[ends[0]]["point"], line, graph.nodes[ends[1]]["point"]])
        graph.add_edge(*ends, line=line)
    for _, data in graph.nodes(data=True):
        x, y = np.round(data["point"]).astype(int)
        data["depth"] = float(depth[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].max(initial=0))
    return graph


def drop_spurs(graph: nx.MultiGraph, scale: float) -> None:
    """Drop dead ends that only reach from the middle of a street to a bump in its edge."""
    while True:
        spurs = []
        for first, second, key, data in graph.edges(keys=True, data=True):
            ends = sorted((first, second), key=graph.degree)
            if graph.degree(ends[0]) == 1 and graph.degree(ends[1]) > 2:
                if _length(data["line"]) * scale < 1.25 * graph.nodes[ends[1]]["depth"] + 2:
                    spurs.append((_length(data["line"]), ends[1], (first, second, key)))
        if not spurs:
            return
        cut = set()
        for _, node, edge in sorted(spurs, key=lambda spur: spur[0]):
            if node not in cut:  # one at a time at each junction, as the last two may be a street
                graph.remove_edge(*edge)
                cut.add(node)
        graph.remove_nodes_from(list(nx.isolates(graph)))
        join_through(graph)


def merge_nodes(graph: nx.MultiGraph, scale: float) -> None:
    """Join junctions that one wide crossing was split into. ``scale`` is meters for each pixel.

    Open ground is wide too. There, one junction after another could join and end up far from
    the streets that led to them, so the junctions that join all have to lie close together.
    """
    apart = set()
    while True:
        short = [
            (first, second, key)
            for first, second, key, data in graph.edges(keys=True, data=True)
            if first != second
            and (first, second) not in apart
            and min(graph.degree(first), graph.degree(second)) > 1
            and _length(data["line"]) * scale
            < 1.1 * max(graph.nodes[first]["depth"], graph.nodes[second]["depth"])
        ]
        if not short:
            return
        first, second, key = min(short, key=lambda edge: _length(graph.edges[edge]["line"]))
        one, two = graph.nodes[first], graph.nodes[second]
        places = one.get("places", [one["point"]]) + two.get("places", [two["point"]])
        middle, depth = np.mean(places, axis=0), max(one["depth"], two["depth"])
        if max(np.hypot(*(place - middle)) for place in places) * scale > min(depth, WIDEST):
            apart |= {(first, second), (second, first)}
            continue
        graph.remove_edge(first, second, key)
        two_was = two["point"]
        one.update(point=middle, depth=depth, places=places)
        for _, end, data in list(graph.edges(second, data=True)):
            other = first if end == second else end
            line = data["line"] if _starts_at(data["line"], two_was) else data["line"][::-1]
            graph.add_edge(first, other, **{**data, "line": line})
        graph.remove_node(second)


def _starts_at(line: np.ndarray, point: np.ndarray) -> bool:
    return bool(np.hypot(*(line[0] - point)) <= np.hypot(*(line[-1] - point)))


def _length(line: np.ndarray) -> float:
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


def join_through(graph: nx.MultiGraph) -> None:
    """Make one edge of two that meet where nothing else does."""
    for node in list(graph.nodes):
        edges = list(graph.edges(node, keys=True))
        if graph.degree(node) != 2 or len(edges) != 2 or graph.nodes[node].get("corner"):
            continue
        point, parts = graph.nodes[node]["point"], []
        others = []
        for edge in edges:
            line = graph.edges[edge]["line"]
            toward = np.hypot(*(line[0] - point)) < np.hypot(*(line[-1] - point))
            parts.append(line[::-1] if toward else line)
            others.append(edge[1])
        line = np.vstack([parts[0], point, parts[1][::-1]])
        graph.remove_node(node)
        graph.add_edge(*others, line=line)


def split_corners(graph: nx.MultiGraph, scale: float) -> None:
    """Cut lines where a street turns a corner, so that each side can be straight."""
    spare = max((node for node in graph.nodes), default=0) + 1
    for first, second, key, data in list(graph.edges(keys=True, data=True)):
        if data.get("branch") is not None:
            continue
        line = data["line"]
        start = graph.nodes[first]["point"]
        if np.hypot(*(line[0] - start)) > np.hypot(*(line[-1] - start)):
            line = line[::-1]
        short = cv2.approxPolyDP(line.astype(np.float32)[:, None], 3 / scale, False)[:, 0]
        ahead = np.diff(short, axis=0)
        long = np.hypot(*ahead.T) * scale > 12
        ways = np.degrees(np.arctan2(ahead[:, 1], ahead[:, 0]))
        turns = np.abs((np.diff(ways) + 180) % 360 - 180)
        corners = short[1:-1][(turns > 42) & long[:-1] & long[1:]]
        if not len(corners):
            continue
        cuts = [int(np.hypot(*(line - corner).T).argmin()) for corner in corners]
        nodes = [first, *range(spare, spare + len(cuts)), second]
        spare += len(cuts)
        graph.remove_edge(first, second, key)
        for node, cut in zip(nodes[1:-1], cuts):
            graph.add_node(node, point=line[cut], depth=0.0, corner=True)
        for start, end, low, high in zip(nodes, nodes[1:], [0, *cuts], [*cuts, len(line) - 1]):
            graph.add_edge(start, end, line=line[low : high + 1])
