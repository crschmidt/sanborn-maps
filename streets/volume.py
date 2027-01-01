"""Trace the streets of a whole volume, one tile at a time.

The tiles overlap. Each keeps only the streets inside its own square, and the pieces are joined
again where they cross from one square to the next.
"""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_geom
from scipy.spatial import cKDTree

from georeference.atlas import Atlas
from georeference.place import read_bend

from .centerlines import Modern, resample, simplify, trace
from .labels import Index, place_labels
from .laid import Laid, barriers_in
from .space import Branch

GROUND = "EPSG:26986"
WIDE, AROUND = 400, 80  # meters: a tile's own square, and how much it sees beyond that
MEET = 6.0  # meters between two ends at a tile's border that are the same street


def read_modern(path: Path) -> list[tuple[str, np.ndarray]]:
    """Today's streets, by name, from the reference data of the joined map."""
    with gzip.open(path) as file:
        features = json.load(file)["features"]
    return [(f["tags"].get("name", ""), np.array(f["g"][0]).reshape(-1, 2) / 10) for f in features]


def near_box(lines: list, box: tuple) -> list:
    left, bottom, right, top = box
    return [
        (name, line)
        for name, line in lines
        if (line.max(axis=0) > (left, bottom)).all() and (line.min(axis=0) < (right, top)).all()
    ]


class Territory:
    """Which sheet of a volume covers each meter of ground."""

    def __init__(self, path: Path, volume: str):
        features = json.loads(path.read_text())["features"]
        shapes = {}
        for feature in features:
            sheet = feature["properties"]["sheet"]
            if sheet.startswith(f"{volume}-"):
                shapes[sheet] = transform_geom("EPSG:4326", GROUND, feature["geometry"])
        points = np.array(
            [p for shape in shapes.values() for part in shape["coordinates"] for p in part[0]]
        )
        self.left, bottom = np.floor(points.min(axis=0))
        right, self.top = np.ceil(points.max(axis=0))
        self.box = (self.left, bottom, right, self.top)
        size = int(self.top - bottom), int(right - self.left)
        self.grid = np.zeros(size, np.uint8)
        self.sheets = list(shapes)
        corner = from_origin(self.left, self.top, 1, 1)
        for number, shape in enumerate(shapes.values(), 1):
            self.grid[geometry_mask([shape], size, corner, all_touched=True, invert=True)] = number

    def sheets_at(self, points: np.ndarray) -> list[str | None]:
        x = np.floor(points[:, 0] - self.left).astype(int)
        y = np.floor(self.top - points[:, 1]).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < self.grid.shape[1]) & (y < self.grid.shape[0])
        found = self.grid[np.where(inside, y, 0), np.where(inside, x, 0)] * inside
        return [self.sheets[number - 1] if number else None for number in found]

    def overlaps(self, box: tuple) -> bool:
        left, bottom, right, top = box
        columns = slice(max(0, int(left - self.left)), max(0, int(right - self.left)))
        rows = slice(max(0, int(self.top - top)), max(0, int(self.top - bottom)))
        return bool(self.grid[rows, columns].any())


def clip(line: np.ndarray, box: tuple) -> list[np.ndarray]:
    """The parts of a line inside a box, ending on its border."""
    left, bottom, right, top = box
    parts, part = [], []
    for start, end in zip(line, line[1:]):
        low, high = 0.0, 1.0
        for axis, least, most in ((0, left, right), (1, bottom, top)):
            step = end[axis] - start[axis]
            if step == 0:
                if not least <= start[axis] < most:
                    low, high = 1.0, 0.0
                continue
            ends = sorted(((least - start[axis]) / step, (most - start[axis]) / step))
            low, high = max(low, ends[0]), min(high, ends[1])
        if low < high:
            if not part:
                part = [start + low * (end - start)]
            part.append(start + high * (end - start))
        if part and (low >= high or high < 1):
            parts.append(np.array(part))
            part = []
    return [*parts, np.array(part)] if part else parts


def trace_tile(laid: list[Laid], square: tuple, modern: list, labels: list) -> list[dict]:
    """The pieces of street inside a tile's own square."""
    left, bottom, right, top = square
    box = (left - AROUND, bottom - AROUND, right + AROUND, top + AROUND)
    pages = barriers_in(laid, box)
    if not pages:
        return []
    near = [
        label
        for label in labels
        if box[0] < label["point"][0] < box[2] and box[1] < label["point"][1] < box[3]
    ]
    today = Modern.from_lines(near_box(modern, box))
    graph = trace(pages, np.array([box[0], box[3]]), today, near)
    pieces = []
    for *_, branch in graph.edges(data="branch"):
        for part in clip(branch.line, square):
            pieces.append({"line": part, "branch": branch})
    return pieces


def _on_border(point: np.ndarray, corner: tuple) -> bool:
    off = (point - corner) / WIDE
    return bool((np.abs(off - np.round(off)) * WIDE < 0.05).any())


def join_tiles(pieces: list[dict], corner: tuple) -> nx.MultiGraph:
    """One network from the pieces of all tiles."""
    ends = np.array([piece["line"][end] for piece in pieces for end in (0, -1)])
    border = np.array([_on_border(end, corner) for end in ends])
    same = nx.Graph()
    same.add_nodes_from(range(len(ends)))
    same.add_edges_from(cKDTree(ends).query_pairs(0.05))
    places = np.flatnonzero(border)
    pairs = []
    if len(places):
        for first, second in cKDTree(ends[places]).query_pairs(MEET):
            one, other = places[first], places[second]
            pairs.append((np.hypot(*(ends[one] - ends[other])), one, other))
    taken = set()
    for _, one, other in sorted(pairs):
        if not taken & {one, other} and one // 2 != other // 2:
            same.add_edge(one, other)
            taken |= {one, other}
    graph, home = nx.MultiGraph(), {}
    for number, group in enumerate(nx.connected_components(same)):
        graph.add_node(number, place=ends[sorted(group)].mean(axis=0))
        home.update(dict.fromkeys(group, number))
    for number, piece in enumerate(pieces):
        first, second = home[2 * number], home[2 * number + 1]
        line = piece["line"].copy()
        line[0], line[-1] = graph.nodes[first]["place"], graph.nodes[second]["place"]
        length = float(np.hypot(*np.diff(line, axis=0).T).sum())
        graph.add_edge(first, second, line=line, parts=[(max(length, 0.01), piece["branch"])])
    # Short ends left at a border are where one tile saw a street and its neighbor did not.
    for node in list(graph):
        if graph.degree(node) == 1 and _on_border(graph.nodes[node]["place"], corner):
            first, second, data = next(iter(graph.edges(node, data=True)))
            if data["parts"][0][0] < 12:
                graph.remove_node(node)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def merge_through(graph: nx.MultiGraph, may_join) -> None:
    """Join the two lines at each place where only two meet and ``may_join`` agrees."""
    for node in list(graph):
        edges = list(graph.edges(node, keys=True, data=True))
        if graph.degree(node) != 2 or len(edges) != 2:
            continue
        (_, before, _, first), (_, after, _, second) = edges
        if before == node or not may_join(first, second, graph.nodes[node]["place"]):
            continue
        place = graph.nodes[node]["place"]
        one, two = first["line"], second["line"]
        if np.hypot(*(one[0] - place)) < np.hypot(*(one[-1] - place)):
            one = one[::-1]
        if np.hypot(*(two[0] - place)) > np.hypot(*(two[-1] - place)):
            two = two[::-1]
        parts = first["parts"] + second["parts"]
        joined = {**first, "line": np.vstack([one, two[1:]]), "parts": parts}
        graph.remove_node(node)
        graph.add_edge(before, after, **joined)


def read_labels(
    atlas_folder: Path, volume: str, read: Path, index: Index
) -> tuple[list[dict], list[dict]]:
    """All names and printed widths of a volume, on the ground."""
    atlas = Atlas.load(atlas_folder)
    positions = read_bend(atlas).positions()
    names, widths = [], []
    for sheet, position in positions.items():
        if not (read / f"{volume}-{atlas.page(sheet).name}.json").exists():
            print(f"{volume}-{sheet} has not been read", flush=True)
            continue
        here = place_labels(atlas, volume, sheet, position, read, index)
        names += here[0]
        widths += here[1]
    return names, widths


def trace_volume(
    laid: list[Laid], territory: Territory, modern: list, labels: list, work: Path
) -> nx.MultiGraph:
    """Trace every tile that a volume covers. Finished tiles are kept, so a run can go on later."""
    work.mkdir(parents=True, exist_ok=True)
    left, bottom, right, top = territory.box
    pieces = []
    for x in np.arange(left, right, WIDE):
        for y in np.arange(bottom, top, WIDE):
            square = (x, y, x + WIDE, y + WIDE)
            if not territory.overlaps(square):
                continue
            file = work / f"{x:.0f}-{y:.0f}.pickle"
            if not file.exists():
                found = trace_tile(laid, square, modern, labels)
                file.write_bytes(pickle.dumps(found))
                print(file.stem, len(found), flush=True)
            pieces += pickle.loads(file.read_bytes())
    graph = join_tiles(pieces, (left, bottom))
    merge_through(graph, lambda first, second, place: _on_border(place, (left, bottom)))
    return graph


def to_degrees(line: np.ndarray) -> list[list[float]]:
    across, up = transform(GROUND, "EPSG:4326", *simplify(line, 0.2).T)
    return [[round(x, 7), round(y, 7)] for x, y in zip(across, up)]


__all__ = ["Branch", "Territory", "read_labels", "read_modern", "resample", "trace_volume"]
