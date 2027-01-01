"""Name the street sections of a volume and write them as GeoJSON."""

from __future__ import annotations

import difflib
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from .centerlines import Modern, apart, directions, resample
from .labels import Index, names_not_printed, printed_width, without_misspelled, words_of
from .laid import lay_pages
from .volume import (
    Territory,
    merge_through,
    near_box,
    read_labels,
    read_modern,
    to_degrees,
    trace_volume,
)

FOOT = 0.3048
LINE = 2  # feet: widths come out this much too small, as lines are made thicker to find them
STRAIGHT = 25.0  # degrees a street can turn at a junction and keep its name
ON_LINE = 0.35  # share of the width that lettering can lie off the middle


def add_names(graph: nx.MultiGraph, labels: list[dict]) -> None:
    """Give each section the names lettered along it."""
    edges = list(graph.edges(keys=True, data=True))
    lines = [resample(data["line"]) for *_, data in edges]
    owner = np.repeat(np.arange(len(lines)), [len(line) for line in lines])
    points, ways = np.vstack(lines), np.concatenate([directions(line) for line in lines])
    tree = cKDTree(points)
    for *_, data in edges:
        length = [(size, part.width) for size, part in data["parts"] if np.isfinite(part.width)]
        data["width"] = _middle(length)
        data["votes"], data["kinds"] = Counter(), Counter()
    for label in labels:
        near = np.array(tree.query_ball_point(label["point"], 25), int)
        near = near[apart(ways[near], label["way"]) < 22] if len(near) else near
        far = np.hypot(*(points[near] - label["point"]).T)
        for index in near[np.argsort(far)]:
            data = edges[owner[index]][3]
            width = data["width"] if np.isfinite(data["width"]) else 12
            if np.hypot(*(points[index] - label["point"])) < max(3, ON_LINE * width):
                weight = label["alike"] * min(label["count"], 4)
                data["votes"][label["name"]] += weight * (1 if label["alike"] > 0.94 else 0.4)
                data["kinds"][label["kind"]] += 1
                break
    for *_, data in edges:
        data["name"], data["source"] = None, None
        if data["votes"]:
            # DORCHESTER and EAST DORCHESTER count together. The longer one names the street.
            totals = Counter()
            for name in data["votes"]:
                totals[name] = sum(
                    votes for other, votes in data["votes"].items() if name.endswith(other)
                )
            data["name"], data["source"] = totals.most_common(1)[0][0], "read here"
            if totals.most_common(1)[0][1] < 1:
                data["source"] = "read poorly"


def _middle(pairs: list[tuple[float, float]]) -> float:
    """The median of values weighted by the length each one holds for."""
    if not pairs:
        return np.nan
    pairs = sorted((value, size) for size, value in pairs)
    share = np.cumsum([size for _, size in pairs]) / sum(size for _, size in pairs)
    return pairs[int(np.searchsorted(share, 0.5))][0]


def _ahead(data: dict, place: np.ndarray) -> np.ndarray:
    """The direction in which a section leaves a junction."""
    line = data["line"]
    if np.hypot(*(line[0] - place)) > np.hypot(*(line[-1] - place)):
        line = line[::-1]
    line = resample(line)
    step = line[min(len(line) - 1, 10)] - line[0]
    return step / max(np.hypot(*step), 1e-9)


def _onward(graph: nx.MultiGraph, node: int, edge: tuple) -> tuple | None:
    """The section that carries a street on through a junction, if one does."""
    place = graph.nodes[node]["place"]
    here = _ahead(graph.edges[edge], place)
    best = None
    for first, second, key in graph.edges(node, keys=True):
        other = (first, second, key)
        if {first, second} == set(edge[:2]) and key == edge[2]:
            continue
        turn = np.degrees(np.arccos(np.clip(-here @ _ahead(graph.edges[other], place), -1, 1)))
        if turn < STRAIGHT and (best is None or turn < best[0]):
            best = turn, other
    return best[1] if best else None


def carry_names(graph: nx.MultiGraph) -> None:
    """Name sections without lettering after the street they continue.

    Lettering is often a block apart. A name carries on until the next lettering, but where two
    names meet head on, only the sections that modern streets assign to one of them get it.
    """
    found = {}
    for first, second, key, data in graph.edges(keys=True, data=True):
        if data["name"]:
            continue
        names = []
        for node in (first, second):
            edge, at, seen = (first, second, key), node, set()
            for _ in range(12):
                seen.add(frozenset(edge[:2]) | {("key", edge[2])})
                onward = _onward(graph, at, edge)
                if onward is None or frozenset(onward[:2]) | {("key", onward[2])} in seen:
                    break
                name = graph.edges[onward]["name"]
                if name:
                    names.append(name)
                    break
                at = onward[1] if onward[0] == at else onward[0]
                edge = onward
        modern = _modern_own(data)
        # FOURTH may be read on one side and EAST FOURTH on the other.
        names = [max((n for n in names if n.endswith(name)), key=len) for name in names]
        sure = [name for name in names if _alike(name, modern)]
        if sure or len(set(names)) == 1:
            found[first, second, key] = (sure or names)[0]
    for edge, name in found.items():
        graph.edges[edge].update(name=name, source="carried on")


def _modern_own(data: dict) -> str | None:
    """Today's name for a section, without its kind."""
    name = data.get("modern")
    return words_of(name)[0] if name else None


def _alike(name: str | None, other: str | None) -> bool:
    if not name or not other:
        return False
    plain = [
        " ".join(w for w in one.split() if w not in ("EAST", "WEST", "NORTH", "SOUTH")) or one
        for one in (name, other)
    ]
    return plain[0] == plain[1] or difflib.SequenceMatcher(None, *plain).ratio() > 0.82


def add_modern_names(graph: nx.MultiGraph, modern: Modern) -> None:
    """Find today's street beside each section."""
    for *_, data in graph.edges(data=True):
        beside = modern.beside(resample(data["line"]))
        names = Counter(name for name in beside if name)
        data["on_modern"] = float(np.mean([name is not None for name in beside]))
        data["modern"] = names.most_common(1)[0][0] if names and data["on_modern"] > 0.5 else None


def name_from_modern(graph: nx.MultiGraph, index: Index) -> None:
    """Use today's name where the volume's index has it too and nothing else was read.

    This is how streets with one letter for a name get theirs.
    """
    for *_, data in graph.edges(data=True):
        own = _modern_own(data)
        unsure = data["source"] == "read poorly" or sum(data["votes"].values()) < 2
        if data["name"] and data["name"] not in index:
            data["source"] = "read poorly"
        if own in index and data["name"] and own.endswith(f" {data['name']}"):
            data.update(name=own, source="read here")  # which of EAST and WEST FOURTH it is
        elif own in index.printed and (not data["name"] or unsure):
            data.update(name=own, source="modern name in the index")


def add_printed(graph: nx.MultiGraph, widths: list[dict]) -> None:
    """Attach printed widths to the sections they are written in."""
    edges = list(graph.edges(data=True))
    lines = [resample(data["line"]) for *_, data in edges]
    owner = np.repeat(np.arange(len(lines)), [len(line) for line in lines])
    points = np.vstack(lines)
    tree = cKDTree(points)
    for *_, data in edges:
        data["printed"] = Counter()
    for one in widths:
        best = None
        for index in tree.query_ball_point(one["point"], 25):
            data = edges[owner[index]][2]
            if not np.isfinite(data["width"]):
                continue
            far = np.hypot(*(points[index] - one["point"]))
            feet = data["width"] / FOOT + LINE
            number = printed_width(one["votes"], feet)
            if far < data["width"] / 2 + 1 and number and (best is None or far < best[0]):
                best = far, data, number
        if best:
            best[1]["printed"][best[2]] += 1


def full_name(
    own: str | None, index: Index, kinds: Counter, modern: str | None = None
) -> str | None:
    """A street's name with its kind, as the index prints it if it is there.

    Dorchester has both a Street and an Avenue. The lettering settles which it is, or else the
    name of the ``modern`` street in the same place.
    """
    if own is None:
        return None
    known = index.names(own) or [f"{own.title()} Street"]
    today, kind_today = words_of(modern or "")
    read = [kind for kind, _ in kinds.most_common()]
    for kind in [*read, kind_today if today == own else None]:
        for name in known:
            if kind and name.endswith(kind):
                return name
    for name in index.printed.get(own, []):
        if name.endswith("Street"):
            return name
    return known[0]


def describe(data: dict, territory: Territory, index: Index) -> dict:
    """The properties of one section."""
    width = None if not np.isfinite(data["width"]) else round(data["width"] / FOOT + LINE)
    printed = data["printed"].most_common(1)[0][0] if data["printed"] else None
    sheets = Counter(filter(None, territory.sheets_at(resample(data["line"]))))
    least = max(1, 0.05 * sum(sheets.values()))
    steady = np.average(
        [part.steady for _, part in data["parts"]], weights=[size for size, _ in data["parts"]]
    )
    if data["on_modern"] <= 0.5:
        status = "gone"
    elif not data["modern"] or not data["name"]:
        status = "unknown"
    else:
        status = "same" if _alike(data["name"], _modern_own(data)) else "renamed"
    points = [
        data["source"] in ("read here", "modern name in the index"),
        data["source"] == "carried on" and status == "same",
        data["on_modern"] > 0.8,
        printed is not None,
        steady > 0.6,
    ]
    score = sum(points)
    name = full_name(data["name"], index, data["kinds"], data["modern"])
    return {
        "name": name,
        "name_from": data["source"],
        "in_index": index.prints(name) if name else None,
        "width_ft": width,
        "printed_width_ft": printed,
        "sheets": sorted(sheet for sheet, count in sheets.items() if count >= least),
        "confidence": "high" if score >= 3 else "medium" if score == 2 else "low",
        "modern": status,
        "modern_name": data["modern"],
        "length_m": round(float(np.hypot(*np.diff(data["line"], axis=0).T).sum()), 1),
        "steady": round(float(steady), 2),
    }


def is_stray(data: dict) -> bool:
    """Whether a section has nothing to say that it is a street but two edges that don't hold."""
    if data["name"] or data["printed"]:
        return False
    sizes, parts = zip(*data["parts"])
    steady = np.average([part.steady for part in parts], weights=sizes)
    if not np.isfinite(data["width"]) or any(part.beside_tracks for part in parts):
        return True
    return bool(data["width"] > 24 or steady < (0.4 if data["on_modern"] > 0.6 else 0.8))


def same_street(first: dict, second: dict, _place: np.ndarray) -> bool:
    if first["kinds"] and second["kinds"] and not set(first["kinds"]) & set(second["kinds"]):
        return False
    return first["name"] == second["name"] and bool(
        abs(first["width"] - second["width"]) < 0.15 * max(first["width"], second["width"])
    )


def read_names(index_file: Path, lettering: Path) -> Index:
    """The printed index of a volume, with the names that only its sheets have."""
    index, volume = Index.read(index_file), index_file.stem
    others = set(index_file.parent.rglob("*.txt")) - {index_file}
    elsewhere = {name for file in others for name in file.read_text(encoding="utf-8").splitlines()}
    added = {}
    for file in sorted(lettering.glob(f"{volume}-*.json")):
        for name in names_not_printed(json.loads(file.read_text())["text"], index, elsewhere):
            added.setdefault(name, []).append(file.stem)
    for name, pages in added.items():
        print("not in the index:", name, *pages, flush=True)
    return Index.of(index_file.read_text(encoding="utf-8").splitlines(), list(added))


def build(city: Path, volume: str) -> None:
    """Trace a volume's streets into ``streets-<volume>.geojson`` in the city's streets folder."""
    folder, atlas_folder = city / "streets", city / "volumes" / volume
    index_file, work = folder / "index" / f"{volume}.txt", folder / "work" / "tiles" / volume
    if not index_file.exists():
        raise SystemExit(f"{index_file} is missing. It lists the streets in the printed index.")
    lettering = folder / "work" / "lettering"
    index = read_names(index_file, lettering)
    territory = Territory(city / "map/generated/sheets.geojson", volume)
    left, bottom, right, top = territory.box
    box = (left - 100, bottom - 100, right + 100, top + 100)
    modern = near_box(read_modern(city / "map/work/reference/streets.json.gz"), box)
    labels, widths = read_labels(atlas_folder, volume, lettering, index)
    labels = without_misspelled(labels, index)
    laid = list(lay_pages(atlas_folder, None, work / "pages").values())
    graph = trace_volume(laid, territory, modern, labels, work)
    today = Modern.from_lines(modern)
    for _ in range(2):  # the second time, for the sections that joined
        add_names(graph, labels)
        add_modern_names(graph, today)
        name_from_modern(graph, index)
        carry_names(graph)
        merge_through(graph, same_street)
    add_names(graph, labels)
    add_modern_names(graph, today)
    name_from_modern(graph, index)
    carry_names(graph)
    add_printed(graph, widths)
    features = []
    for *_, data in graph.edges(data=True):
        inside = np.mean([bool(sheet) for sheet in territory.sheets_at(resample(data["line"]))])
        if inside < 0.5 or is_stray(data):
            continue
        points = to_degrees(data["line"])
        if len(points) < 2:
            continue
        line = {"type": "LineString", "coordinates": points}
        about = describe(data, territory, index)
        features.append({"type": "Feature", "properties": about, "geometry": line})
    (folder / f"streets-{volume}.geojson").write_text(
        '{"type": "FeatureCollection", "features": [\n'
        + ",\n".join(json.dumps(feature) for feature in features)
        + "\n]}\n"
    )
    print(len(features), "sections", Counter(f["properties"]["modern"] for f in features))
