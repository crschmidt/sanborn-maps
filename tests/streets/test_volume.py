from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from streets.labels import Index
from streets.sections import _alike, carry_names, full_name, same_street
from streets.space import Branch
from streets.volume import clip, join_tiles, merge_through

INDEX = Index.read(Path(__file__).parents[2] / "atlases/boston/streets/index/4.txt")


def test_clip_cuts_a_line_at_the_border():
    parts = clip(np.array([[-10.0, 5], [30, 5]]), (0, 0, 10, 10))
    assert len(parts) == 1
    assert np.allclose(parts[0], [[0, 5], [10, 5]])


def test_clip_keeps_both_visits():
    line = np.array([[5.0, 5], [15, 5], [15, 8], [5, 8]])
    assert len(clip(line, (0, 0, 10, 10))) == 2


def test_tiles_join_at_their_border():
    def piece(*points):
        return {"line": np.array(points, float), "branch": Branch(np.zeros((2, 2)), width=12.0)}

    pieces = [piece([300, 50], [400, 50]), piece([400, 51], [500, 51])]
    graph = join_tiles(pieces, (0, 0))
    merge_through(graph, lambda *_: True)
    assert graph.number_of_edges() == 1
    (*_, data) = next(iter(graph.edges(data=True)))
    assert len(data["parts"]) == 2


def street(*names):
    graph = nx.MultiGraph()
    for number in range(len(names) + 1):
        graph.add_node(number, place=np.array([100.0 * number, 0]))
    for number, name in enumerate(names):
        line = np.array([[100.0 * number, 0], [100.0 * (number + 1), 0]])
        graph.add_edge(
            number, number + 1, line=line, name=name, width=12.0, parts=[], votes=Counter()
        )
    return graph


def names_of(graph):
    return [name for *_, name in sorted(graph.edges(data="name"))]


def test_names_carry_on_between_lettering():
    graph = street("ELM", None, None, "ELM", None)
    carry_names(graph)
    assert names_of(graph) == ["ELM"] * 5


def test_names_do_not_carry_on_where_two_meet():
    graph = street("ELM", None, "OAK")
    carry_names(graph)
    assert names_of(graph) == ["ELM", None, "OAK"]


def test_compass_points_do_not_make_a_street_renamed():
    assert _alike("EAST BROADWAY", "BROADWAY")
    assert not _alike("ELM", "OAK")
    assert not _alike("ELM", None)


def test_only_like_sections_join():
    one, other = (
        {"name": "ELM", "width": 12.0, "kinds": {}},
        {"name": "ELM", "width": 12.5, "kinds": {}},
    )
    assert same_street(one, other, None)
    assert not same_street(one, {**other, "width": 20.0}, None)


def test_a_street_and_a_court_of_one_name_are_told_apart():
    assert full_name("ELLERY", INDEX, Counter({"Court": 1})) == "Ellery Court"
    assert full_name("ELLERY", INDEX, Counter()) == "Ellery Street"
    assert full_name("DORCHESTER", INDEX, Counter(), "Dorchester Avenue") == "Dorchester Avenue"


def test_a_street_only_on_the_sheets_needs_its_kind_read():
    index = Index.of(["Everett Road"], ["Everett Avenue"])
    assert full_name("EVERETT", index, Counter({"Avenue": 1})) == "Everett Avenue"
    assert full_name("EVERETT", index, Counter()) == "Everett Road"
