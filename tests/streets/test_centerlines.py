import numpy as np

from streets.centerlines import (
    Modern,
    apart,
    fit,
    is_street,
    resample,
    simplify,
    trace,
    usual_width,
)
from streets.space import Branch


def crossing(width=60, size=900, across=450):
    """Four blocks around two streets, at 20 cm a pixel."""
    barrier = np.ones((size, size), np.uint8)
    half = width // 2
    barrier[across - half : across + half] = 0
    barrier[:, across - half : across + half] = 0
    return barrier


def test_angles_wrap_around():
    assert apart(178.0, 2.0) == 4


def test_usual_width_ignores_openings():
    assert usual_width(np.array([12.0] * 20 + [40.0] * 9)) == 12


def test_fit_finds_the_middle():
    barrier = np.ones((200, 900), np.uint8)
    barrier[70:130] = 0
    line = np.column_stack([np.linspace(5, 175, 80), np.full(80, 17.0)])
    branch = fit(barrier, line)
    assert np.abs(branch.line[:, 1] - 20).max() < 0.5
    assert abs(branch.width - 12) < 0.5
    assert branch.steady > 0.9


def test_a_narrow_dead_end_needs_a_reason():
    line = np.array([[0.0, 0], [30, 0]])
    yard = Branch(line, width=4.0, steady=0.5, one_sided=0.6)
    assert not is_street(yard, dead_end=True)
    named = Branch(line, width=4.0, steady=0.5, one_sided=0.6, labels=[{"name": "ELM"}])
    assert is_street(named, dead_end=True)


def test_two_streets_meet_in_one_place():
    size = 180.0
    lines = [
        ("Main Street", np.array([[0.0, 90], [size, 90]])),
        ("Elm Street", np.array([[90.0, 0], [90, size]])),
    ]
    graph = trace([crossing()], np.array([0.0, size]), Modern.from_lines(lines), [])
    assert graph.number_of_edges() == 4
    center = max(graph.nodes, key=graph.degree)
    assert graph.degree(center) == 4
    assert np.hypot(*(graph.nodes[center]["place"] - 90)) < 1
    for *_, branch in graph.edges(data="branch"):
        assert abs(branch.width - 12) < 0.6


def test_simplify_and_resample_keep_the_ends():
    line = np.column_stack([np.linspace(0, 50, 40), np.zeros(40)]) + 236000
    assert len(simplify(line)) == 2
    assert np.allclose(resample(line)[[0, -1]], line[[0, -1]])
