"""Pipes with two sizes are cut at corners, and what was judged by eye has the last word."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import water.city
from water.city import City, find_hydrants, gather_labels, read_by_hand, split_at_labels
from water.labels import FIRE_SERVICE, ORDINARY, Label
from water.pipes import Pipe

PIPE = Pipe(np.array([[0.0, 0], [500, 0], [1000, 0]]), 30, 0.6)
NO_CORNERS = np.zeros((0, 2))


def label(along, size, service=ORDINARY, sure=1.0):
    return Label(along, size, service, sure, f'{size}"W. PIPE')


def test_one_size_leaves_a_pipe_whole():
    [(part, found)] = split_at_labels(PIPE, [label(200, 6), label(800, 6)], NO_CORNERS)
    assert part is PIPE
    assert found.size == 6


def test_no_label_says_nothing():
    assert split_at_labels(PIPE, [], NO_CORNERS) == [(PIPE, None)]


def test_two_sizes_are_cut_at_the_corner_between_them():
    corners = np.array([[620.0, 4], [950, 0]])
    parts = split_at_labels(PIPE, [label(200, 6), label(800, 12)], corners)
    assert [found.size for _, found in parts] == [6, 12]
    assert [part.length for part, _ in parts] == pytest.approx([620, 380], abs=1)


def test_without_a_corner_the_cut_is_halfway():
    parts = split_at_labels(PIPE, [label(200, 6), label(800, 12)], NO_CORNERS)
    assert parts[0][0].length == pytest.approx(500, abs=1)


def test_a_service_without_a_size_is_kept():
    [(_, found)] = split_at_labels(PIPE, [label(200, None, FIRE_SERVICE)], NO_CORNERS)
    assert (found.size, found.service) == (None, FIRE_SERVICE)


@pytest.fixture
def one_sheet(tmp_path, monkeypatch):
    """A city with one sheet that has three dots, all of them Lowry hydrants to the network."""
    city = City(None, tmp_path / "work")
    city.marks.mkdir(parents=True)
    dots = [[100.2, 50, 18, 0, 0], [300, 50, 18, 0, 0], [500, 50, 18, 0, 0]]
    found = {"version": 3, "dots": dots, "pipes": []}
    (city.marks / "1-2.json").write_text(json.dumps(found))
    np.save(city.marks / "1-2.npy", np.full((3, 140, 140), 200, np.uint8))
    monkeypatch.setattr(City, "sheets", lambda self: ["1-2"])
    monkeypatch.setattr(
        City, "positions", {"1-2": SimpleNamespace(to_ground=lambda points: points)}
    )
    lowry = np.tile([0.0, 0, 1, 0, 0], (3, 1))
    monkeypatch.setattr(water.city, "score", lambda networks, crops: lowry)
    (tmp_path / "by_hand.json").write_text('{"1-2-100-50": "not", "1-2-300-50": "P"}')
    return city


def test_the_eye_overrules_the_network(one_sheet):
    hydrants = find_hydrants(one_sheet, [])
    assert [(each.name, each.kind) for each in hydrants] == [
        ("1-2-300-50", "P"),
        ("1-2-500-50", "L"),
    ]


def test_what_was_judged_by_eye_can_be_trained_on(one_sheet):
    crops, kinds, names = gather_labels(one_sheet)
    assert crops.shape == (2, 70, 70)
    assert dict(zip(names, kinds)) == read_by_hand(one_sheet)


def test_misspelled_kinds_are_refused(one_sheet):
    (one_sheet.folder.parent / "by_hand.json").write_text('{"1-2-100-50": "Lowry"}')
    with pytest.raises(ValueError, match="1-2-100-50"):
        read_by_hand(one_sheet)
