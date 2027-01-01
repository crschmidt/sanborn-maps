"""What is special about some sheets: insets, other scales, and places pointed out by hand."""

import json

import cv2
import numpy as np
import pytest

from georeference import place, search
from georeference.atlas import Atlas, Page
from georeference.fit import fit_placements
from georeference.ground import Placement
from georeference.matches import CROSSING, JOIN, POINT, distance, matches_by_hand
from georeference.reference import Reference
from georeference.search import find_sheets
from georeference.sheets import read_sheet, usable_page

SCALE = 0.05
WIDTH, HEIGHT = 3000, 4000


@pytest.fixture
def atlas(tmp_path):
    """Sheet 1 has an inset, 1b, in its top left corner. Sheet 2 is drawn at half the scale."""
    settings = {
        "title": "Test",
        "library_item": "",
        "crs": "EPSG:26986",
        "meters_per_scan_pixel": SCALE,
        "buildings": [],
        "streets": [],
    }
    pages = [
        {"name": name, "url": f"{name}.png", "file_size": 0, "width": WIDTH, "height": HEIGHT}
        for name in ("0001", "0002")
    ]
    key_map = {"corners": [], "sheets": {"1": [0, 0], "1b": [0, 0]}}
    by_hand = {
        "not_searched": ["1", "2"],
        "points": {
            "1": [
                {"streets": ["A Street", "B Street"], "scan": [500, 2000]},
                {"ground": [10 + 400 * SCALE, 20 - 500 * SCALE], "scan": [900, 2500]},
            ]
        },
        "joins": [
            {"sheets": ["2", "1"], "scans": [[300, 500], [2700, 500]]},
            {"sheets": ["2", "1"], "scans": [[300, 1900], [2700, 3300]]},
        ],
        "insets": {"1b": [[0, 0], [1500, 0], [1500, 1200], [0, 1200]]},
        "scales": {"2": 2},
        "newer": [],
    }
    files = {"atlas": settings, "key_map": key_map, "by_hand": by_hand}
    for name, content in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    atlas = Atlas.load(tmp_path)
    atlas.save_pages([Page(**page) for page in pages])
    return atlas


@pytest.fixture
def reference():
    """A Street and B Street cross at (10, 20)."""
    streets = [("A Street", [[0, 20], [20, 20]]), ("B Street", [[10, 10], [10, 30]])]
    return Reference([], [(name, np.array(line, float)) for name, line in streets])


def test_a_sheet_that_the_key_map_lacks_is_still_placed(atlas):
    assert atlas.sheet_names() == ["1", "1b", "2"]
    assert not atlas.is_on_key_map("2")


def test_an_inset_and_its_sheet_share_a_page_but_no_ground(atlas):
    assert atlas.page("1b") == atlas.page("1")
    sheet, inset = usable_page(atlas, "1"), usable_page(atlas, "1b")
    assert inset[600, 700] and not sheet[600, 700]
    assert sheet[3000, 700] and not inset[3000, 700]
    assert not (sheet & inset).any()


def test_a_sheet_reads_the_same_from_its_saved_pictures(atlas):
    scan = np.full((HEIGHT, WIDTH, 3), (190, 215, 225), np.uint8)
    cv2.rectangle(scan, (600, 500), (900, 800), (60, 200, 240), -1)  # in the inset
    cv2.rectangle(scan, (2000, 3000), (2300, 3200), (60, 200, 240), -1)
    atlas.scans.mkdir(parents=True)
    cv2.imwrite(str(atlas.scan(atlas.page("1"))), scan)
    first = {name: read_sheet(atlas, name) for name in ("1", "1b")}
    assert first["1b"].paint[160, 190] and not first["1"].paint[160, 190]
    assert first["1"].paint[775, 540] and not first["1b"].paint[775, 540]

    atlas.scan(atlas.page("1")).unlink()
    again = read_sheet(atlas, "1")
    assert np.array_equal(again.paint, first["1"].paint)
    assert np.array_equal(again.ink, first["1"].ink)


def test_points_have_street_names_or_a_position(atlas, reference):
    crossing, point = matches_by_hand(atlas, reference)[:2]
    assert (crossing.kind, point.kind) == (CROSSING, POINT)
    assert crossing.ground == pytest.approx([10, 20])
    assert point.ground == pytest.approx([10 + 400 * SCALE, 20 - 500 * SCALE])


def test_joins_place_a_sheet_drawn_at_another_scale(atlas, reference):
    matches = matches_by_hand(atlas, reference)
    assert [match.kind for match in matches].count(JOIN) == 2
    middle = np.array([WIDTH, HEIGHT]) / 2
    start = {
        "1": Placement.from_middle(np.array([60, 20]), 0, SCALE, middle),
        "2": Placement.from_middle(np.array([200, 60]), 8, atlas.sheet_scale("2"), middle),
    }
    found = fit_placements(start, matches, atlas.relative_scales)
    assert found["2"].scale == pytest.approx(2 * SCALE, rel=0.01)
    assert max(distance(match, found) for match in matches) < 0.1


def test_a_sheet_joined_to_an_unclear_one_waits_for_it(atlas, monkeypatch, reference):
    middle = np.array([WIDTH, HEIGHT]) / 2
    there = Placement.from_middle(np.array([60, 20]), 0, SCALE, middle)

    def find(finder, name, avoid):
        assert name != "2", "sheet 2 is placed by hand, so it must not be searched for"
        finder.placed[name] = there
        return 1.3 if avoid else 1.0  # nothing is clear at the first try

    monkeypatch.setattr(search, "fit_key_map", lambda *_: {})
    monkeypatch.setattr(search._Finder, "find", find)
    monkeypatch.setattr(Atlas, "is_searched", lambda _, name: name != "2")
    found = find_sheets(atlas, reference, dict.fromkeys(["1", "2"]), {})
    joined = found["2"].to_ground(np.array([300, 500]))
    assert joined == pytest.approx(there.to_ground(np.array([2700, 500])), abs=0.01)


def test_find_places_sheets_by_hand_again(atlas, monkeypatch):
    """Their points may have changed, or those of a sheet that they are joined to."""
    anywhere = Placement.from_middle(np.zeros(2), 0, SCALE, np.zeros(2))
    place.save_placements(atlas.rough_file, {"1": anywhere, "1b": anywhere, "2": anywhere})
    kept = []

    def find_sheets(atlas, reference, sheets, placed):
        kept.extend(placed)
        return placed

    monkeypatch.setattr(place, "read_sheets", lambda atlas: dict.fromkeys(atlas.sheet_names()))
    monkeypatch.setattr(place.Reference, "load", lambda atlas: None)
    monkeypatch.setattr(place, "find_sheets", find_sheets)
    place.find_atlas(atlas, [])
    assert kept == ["1b"]


def test_a_city_lists_the_folders_of_its_volumes(tmp_path, atlas):
    folder = tmp_path / "city"
    folder.mkdir()
    settings = {"title": "City", "crs": "EPSG:26986", "volumes": [".."]}
    settings |= {"buildings": [], "streets": []}
    (folder / "atlas.json").write_text(json.dumps(settings), encoding="utf-8")
    volumes = Atlas.load(folder).volumes
    assert [volume.title for volume in volumes] == ["Test"]
    assert not atlas.volumes


def test_a_sheet_without_matches_stays_where_it_was_found():
    middle, scan_middle = np.array([230_000.0, 900_000.0]), np.array([1500, 2000])
    placements = {
        "1": Placement.from_middle(middle, 0, SCALE, scan_middle),
        "2": Placement.from_middle(middle, 0, SCALE * 1.004, scan_middle),
        "3": Placement.from_middle(middle, 0, SCALE * 1.008, scan_middle),
    }
    fitted = fit_placements(placements, [])
    for placement in fitted.values():
        assert np.hypot(*(placement.to_ground(scan_middle) - middle)) < 2
