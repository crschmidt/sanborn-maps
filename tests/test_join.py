"""Joining sheets: even paper, and seams that don't cut or lose buildings."""

import numpy as np
import pytest
import rasterio

from georeference import join, seams
from georeference.atlas import Atlas
from georeference.bend import Bend
from georeference.ground import Placement
from georeference.seams import LaidSheet, choose_sheets, hide_below, lost_paint
from georeference.tone import PAPER, even_out

HEIGHT, WIDTH = 200, 300
YELLOW = (215, 190, 70)


def laid(left, right, *buildings):
    """A sheet that reaches from one column to another, with buildings (top, left, size)."""
    paint = np.zeros((HEIGHT, right - left), np.float32)
    for top, column, size in buildings:
        paint[top : top + size, column - left : column - left + size] = 1
    where = np.s_[0:HEIGHT, left:right]
    return LaidSheet(where, paint, np.zeros_like(paint), np.ones(paint.shape, bool))


def test_uneven_lighting_is_taken_out():
    height, width = 2400, 2000
    y, x = np.mgrid[0:height, 0:width]
    light = 1 - 0.2 * (x / width) ** 2 - 0.1 * (y / height)
    scan = np.full((height, width, 3), (205, 195, 180), np.float32)
    scan[800:1200, 700:1300] = YELLOW
    evened = even_out((scan * light[..., None]).astype(np.uint8)).astype(int)
    page = evened[250:-250, 250:-250].copy()
    page[500:1000, 400:1100] = PAPER  # the building
    assert np.abs(page - PAPER).max() <= 5
    building = evened[850:1150, 750:1250]
    assert np.ptp(building, axis=(0, 1)).max() <= 5
    assert building[..., 2].mean() < 100  # still yellow


def test_each_building_comes_whole_from_the_sheet_that_draws_it():
    first = laid(0, 200, (40, 120, 30))
    second = laid(100, 300, (120, 150, 30))
    chosen = choose_sheets([first, second], (HEIGHT, WIDTH))
    assert (chosen[40:70, 120:150] == 1).all()
    assert (chosen[120:150, 150:180] == 2).all()
    assert (chosen[:, :95] == 1).all() and (chosen[:, 205:] == 2).all()
    lost, total = lost_paint(chosen, [first, second])
    assert lost == 0 and total == pytest.approx(2 * 30 * 30 * seams.PIXEL**2)


def test_ground_that_no_sheet_reaches_stays_empty():
    chosen = choose_sheets([laid(0, 100), laid(150, 300)], (HEIGHT, WIDTH))
    assert (chosen[:, 100:150] == 0).all()
    assert (chosen[:, :100] == 1).all() and (chosen[:, 150:] == 2).all()


def test_a_newer_sheet_hides_the_older_one():
    older = laid(0, 200, (40, 120, 30))
    newer = laid(100, 300, (45, 130, 40))
    hide_below(older, newer)
    chosen = choose_sheets([older, newer], (HEIGHT, WIDTH))
    assert (chosen[:, :100] == 1).all() and (chosen[:, 100:] == 2).all()


def test_the_map_shows_each_area_from_its_sheet(tmp_path, monkeypatch):
    """Two plain scans, side by side, drawn through the whole writing step."""
    atlas = Atlas(tmp_path, "Test", "", "EPSG:26986", 0.05, (), (), None, None)
    atlas.work.mkdir()
    colors = {"1": (250, 200, 200), "2": (200, 200, 250)}
    monkeypatch.setattr(
        join, "_prepare_scan", lambda _, name, __: np.full((2000, 2000, 3), colors[name], np.uint8)
    )
    grid = join.Grid(1000, 2000, join.AREA_PIXEL, 200, 100)
    middle = np.array([1000, 1000])
    places = {
        name: Placement.from_middle(np.array([east, 1975]), 0, 0.05, middle)
        for name, east in (("1", 1025), ("2", 1075))
    }
    areas = np.ones((100, 200), np.uint8)
    areas[:, 100:] = 2
    areas[:20] = 0
    join._draw_map(atlas, Bend(places, []).positions(), areas, grid)
    assert atlas.map_file.read_bytes()[:4] == b"II*\0"  # an ordinary TIFF, for the web pages
    with rasterio.open(atlas.map_file) as file:
        assert file.transform[2] == 1000 and file.transform[5] == 2000
        assert (file.width, file.height) == (2000, 1000)
        picture = np.moveaxis(file.read(), 0, 2).astype(int)
    assert np.abs(picture[:150] - 255).max() < 8
    assert np.abs(picture[300:900, 100:900] - colors["1"]).max() < 8
    assert np.abs(picture[300:900, 1100:1900] - colors["2"]).max() < 8
