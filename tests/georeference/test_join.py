"""Joining sheets: even paper, and seams that don't cut or lose buildings."""

import cv2
import numpy as np
import pytest
import rasterio

from georeference import join, seams
from georeference.atlas import Atlas
from georeference.bend import Bend
from georeference.ground import Placement
from georeference.seams import LaidSheet, choose_sheets, hide_below, lost_paint
from georeference.sheets import find_paint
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


def test_a_sheet_that_is_mostly_painted_keeps_its_paint():
    paper, pink = (205, 195, 180), (215, 165, 170)
    scan = np.full((2400, 2000, 3), paper, np.uint8)
    scan[300:2100, 300:1700] = pink
    lab = cv2.cvtColor(np.full((1, 1, 3), paper, np.uint8), cv2.COLOR_RGB2LAB)[0, 0]
    usual = tuple(float(value) for value in lab[1:])
    evened = even_out(scan, usual).astype(int)
    assert np.abs(evened[220:290, 250:-250] - PAPER).max() <= 5
    assert evened[1200, 1000, 0] - evened[1200, 1000, 1] > 40  # still pink
    paint = find_paint(scan, paper_color=usual)
    assert paint[1200, 1000] == 255 and paint[100, 100] == 0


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
    positions = Bend(places, []).positions()
    sources = [join.Source(atlas, name, position) for name, position in positions.items()]
    join._draw_map(atlas, sources, areas, grid)
    assert not (atlas.work / "tiles").exists()
    assert atlas.map_file.read_bytes()[:4] == b"II*\0"  # an ordinary TIFF, for the web pages
    with rasterio.open(atlas.map_file) as file:
        assert file.transform[2] == 1000 and file.transform[5] == 2000
        assert (file.width, file.height) == (2000, 1000)
        picture = np.moveaxis(file.read(), 0, 2).astype(int)
    assert np.abs(picture[:150] - 255).max() < 8
    assert np.abs(picture[300:900, 100:900] - colors["1"]).max() < 8
    assert np.abs(picture[300:900, 1100:1900] - colors["2"]).max() < 8


def test_only_tiles_that_changed_are_drawn_again(tmp_path, monkeypatch):
    atlas = Atlas(tmp_path, "Test", "", "EPSG:26986", 0.05, (), (), None, None)
    atlas.work.mkdir()
    read = []

    def scan(_, name, __):
        read.append(name)
        return np.full((9000, 9000, 3), (250, 200, 200), np.uint8)

    monkeypatch.setattr(join, "_prepare_scan", scan)
    side = 4096 * join.PIXEL
    areas = np.ones((100, 2000), np.uint8)
    areas[:, 1000:] = 2

    def draw(move=0.0, west=10 * side, areas=areas):
        """Two sheets, far enough apart to be on different tiles, and the second one can move."""
        read.clear()
        grid = join.Grid(west, 2000, join.AREA_PIXEL, areas.shape[1], 100)
        middles = {"1": 10 * side + 250, "2": 10 * side + 750 + move}
        places = {
            name: Placement.from_middle(np.array([east, 1975]), 0, 0.06, np.array([4500, 4500]))
            for name, east in middles.items()
        }
        positions = Bend(places, []).positions()
        sources = [join.Source(atlas, name, position) for name, position in positions.items()]
        join._draw_map(atlas, sources, areas, grid, keep=True)
        return sorted(set(read))

    assert draw() == ["1", "2"]
    first = atlas.map_file.read_bytes()
    assert draw() == []
    assert atlas.map_file.read_bytes() == first
    assert draw(move=0.01) == []  # much less than a pixel
    assert draw(move=0.01, west=10 * side - 50, areas=np.pad(areas, ((0, 0), (100, 0)))) == []
    assert "2" in draw(move=1)
    (atlas.work / "tiles").joinpath("10_10.npz").unlink()  # as when it stops halfway
    assert draw(move=1) == ["1"]


def test_volumes_are_laid_side_by_side(tmp_path, monkeypatch):
    """Each volume keeps its own sheets, and a building at the border comes whole from one."""
    first, second = (
        Atlas(tmp_path / name, name, "", "EPSG:26986", 0.05, (), (), None, None)
        for name in ("1", "2")
    )
    city = Atlas(tmp_path, "City", "", "EPSG:26986", 0, (), (), None, None, volumes=(first, second))
    # Both volumes have a sheet 1. The second volume's grid starts 100 pixels farther east.
    sheets = {"1": laid(0, 200, (40, 120, 30)), "2": laid(0, 200, (120, 50, 30))}

    def mosaic(volume):
        name = volume.folder.name
        west = 1000 + (0 if name == "1" else 100 * join.AREA_PIXEL)
        grid = join.Grid(west, 2000, join.AREA_PIXEL, 200, HEIGHT)
        areas = choose_sheets([sheets[name]], (HEIGHT, 200))
        picture = seams.combine_sheets(areas, [sheets[name]])
        return join.Mosaic({"1": join.Source(volume, "1", None)}, areas, grid, picture)

    whole = {"1": Placement(np.array([[1, 0, 1000], [0, -1, 2000]]))}
    whole["2"] = Placement(np.array([[1, 0, 1050], [0, -1, 2000]]))
    monkeypatch.setattr(
        join, "read_bend", lambda volume: Bend({"1": whole[volume.folder.name]}, [])
    )
    corners = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    monkeypatch.setattr(join, "usable_page", lambda *_: None)
    monkeypatch.setattr(join, "usable_corners", lambda _: corners)
    monkeypatch.setattr(join, "_choose_from_sheets", mosaic)

    sources, areas, grid, _ = join._choose_from_volumes(city)
    assert list(sources) == ["1-1", "2-1"]
    margin = round((1000 - grid.west) / grid.pixel)
    areas = areas[margin : margin + HEIGHT, margin : margin + WIDTH]
    assert (areas[:, :95] == 1).all() and (areas[:, 205:] == 2).all()
    assert (areas[40:70, 120:150] == 1).all()
    assert (areas[120:150, 150:180] == 2).all()
