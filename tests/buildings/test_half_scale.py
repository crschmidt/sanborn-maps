"""Sheets drawn at half the usual scale, on which everything looks twice as large."""

from types import SimpleNamespace

import cv2
import numpy as np
import rasterio
from shapely.affinity import scale
from shapely.geometry import Polygon, box

from buildings import assemble
from buildings.city import City
from buildings.crosses import find_crosses
from buildings.plan import SHRINK, Plan, load_plans, plan_city
from buildings.trace import trace_image

PAPER = (240, 232, 214)
YELLOW = (244, 214, 96)
INK = (50, 45, 42)


def everything_is_ours(patches, count):
    return np.arange(count + 1) > 0


def _drawing(lines, zoom):
    """A yellow building of 200 by 150 with some lines in it, drawn `zoom` times larger."""
    image = np.full((350 * zoom, 400 * zoom, 3), PAPER, np.uint8)
    corners = (100 * zoom, 100 * zoom), (300 * zoom, 250 * zoom)
    cv2.rectangle(image, *corners, YELLOW, -1)
    cv2.rectangle(image, *corners, INK, 4 * zoom)
    for start, end in lines:
        cv2.line(image, np.multiply(start, zoom), np.multiply(end, zoom), INK, 4 * zoom)
    return image


def test_a_wall_is_found_at_both_scales():
    wall = [((200, 100), (200, 250))]
    for zoom in (1, 2):
        parts = trace_image(_drawing(wall, zoom), everything_is_ours, crowded=True, zoom=zoom)
        assert len(parts) == 2
        drawn = box(100 * zoom, 100 * zoom, 200 * zoom, 250 * zoom)
        left = min(parts, key=lambda part: part.outline.bounds[0]).outline
        assert left.symmetric_difference(drawn).area < 0.08 * drawn.area


def test_a_small_stable_is_one_building():
    image = np.full((400, 400, 3), PAPER, np.uint8)
    cv2.rectangle(image, (140, 140), (230, 220), YELLOW, -1)
    cv2.rectangle(image, (140, 140), (230, 220), INK, 7)
    cv2.line(image, (140, 140), (230, 220), INK, 7)
    cv2.line(image, (230, 140), (140, 220), INK, 7)
    (stable,) = trace_image(image, everything_is_ours, crowded=True, zoom=2)
    drawn = box(140, 140, 230, 220)
    assert stable.outline.symmetric_difference(drawn).area < 0.25 * drawn.area


def test_a_wall_in_line_with_a_wing_is_not_part_of_an_x():
    """Like two houses in Roxbury: the lines cross, but near the end of one of them."""
    ink = np.zeros((300, 300), np.uint8)
    for start, end in [((81, 100), (180, 189)), ((165, 49), (57, 187))]:
        cv2.line(ink, start, end, 1, 3)
    walls = np.array([(165, 49), (180, 189), (57, 187), (81, 100)])
    cv2.polylines(ink, [walls], False, 1, 3)
    assert not find_crosses(ink > 0, 50).any()


def test_a_kink_counts_as_small_by_the_size_of_its_sheet(tmp_path, monkeypatch):
    notched = Polygon([(0, 0), (50, 0), (55, 7), (60, 0), (120, 0), (120, 80), (0, 80)])
    parts = [SimpleNamespace(outline=scale(notched, 2, 2, origin=(0, 0))) for _ in range(2)]
    monkeypatch.setattr(assemble, "find_zooms", lambda city, places: np.array([1, 2]))
    assert assemble._straighten_kinks(None, parts) == 1
    assert len(parts[0].outline.exterior.coords) == 8
    assert parts[1].outline.equals(box(0, 0, 240, 160))


def test_a_chunks_plan_is_a_piece_of_its_regions(tmp_path):
    picture = np.full((3, 1600, 2400), 240, np.uint8)
    picture[:, 400:640, 1600:1920] = [[[230]], [[210]], [[120]]]
    size = {"width": 2400, "height": 1600, "count": 3, "dtype": "uint8", "driver": "GTiff"}
    with rasterio.open(tmp_path / "map.tif", "w", **size) as file:
        file.write(picture)
    city = City(tmp_path, "Test", "map.tif", None, "EPSG:26986", 0, 0, 0.05, ())
    plan_city(city)
    (region,) = load_plans(city)
    piece = Plan.around_chunk(city, 0, margin=40)
    column, row = (np.subtract(piece.corner, region.corner) // SHRINK).tolist()
    height, width = piece.patches.shape
    assert width < 60 < region.patches.shape[1]
    assert (piece.patches == region.patches[row : row + height, column : column + width]).all()
    assert (piece.patches > 0).sum() == (region.patches > 0).sum()
