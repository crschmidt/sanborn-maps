"""The viewer's data, and the server that sends the map piece by piece."""

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from rasterio.warp import transform
from shapely.geometry import box

from georeference import view


def test_a_ring_is_packed_as_steps_from_the_top_left_corner():
    ring = np.array([[1002, 1995], [1004, 1995], [1004, 1990.5], [1002, 1995]])
    assert view.pack_ring(ring, west=1000, north=2000) == [20, 50, 20, 0, 0, 45]


def test_shapes_that_cross_the_edge_of_the_map_are_kept():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert view._touches_map(square, (5, 5, 50, 50))
    assert not view._touches_map(square, (11, 0, 50, 50))


def test_a_piece_of_a_sheet_is_named_in_its_middle():
    piece = view.pack_piece("69b", box(1000, 1900, 1100, 2000), west=1000, north=2000)
    assert piece["name"] == "69b" and len(piece["rings"]) == 1
    assert piece["middle"] == pytest.approx([50, 50], abs=5)
    assert view.pack_piece("69b", box(0, 0, 5, 5), west=0, north=0)["middle"] is None


@pytest.fixture
def address(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "TOP", tmp_path)
    (tmp_path / "map.tif").write_bytes(bytes(range(100)))
    with ThreadingHTTPServer(("127.0.0.1", 0), view._Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/map.tif"
        server.shutdown()


@pytest.mark.parametrize(
    ("wanted", "first", "last"), [("10-19", 10, 19), ("90-500", 90, 99), ("95-", 95, 99)]
)
def test_the_server_sends_part_of_a_file(address, wanted, first, last):
    request = urllib.request.Request(address, headers={"Range": f"bytes={wanted}"})
    with urllib.request.urlopen(request) as reply:
        assert reply.status == 206
        assert reply.headers["Content-Range"] == f"bytes {first}-{last}/100"
        assert reply.read() == bytes(range(first, last + 1))


def test_the_server_sends_a_whole_file(address):
    with urllib.request.urlopen(address) as reply:
        assert reply.status == 200 and len(reply.read()) == 100


def _evaluate(fit, points):  # as in viewer/map/google.js
    across, down = ((np.array(points) - fit["middle"]) / fit["half"]).T
    terms = np.column_stack([across**i * down**j for i, j in fit["powers"]])
    return terms @ np.array(fit["factors"]).T


def test_places_on_the_page_match_a_web_map():
    west, south, east, north = 226000, 886000, 242000, 902000  # Boston, in meters
    world = view.fit_world((west, south, east, north), "EPSG:26986")
    places = np.random.default_rng(1).uniform(0, 16000, (50, 2))
    found = _evaluate(world["fromMap"], places)
    x, y = (found * 2 - 1).T * view.WORLD * [[1], [-1]]
    back = np.array(transform("EPSG:3857", "EPSG:26986", x, y)).T
    assert back == pytest.approx(places * [1, -1] + [west, north], abs=0.05)
    assert _evaluate(world["toMap"], found) == pytest.approx(places, abs=0.05)
