"""The viewer's data, and the server that sends the map piece by piece."""

import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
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
