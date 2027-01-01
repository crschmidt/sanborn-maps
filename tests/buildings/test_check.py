"""The page for checking buildings by eye."""

import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from buildings.buildings import BuildingPart, save_buildings
from buildings.check import Checker, CheckServer, clean_answer
from buildings.city import City
from buildings.export import export_city
from buildings.materials import Material
from buildings.stories import Stories

CORNER = 230000, 900000
ALL_RIGHT = dict.fromkeys(("shape", "material", "stories", "height", "mansard"), "right")


@pytest.fixture
def city(tmp_path):
    settings = {
        "name": "Testville",
        "map": "map.tif",
        "crs": "EPSG:26986",
        "origin_x": CORNER[0],
        "origin_y": CORNER[1],
        "pixel_m": 0.05,
        "places": [],
    }
    (tmp_path / "config.json").write_text(json.dumps(settings))
    size = 2000
    profile = dict(driver="GTiff", width=size, height=size, count=3, dtype="uint8")
    profile |= dict(crs=settings["crs"], transform=from_origin(*CORNER, 0.05, 0.05))
    with rasterio.open(tmp_path / "map.tif", "w", **profile) as file:
        file.write(np.full((3, size, size), 200, np.uint8))
    city = City.load(tmp_path)
    corners = [(100, 100, 400, 400), (900, 900, 1300, 1200), (1500, 100, 1530, 130)]
    parts = [
        BuildingPart(Material.BRICK, box(*corner), (0, n), stories=Stories(3), height_m=10)
        for n, corner in enumerate(corners)
    ]
    save_buildings(city, parts)
    export_city(city)
    return city


def test_outlines_come_back_to_their_place_on_the_map(city):
    checker = Checker(city, count=10, min_area_m2=14, seed=1)
    assert sorted(checker.chosen) == [0, 1]  # the third is too small
    assert np.allclose(checker.outlines[1].bounds, (900, 900, 1300, 1200), atol=0.5)


def test_a_second_answer_replaces_the_first(city):
    checker = Checker(city, count=10, min_area_m2=14, seed=1)
    checker.save(0, ALL_RIGHT)
    checker.save(1, ALL_RIGHT)
    checker.save(0, ALL_RIGHT | {"stories": "wrong", "right_stories": "2½b"})
    rows = city.read_data("checks.json", [])
    assert len(rows) == 2
    assert rows[1]["right_stories"] == "2.5B"
    assert rows[1]["shown"]["stories"] == 3
    saved = [building["answer"] for building in checker.describe()["buildings"]]
    assert saved[0]["stories"] == "wrong"


def test_a_correction_only_counts_if_the_field_is_wrong():
    assert clean_answer(ALL_RIGHT | {"right_stories": "4"}) == ALL_RIGHT
    with pytest.raises(ValueError):
        clean_answer({"stories": "wrong", "right_stories": "tall"})


def test_the_server_gives_pictures_and_takes_only_json(city):
    checker = Checker(city, count=1, min_area_m2=14, seed=1)
    server = CheckServer(checker, port=0)
    Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    try:
        assert urlopen(f"{address}/map/0/2").read(2) == b"\xff\xd8"  # a JPEG
        for path, kind in (("answers/0", "text/plain"), ("answers/7", "application/json")):
            request = Request(f"{address}/{path}", b"{}", {"Content-Type": kind})
            with pytest.raises(HTTPError, match="404"):
                urlopen(request)
        assert city.read_data("checks.json", []) == []
        body = json.dumps(ALL_RIGHT).encode()
        urlopen(Request(f"{address}/answers/0", body, {"Content-Type": "application/json"}))
        assert len(city.read_data("checks.json", [])) == 1
    finally:
        server.shutdown()
        server.server_close()
