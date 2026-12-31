"""Reading a city's settings."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from buildings.city import City, save_json_rows
from buildings.colors import CAMBRIDGE, ColorLimits

SETTINGS = {
    "name": "Testville, 1900",
    "map": "../map/work/map.tif",
    "crs": "EPSG:26986",
    "origin_x": 0,
    "origin_y": 0,
    "pixel_m": 0.05,
    "places": [],
}


def load_city(folder, **more):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(SETTINGS | more))
    return City.load(folder)


def test_a_map_on_this_computer_is_found_from_the_citys_folder(tmp_path):
    city = load_city(tmp_path / "buildings")
    with pytest.raises(SystemExit, match="there is no map"):
        city.download_map()

    joined = tmp_path / "map" / "work" / "map.tif"
    joined.parent.mkdir(parents=True)
    joined.touch()
    city.download_map()
    assert city.map_path.samefile(joined)


def test_a_map_with_an_address_is_kept_in_the_work_folder(tmp_path):
    city = load_city(tmp_path / "buildings", map="https://example.com/map.tif", sha256="0")
    assert city.map_path == city.work / "map.tif"


def test_a_city_changes_only_the_color_limits_it_names(tmp_path):
    assert load_city(tmp_path / "plain").colors == CAMBRIDGE
    pale = load_city(tmp_path / "pale", colors={"min_pink": 28}).colors
    assert pale == ColorLimits(min_pink=28)


def test_the_first_correction_makes_the_data_folder(tmp_path):
    path = tmp_path / "data" / "stories_by_eye.json"
    save_json_rows([{"x": 1, "stories": "2½"}], path)
    assert json.loads(path.read_text()) == [{"x": 1, "stories": "2½"}]


def test_a_wrong_corner_is_noticed(tmp_path):
    city = load_city(tmp_path / "buildings", origin_x=500, origin_y=900)
    city.map_path.parent.mkdir(parents=True)
    size = dict(width=2, height=2, count=1, dtype="uint8")
    for north, is_right in ((900, True), (900.5, False)):
        corner = from_origin(500, north, city.pixel_m, city.pixel_m)
        with rasterio.open(city.map_path, "w", driver="GTiff", transform=corner, **size) as file:
            file.write(np.zeros((1, 2, 2), np.uint8))
        if is_right:
            city.check_corner()
        else:
            with pytest.raises(SystemExit, match="top left corner"):
                city.check_corner()
