"""Reading a city's settings."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from buildings.city import Box, City, save_json_rows
from buildings.colors import CAMBRIDGE, ColorLimits
from buildings.plan import load_plans, plan_city
from buildings.stories import SizeBonus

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


def test_only_the_named_area_is_planned(tmp_path):
    path = tmp_path / "map.tif"
    picture = np.full((3, 1600, 2400), 240, np.uint8)
    picture[:, 400:640, 320:640] = picture[:, 400:640, 1600:1920] = [[[230]], [[210]], [[120]]]
    size = {"width": 2400, "height": 1600, "count": 3, "dtype": "uint8", "driver": "GTiff"}
    with rasterio.open(path, "w", **size) as file:
        file.write(picture)
    whole = load_city(tmp_path / "whole", map="../map.tif")
    half = load_city(tmp_path / "half", map="../map.tif", area_m=[60, 0, 500, 500])
    assert half.traced_area() == Box(1200, 0, 2400, 1600)
    for city in (whole, half):
        plan_city(city)
    ((everything,),) = (plan.windows.values() for plan in load_plans(whole))
    ((window,),) = (plan.windows.values() for plan in load_plans(half))
    assert everything.left < 330 and everything.right > 1910
    assert abs(window.left - 1600) <= 16 and abs(window.right - 1920) <= 16


def test_a_building_between_two_regions_is_planned_once(tmp_path, monkeypatch):
    monkeypatch.setattr("buildings.plan.REGION_CHUNKS", 1)
    path = tmp_path / "map.tif"
    picture = np.full((3, 1600, 8000), 240, np.uint8)
    picture[:, 400:640, 3800:4400] = [[[230]], [[210]], [[120]]]  # regions meet at 4000
    size = {"width": 8000, "height": 1600, "count": 3, "dtype": "uint8", "driver": "GTiff"}
    with rasterio.open(path, "w", **size) as file:
        file.write(picture)
    city = load_city(tmp_path / "city", map="../map.tif")
    plan_city(city)
    windows = {plan.region: plan.windows for plan in load_plans(city)}
    assert windows[0] == {}
    ((chunk, window),) = windows[1].items()
    assert chunk == 1 and window.left < 3810 and window.right > 4390


def test_only_a_city_that_asks_makes_large_buildings_taller(tmp_path):
    assert load_city(tmp_path / "plain").size_bonus is None
    bonus = {"from_m2": 75, "to_m2": 800, "per_doubling_m": 0.75}
    assert load_city(tmp_path / "asks", size_bonus=bonus).size_bonus == SizeBonus(**bonus)
