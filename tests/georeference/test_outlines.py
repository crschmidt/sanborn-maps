"""The outlines of the sheets on the joined map."""

import json

import numpy as np
from rasterio.transform import from_origin

from georeference.ground import Placement
from georeference.outlines import outline_sheets, read_outlines, save_outlines

CRS = "EPSG:26986"  # Massachusetts, in meters
WEST, NORTH = 233000, 903000


def test_outlines_are_saved_as_geojson(tmp_path):
    areas = np.zeros((200, 200), np.uint8)
    areas[20:180, 20:100] = 1
    areas[20:180, 100:180] = 2
    areas[50, 50] = 2  # too small to outline
    corner = from_origin(WEST, NORTH, 0.5, 0.5)
    outlines = outline_sheets(areas, ["7", "69b", "70"], corner)
    assert list(outlines) == ["7", "69b"]  # nothing on the map is from sheet 70
    assert outlines["69b"].bounds == (WEST + 50, NORTH - 90, WEST + 90, NORTH - 10)

    path = tmp_path / "sheets.geojson"
    middle = np.zeros(2)
    placements = {
        "7": Placement.from_middle(middle, -12.34, 0.05012, middle),
        "69b": Placement.from_middle(middle, 0, 0.1, middle),
    }
    save_outlines(path, outlines, placements, CRS)
    first = json.loads(path.read_text())["features"][0]
    assert first["properties"] == {"sheet": "7", "turn": -12.3, "scale": 0.0501}
    longitude, latitude = first["geometry"]["coordinates"][0][0][0]
    assert -71.2 < longitude < -71 and 42.3 < latitude < 42.5

    again = read_outlines(path, CRS)
    assert again["69b"].symmetric_difference(outlines["69b"]).area < 5


def test_neighbors_share_the_line_between_them():
    row, column = np.mgrid[0:300, 0:300]
    areas = np.where(column > 100 + row / 3, 2, 1).astype(np.uint8)  # a slanted seam, in steps
    outlines = outline_sheets(areas, ["1", "2"], from_origin(WEST, NORTH, 0.5, 0.5))
    assert outlines["1"].intersection(outlines["2"]).area < 1e-6
    assert outlines["1"].union(outlines["2"]).area == 150 * 150
    assert len(outlines["1"].geoms[0].exterior.coords) < 20
