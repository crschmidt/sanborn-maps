"""Building the public site."""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from georeference.atlas import Atlas
from georeference.outlines import read_outlines
from website import build, map_file
from website.atlases import TOP, SiteAtlas, all_atlases

WEST, NORTH = 233000, 904000


@pytest.fixture
def joined_map(tmp_path):
    """A small map in Somerville, all white except for a black left half."""
    path = tmp_path / "map.tif"
    picture = np.full((3, 1200, 2400), 255, np.uint8)
    picture[:, :, :1200] = 0
    size = dict(count=3, dtype="uint8", height=1200, width=2400)
    place = dict(crs="EPSG:26986", transform=from_origin(WEST, NORTH, 0.05, 0.05))
    with rasterio.open(path, "w", driver="COG", compress="webp", quality=65, **size, **place) as f:
        f.write(picture)
    return path


def test_the_facts_come_from_the_map(joined_map):
    facts = map_file.describe_map(joined_map)
    assert (facts["width"], facts["height"], facts["quality"]) == (2400, 1200, 65)
    assert facts["crs_name"] == "NAD83 / Massachusetts Mainland"
    assert facts["bounds"] == {"west": WEST, "south": 903940, "east": 233120, "north": NORTH}


def test_a_closeup_has_its_place_in_the_middle(joined_map, tmp_path):
    longitude, latitude = rasterio.warp.transform(
        "EPSG:26986", "EPSG:4326", [WEST + 60], [NORTH - 30]
    )
    place = {"longitude": longitude[0], "latitude": latitude[0]}
    picture = tmp_path / "closeup.jpg"
    assert map_file.draw_closeup(joined_map, place, picture) == (1200, 600)
    with rasterio.open(picture) as file:
        row = file.read(1)[300]
    assert row[:590].max() < 20 and row[610:].min() > 235


def test_every_atlas_has_its_texts():
    for atlas in all_atlases():
        assert re.fullmatch(r"[a-z0-9-]+", atlas.slug)
        needed = ["overview.jpg"] if atlas.elsewhere else ["fit.html", "source.html"]
        needed += ["model.html", "model.jpg"] if atlas.buildings else []
        for name in needed:
            assert (atlas.texts / name).exists(), f"{atlas.slug} needs {name}"


def test_an_atlas_opens_on_its_map():
    """``start`` is for maps with gaps, so it has to be on one of the sheets."""
    for atlas in all_atlases():
        if not atlas.start:
            continue
        source = Atlas.load(atlas.map_folder)
        start = Point(map_file.to_ground(source.crs, atlas.start))
        outlines = read_outlines(source.outlines_file, source.crs)
        assert any(outline.contains(start) for outline in outlines.values()), atlas.slug


def test_two_atlases_cannot_share_a_slug(tmp_path):
    for city in ("one", "two"):
        folder = tmp_path / city / "website"
        folder.mkdir(parents=True)
        about = dict(slug="same", city=city, state="Ohio", year="1900", summary="")
        (folder / "about.json").write_text(json.dumps(about))
    with pytest.raises(SystemExit, match="same slug"):
        all_atlases(tmp_path)


def test_the_home_page_leaves_out_what_is_not_built(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "SITE", tmp_path)
    atlas = SiteAtlas(Path("x/website"), "x-1900", "X & Y", "Ohio", "1900", "All of it.", "map")
    assert build._card(atlas) == ""

    folder = tmp_path / atlas.slug
    folder.mkdir()
    (folder / "file.json").write_text('{"bytes": 193618030}')
    card = build._card(atlas)
    assert "X &amp; Y" in card and "194 MB" in card and "/x-1900/map/" in card
    assert "3D" not in card
    (folder / "3d").mkdir()
    assert "/x-1900/3d/" in build._card(replace(atlas, buildings="buildings"))


@pytest.mark.parametrize(
    ("template", "scripts"),
    [
        ("map.html", ["georeference/web/viewer.js"]),
        ("model.html", ["cambridge/web/js/app.js", "cambridge/web/js/layout.js"]),
    ],
)
def test_the_pages_have_what_their_scripts_look_for(template, scripts):
    page = (TOP / "website" / "templates" / template).read_text()
    for script in scripts:
        text = (TOP / script).read_text()
        names = set(re.findall(r'(?:byId|getElementById)\("([\w-]+)"\)', text))
        assert names, script
        assert names <= set(re.findall(r'id="([\w-]+)"', page))
