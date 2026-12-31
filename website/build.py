"""Writes the site: a list of the atlases, and three pages for each of them.

    /                       every atlas
    /somerville-1900/       about the map, how good it is, and how to use it elsewhere
    /somerville-1900/map/   the map, with its sheets and today's buildings and parcels outlined
    /somerville-1900/3d/    the 3D model beside the map
    /app/                   the pages' scripts and styles, in the same folders as in this repository
    /files/                 the maps themselves

The pages go to ``website/work/site`` and the maps to ``website/work/files``. The maps are large and
rarely change, so they are uploaded separately. Neither folder is kept in git.
"""

from __future__ import annotations

import json
import os
import shutil
from html import escape
from pathlib import Path
from string import Template

from georeference.atlas import Atlas
from georeference.view import write_page_data

from .atlases import TOP, SiteAtlas, all_atlases
from .map_file import CLOSEUP_SHAPE, describe_map, draw_closeup, draw_overview, to_ground

ADDRESS = "https://sanborn-maps.crschmidt.net"
REPOSITORY = "https://github.com/crschmidt/sanborn-maps"
HERE = Path(__file__).resolve().parent
SITE, FILES = HERE / "work" / "site", HERE / "work" / "files"
APP_FOLDERS = "cambridge/web/js", "georeference/web", "website/static"
APP_FILES = "cambridge/web/cog.mjs", "cambridge/web/style.css"
EXAMPLE_REACH = 100  # meters from the middle of the GDAL example to its edges


def build_site(wanted: list[str]) -> None:
    """Build the pages of the wanted atlases, or of all of them, and the page that lists them."""
    atlases = all_atlases()
    here = {atlas.slug: atlas for atlas in atlases if not atlas.elsewhere}
    if unknown := set(wanted) - set(here):
        raise SystemExit(
            f"no such atlas: {', '.join(sorted(unknown))}. There are {', '.join(here)}"
        )
    SITE.mkdir(parents=True, exist_ok=True)
    FILES.mkdir(parents=True, exist_ok=True)
    _copy_app()
    for slug in wanted or here:
        build_atlas(here[slug])
    _remove_old_folders({"app", *(atlas.slug for atlas in atlases)})
    _write_home(atlases)
    print(f"the pages are in {SITE}\nthe maps are in {FILES}")


def build_atlas(atlas: SiteAtlas) -> None:
    """Write one atlas's pages beside the live ones, and swap them in once they are all done."""
    print(f"building {atlas.slug}")
    folder, unfinished = SITE / atlas.slug, SITE / f"{atlas.slug}.unfinished"
    shutil.rmtree(unfinished, ignore_errors=True)
    unfinished.mkdir()

    source = Atlas.load(atlas.map_folder)
    if not source.map_file.exists():
        raise SystemExit(f"there is no {source.map_file} yet: run the join command first")
    name = f"{atlas.slug}.tif"
    _link(source.map_file, FILES / name)
    file = {"address": f"{ADDRESS}/files/{name}", **describe_map(source.map_file)}
    _write_json(unfinished / "file.json", file, indent=1)
    # The end of the address changes with the map, so that browsers don't mix it with an old copy.
    map_address = f"/files/{name}?v={file['sha256'][:8]}"

    _write_overview(atlas, source, file, unfinished)
    _write_map_page(atlas, source, map_address, unfinished / "map")
    if atlas.buildings_folder:
        _write_model_page(atlas, map_address, unfinished / "3d")

    shutil.rmtree(folder, ignore_errors=True)
    unfinished.rename(folder)


# ---- The pages of one atlas ----


def _write_overview(atlas: SiteAtlas, source: Atlas, file: dict, folder: Path) -> None:
    overview_width, overview_height = draw_overview(source.map_file, folder / "overview.jpg")
    closeup_width, closeup_height = draw_closeup(
        source.map_file, atlas.closeup, folder / "closeup.jpg"
    )
    east, north = (round(value) for value in to_ground(file["crs"], atlas.example))
    model = model_button = ""
    if atlas.buildings_folder:
        shutil.copyfile(atlas.texts / "model.jpg", folder / "model.jpg")
        model_button = '<a class="get" href="3d/">Open in 3D</a>'
        outlines = (atlas.buildings_folder / "buildings.geojson").relative_to(TOP)
        model = _fill(
            "overview_model.html", city=atlas.city, outlines=f"{REPOSITORY}/blob/main/{outlines}"
        )
    bounds = {side: f"{value:,.10g}" for side, value in file["bounds"].items()}
    page = _fill(
        "overview.html",
        **_basics(atlas),
        **bounds,
        summary=escape(atlas.summary),
        address=file["address"],
        file_name=f"{atlas.slug}.tif",
        megabytes=_megabytes(file),
        bytes=f"{file['bytes']:,}",
        sha256=file["sha256"],
        pixels=f"{file['width']:,} × {file['height']:,}",
        pixel_cm=f"{file['pixel_m'] * 100:g}",
        tile=file["tile"],
        smaller_copies=file["smaller_copies"],
        quality=file["quality"],
        crs=file["crs"],
        crs_name=escape(file["crs_name"]),
        overview_width=overview_width,
        overview_height=overview_height,
        closeup_width=closeup_width,
        closeup_height=closeup_height,
        closeup_meters=f"{CLOSEUP_SHAPE[1] * file['pixel_m']:g}",
        closeup_alt=escape(atlas.closeup["alt"]),
        example_name=escape(atlas.example["name"]),
        example_file=atlas.example["name"].lower().replace(" ", "-"),
        example_meters=2 * EXAMPLE_REACH,
        example_box=f"{east - EXAMPLE_REACH} {north + EXAMPLE_REACH}"
        f" {east + EXAMPLE_REACH} {north - EXAMPLE_REACH}",
        sheets=f"{REPOSITORY}/blob/main/{source.outlines_file.resolve().relative_to(TOP)}",
        notes=f"{REPOSITORY}/tree/main/{atlas.map_folder.relative_to(TOP)}",
        model=model,
        model_button=model_button,
        fit=atlas.text("fit.html"),
        source=atlas.text("source.html"),
    )
    (folder / "index.html").write_text(page, encoding="utf-8")


def _write_map_page(atlas: SiteAtlas, source: Atlas, map_address: str, folder: Path) -> None:
    title = f"{atlas.title}: the map with its outlines"
    start = to_ground(source.crs, atlas.start) if atlas.start else None
    write_page_data(source, folder, map_address, title, start)
    model_link = '<a href="../3d/">3D</a>' if atlas.buildings_folder else ""
    page = _fill("map.html", **_basics(atlas), model_link=model_link)
    (folder / "index.html").write_text(page, encoding="utf-8")


def _write_model_page(atlas: SiteAtlas, map_address: str, folder: Path) -> None:
    folder.mkdir()
    made = atlas.buildings_folder / "web"
    meta = json.loads((made / "meta.json").read_text())
    _write_json(folder / "meta.json", meta | {"map": map_address})
    shutil.copyfile(made / "parts.json", folder / "parts.json")
    outlines = (atlas.buildings_folder / "buildings.geojson").relative_to(TOP)
    page = _fill(
        "model.html",
        **_basics(atlas),
        about_the_model=atlas.text("model.html"),
        outlines=f"{REPOSITORY}/blob/main/{outlines}",
    )
    (folder / "index.html").write_text(page, encoding="utf-8")


# ---- The rest of the site ----


def _write_home(atlases: list[SiteAtlas]) -> None:
    cards = "\n".join(card for atlas in atlases if (card := _card(atlas)))
    page = _fill("home.html", site=ADDRESS, repository=REPOSITORY, cards=cards)
    (SITE / "index.html").write_text(page, encoding="utf-8")


def _card(atlas: SiteAtlas) -> str:
    """One atlas on the home page, or nothing if its pages haven't been built yet."""
    folder = SITE / atlas.slug
    if atlas.elsewhere:
        folder.mkdir(exist_ok=True)
        shutil.copyfile(atlas.texts / "overview.jpg", folder / "overview.jpg")
        pages, size = atlas.elsewhere, atlas.elsewhere.get("size", "")
    elif (folder / "file.json").exists():
        pages = {"overview": f"/{atlas.slug}/", "map": f"/{atlas.slug}/map/"}
        if (folder / "3d").exists():
            pages["model"] = f"/{atlas.slug}/3d/"
        size = f"{_megabytes(json.loads((folder / 'file.json').read_text()))} MB"
    else:
        print(f"{atlas.slug} isn't built, so the home page leaves it out")
        return ""
    names = {"overview": f"About and download ({size})", "map": "Map with outlines", "model": "3D"}
    links = [f'<a href="{pages[key]}">{name}</a>' for key, name in names.items() if key in pages]
    return _fill(
        "home_card.html",
        **_basics(atlas),
        overview=pages["overview"],
        summary=escape(atlas.summary),
        links=" · ".join(links),
    )


def _copy_app() -> None:
    """Copy the scripts and styles. They keep their folders, since they find each other by them."""
    app = SITE / "app"
    shutil.rmtree(app, ignore_errors=True)
    for name in APP_FOLDERS:
        shutil.copytree(TOP / name, app / name, ignore=shutil.ignore_patterns("*.html", ".*"))
    for name in APP_FILES:
        shutil.copyfile(TOP / name, app / name)


def _remove_old_folders(wanted: set[str]) -> None:
    for path in SITE.iterdir():
        if path.is_dir() and path.name not in wanted:
            shutil.rmtree(path)


# ---- Helpers ----


def _basics(atlas: SiteAtlas) -> dict[str, str]:
    """The values that most templates use."""
    return {
        "site": ADDRESS,
        "repository": REPOSITORY,
        "slug": atlas.slug,
        "city": escape(atlas.city),
        "state": escape(atlas.state),
        "year": atlas.year,
    }


def _fill(template: str, **values) -> str:
    """Put values in a template's ``$names``. It is an error if one has no value."""
    text = (HERE / "templates" / template).read_text(encoding="utf-8")
    return Template(text).substitute(values)


def _megabytes(file: dict) -> int:
    return round(file["bytes"] / 1e6)


def _write_json(path: Path, value, indent: int | None = None) -> None:
    path.write_text(json.dumps(value, indent=indent) + "\n", encoding="utf-8")


def _link(file: Path, place: Path) -> None:
    """Put a file in a second place without using more disk space, if the disk allows it."""
    place.unlink(missing_ok=True)
    try:
        os.link(file, place)
    except OSError:
        shutil.copy2(file, place)
