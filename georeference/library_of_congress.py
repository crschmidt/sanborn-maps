"""Find and download an atlas's scans from the Library of Congress."""

from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import rasterio

from .atlas import Atlas, Page

# The library also has TIFFs. They look the same and have as many pixels, but are 18 times larger.
SCAN_TYPE = "image/jp2"
DOWNLOADS_AT_ONCE = 4
ATTEMPTS = 4
TIMEOUT_SECONDS = 120

# Scans have no position on the ground yet, and rasterio warns about that for each one.
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "sanborn-maps"})
    return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)


def pages_in_record(record: dict[str, Any]) -> list[Page]:
    """The pages in a catalog record, which lists each page in several formats."""
    pages = []
    for resource in record["resources"]:
        for formats in resource["files"]:
            scan = next(file for file in formats if file.get("mimetype") == SCAN_TYPE)
            # File names look like 03849_1900-0001.jp2.
            name = PurePosixPath(scan["url"]).stem.rpartition("-")[2]
            pages.append(Page(name, scan["url"], scan["size"], scan["width"], scan["height"]))
    names = [page.name for page in pages]
    if len(set(names)) != len(names):
        raise ValueError("Two pages in the catalog record have the same name")
    return sorted(pages, key=lambda page: page.name)


def check_scan(path: Path, page: Page) -> None:
    """Raise an error unless the file is complete and has the size the catalog gives."""
    if path.stat().st_size != page.file_size:
        raise ValueError(f"{path.name} has {path.stat().st_size} bytes, not {page.file_size}")
    with rasterio.open(path) as scan:
        if (scan.width, scan.height) != (page.width, page.height):
            raise ValueError(f"{path.name} is {scan.width} by {scan.height} pixels")


def _download(page: Page, path: Path) -> None:
    unfinished = path.with_name(path.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with _open(page.url) as reply, unfinished.open("wb") as file:
                shutil.copyfileobj(reply, file)
            check_scan(unfinished, page)
        except (OSError, ValueError, rasterio.errors.RasterioError) as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code in (403, 404)
            if refused or attempt == ATTEMPTS:
                raise
            time.sleep(5 * 2**attempt)
        else:
            unfinished.rename(path)
            return


def download_atlas(atlas: Atlas) -> None:
    """Save the list of pages, then every scan that isn't here yet, for each volume."""
    for volume in atlas.volumes or [atlas]:
        if atlas.volumes:
            print(f"volume {volume.folder.name}", flush=True)
        if not volume.has_page_list():
            volume.save_pages(_find_pages(volume))
        _download_scans(volume)


def _find_pages(atlas: Atlas) -> list[Page]:
    with _open(f"{atlas.library_item}?fo=json") as reply:
        pages = pages_in_record(json.load(reply))
    skipped = atlas.skip_pages_ending
    return [page for page in pages if not (skipped and page.name.endswith(skipped))]


def _download_scans(atlas: Atlas) -> None:
    pages = atlas.read_pages()
    atlas.scans.mkdir(parents=True, exist_ok=True)
    missing = [page for page in pages if not atlas.scan(page).exists()]
    megabytes = sum(page.file_size for page in missing) / 1e6
    print(f"{len(pages)} pages, {len(missing)} to download ({megabytes:.0f} MB)", flush=True)

    def download(page: Page) -> str | None:
        try:
            _download(page, atlas.scan(page))
        except (OSError, ValueError, rasterio.errors.RasterioError) as error:
            return f"{page.name}: {error}"
        return None

    failures = []
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as workers:
        for count, failure in enumerate(workers.map(download, missing), start=1):
            if failure:
                failures.append(failure)
            if count % 10 == 0 or count == len(missing):
                print(f"{count} of {len(missing)}", flush=True)
    if failures:
        raise SystemExit("Could not download these. Run it again to retry.\n" + "\n".join(failures))
