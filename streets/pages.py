"""Read many sheets and keep what was read, so that an interrupted run can go on."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import rasterio

from georeference.atlas import Atlas
from georeference.place import read_placements

from .lettering import FEET, read_page

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)


def read_volume(city: Path, volume: str) -> None:
    """Read every sheet of a volume. Pages that were already read are skipped."""
    folder = city / "streets" / "work" / "lettering"
    folder.mkdir(parents=True, exist_ok=True)
    atlas = Atlas.load(city / "volumes" / volume)
    for sheet, placement in read_placements(atlas.placements_file).items():
        page = atlas.page(sheet)
        file = folder / f"{volume}-{page.name}.json"
        if file.exists():
            continue
        found = read_page(atlas.scan(page), placement.scale / FEET)
        unfinished = file.with_suffix(".part")
        unfinished.write_text(json.dumps(found))
        unfinished.replace(file)
        print(f"{volume}-{sheet}", len(found["text"]), len(found["widths"]), flush=True)
