"""The atlases on the site, and what each one says about itself.

An atlas is on the site if its folder under ``atlases/`` has a ``website/about.json``, like
``atlases/somerville/website``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOP = Path(__file__).resolve().parent.parent  # of the repository
ATLASES = TOP / "atlases"


@dataclass(frozen=True)
class SiteAtlas:
    """One atlas on the site. The names below are also the ones in ``about.json``."""

    texts: Path  # the folder that about.json is in
    slug: str  # its folder on the site, such as "somerville-1900"
    city: str
    state: str
    year: str
    summary: str
    map: str = ""  # the georeference folder, starting from the city's folder
    buildings: str = ""  # the buildings folder. Leave it out if there is no 3D model.
    closeup: dict[str, Any] = field(default_factory=dict)  # a small part to show at full size
    example: dict[str, Any] = field(default_factory=dict)  # a place for the GDAL example
    start: dict[str, float] = field(default_factory=dict)  # where the map page opens
    elsewhere: dict[str, str] = field(default_factory=dict)  # its pages, if on another site

    @classmethod
    def load(cls, city_folder: Path) -> SiteAtlas:
        texts = city_folder / "website"
        return cls(texts=texts, **json.loads((texts / "about.json").read_text(encoding="utf-8")))

    @property
    def title(self) -> str:
        return f"{self.city}, {self.state}, {self.year}"

    @property
    def map_folder(self) -> Path:
        return self.texts.parent / self.map

    @property
    def buildings_folder(self) -> Path | None:
        return self.texts.parent / self.buildings if self.buildings else None

    def text(self, name: str) -> str:
        """A piece of HTML that is only about this atlas."""
        return (self.texts / name).read_text(encoding="utf-8")


def all_atlases(top: Path = ATLASES) -> list[SiteAtlas]:
    """Every atlas on the site, by city and then by year."""
    folders = [path.parent.parent for path in top.glob("*/website/about.json")]
    atlases = [SiteAtlas.load(folder) for folder in folders]
    slugs = [atlas.slug for atlas in atlases]
    if len(set(slugs)) < len(slugs):
        raise SystemExit(f"two atlases have the same slug: {sorted(slugs)}")
    return sorted(atlases, key=lambda atlas: (atlas.city, atlas.year))
