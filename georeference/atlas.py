"""An atlas: the folder it is kept in, and the scanned pages that the library lists for it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Page:
    """One scanned page. The name is the library's, such as ``0001`` for sheet 1."""

    name: str
    url: str
    file_size: int
    width: int
    height: int


@dataclass(frozen=True)
class Source:
    """A file of today's buildings, streets or parcels."""

    url: str
    sha256: str


@dataclass(frozen=True)
class CornerPoint:
    """A street corner seen on a scan. ``streets`` are today's names.

    Where the corner is gone, ``ground`` says where it was instead.
    """

    scan: tuple[float, float]
    streets: tuple[str, str] | None = None
    ground: tuple[float, float] | None = None


@dataclass(frozen=True)
class BuildingPoint:
    """A point on a building that still stands, such as a corner, on a scan and on the ground."""

    scan: tuple[float, float]
    ground: tuple[float, float]


@dataclass(frozen=True)
class Join:
    """One thing that two sheets both show, seen on each scan."""

    sheets: tuple[str, str]
    scans: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class Atlas:
    """One atlas's folder.

    Three files are written by hand:

    - ``atlas.json`` says which library item to use, and what to match it to.
    - ``key_map.json`` has positions read by eye from the atlas's key map.
    - ``by_hand.json`` has the other things that had to be pointed out by eye.

    The commands write the rest, in ``generated``:

    - ``pages.json`` lists the scans. The ``download`` command writes it.
    - ``rough.json`` says about where each sheet goes. The ``find`` command writes it.
    - ``placements.json`` and ``matches.csv`` say exactly where. The ``fit`` command writes them.
    - ``sheets.geojson`` outlines each sheet's part of the joined map. The ``join`` command
      writes it, and the map itself, ``work/map.tif``.
    """

    folder: Path
    title: str
    library_item: str
    crs: str
    scale: float  # about how many meters a scan pixel covers
    buildings: tuple[Source, ...]
    streets: tuple[Source, ...]
    parcels: Source | None
    compare_with: str | None  # a finished map, used only to check the results

    @classmethod
    def load(cls, folder: str) -> Atlas:
        path = Path(folder)
        settings = _read_json(path / "atlas.json")
        return cls(
            folder=path,
            title=settings["title"],
            library_item=settings["library_item"],
            crs=settings["crs"],
            scale=settings["meters_per_scan_pixel"],
            buildings=tuple(Source(**source) for source in settings["buildings"]),
            streets=tuple(Source(**source) for source in settings["streets"]),
            parcels=Source(**settings["parcels"]) if "parcels" in settings else None,
            compare_with=settings.get("compare_with"),
        )

    @property
    def work(self) -> Path:
        """Downloads and pictures. Git ignores ``work`` folders."""
        return self.folder / "work"

    @property
    def generated(self) -> Path:
        """Results that are small enough to keep in Git. The commands can write them all again."""
        return self.folder / "generated"

    @property
    def scans(self) -> Path:
        return self.work / "scans"

    @property
    def rough_file(self) -> Path:
        return self.generated / "rough.json"

    @property
    def placements_file(self) -> Path:
        return self.generated / "placements.json"

    @property
    def matches_file(self) -> Path:
        return self.generated / "matches.csv"

    @property
    def outlines_file(self) -> Path:
        return self.generated / "sheets.geojson"

    @property
    def map_file(self) -> Path:
        return self.work / "map.tif"

    # Pages

    @property
    def _page_list(self) -> Path:
        return self.generated / "pages.json"

    def has_page_list(self) -> bool:
        return self._page_list.exists()

    def read_pages(self) -> list[Page]:
        return [Page(**page) for page in _read_json(self._page_list)]

    def save_pages(self, pages: list[Page]) -> None:
        text = json.dumps([asdict(page) for page in pages], indent=1)
        self.generated.mkdir(exist_ok=True)
        self._page_list.write_text(text + "\n", encoding="utf-8")

    def scan(self, page: Page) -> Path:
        return self.scans / f"{page.name}{Path(page.url).suffix}"

    def page(self, sheet: str) -> Page:
        """The page that shows a sheet. Sheet 53 is on page 0053, and so is an inset 53b."""
        return self._pages[sheet.rstrip("bcdefg").zfill(4)]

    @cached_property
    def _pages(self) -> dict[str, Page]:
        return {page.name: page for page in self.read_pages()}

    # Positions read by eye

    @cached_property
    def _key_map(self) -> dict[str, Any]:
        return _read_json(self.folder / "key_map.json")

    @cached_property
    def _by_hand(self) -> dict[str, Any]:
        return _read_json(self.folder / "by_hand.json")

    def sheet_names(self) -> list[str]:
        """The sheets to place. Later additions to an atlas may be missing from its key map."""
        return list(dict.fromkeys([*self._key_map["sheets"], *self._by_hand["corners"]]))

    def is_by_hand(self, sheet: str) -> bool:
        """Whether a sheet has corners of its own, and so isn't searched for."""
        return sheet in self._by_hand["corners"]

    def is_on_key_map(self, sheet: str) -> bool:
        return sheet in self._key_map["sheets"]

    @property
    def key_map_page(self) -> str:
        """The name of the page that the key map is on."""
        return self._key_map["page"]

    def key_map_position(self, sheet: str) -> np.ndarray:
        """The middle of a sheet's colored area on the key map, in scan pixels."""
        return np.array(self._key_map["sheets"][sheet], float)

    def key_map_corners(self) -> list[CornerPoint]:
        return _corner_points(self._key_map["corners"])

    def sheet_corners(self, sheet: str) -> list[CornerPoint]:
        """Street corners pointed out on a sheet that can't be placed without them."""
        return _corner_points(self._by_hand["corners"].get(sheet, []))

    def sheet_buildings(self, sheet: str) -> list[BuildingPoint]:
        """Buildings pointed out on a sheet with too few left for the search to match."""
        return [
            BuildingPoint(tuple(point["scan"]), tuple(point["ground"]))
            for point in self._by_hand["buildings"].get(sheet, [])
        ]

    def joins(self) -> list[Join]:
        """Places pointed out on two sheets, where today's streets can't place them."""
        return [
            Join(tuple(join["sheets"]), tuple(tuple(scan) for scan in join["scans"]))
            for join in self._by_hand["joins"]
        ]

    def inset(self, sheet: str) -> np.ndarray | None:
        """The part of the page that an inset takes up, as a polygon in scan pixels."""
        area = self._by_hand["insets"].get(sheet)
        return None if area is None else np.array(area, float)

    def insets_on(self, sheet: str) -> list[np.ndarray]:
        """The insets on a sheet's page, which show some other ground."""
        return [
            np.array(area, float)
            for name, area in self._by_hand["insets"].items()
            if name != sheet and self.page(name) == self.page(sheet)
        ]

    @property
    def newer_sheets(self) -> list[tuple[str, str]]:
        """Pairs of sheets where the first is a later drawing of ground that the second shows."""
        return [(newer, older) for newer, older in self._by_hand["newer"]]

    @property
    def relative_scales(self) -> dict[str, float]:
        """The sheets drawn at another scale. 2 means that a pixel covers twice as many meters."""
        return self._by_hand["scales"]

    def sheet_scale(self, sheet: str) -> float:
        """About how many meters a scan pixel covers on one sheet."""
        return self.scale * self.relative_scales.get(sheet, 1)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _corner_points(corners: list[dict[str, Any]]) -> list[CornerPoint]:
    return [
        CornerPoint(**{key: tuple(value) for key, value in corner.items()}) for corner in corners
    ]
