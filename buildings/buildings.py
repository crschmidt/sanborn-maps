"""The finished building parts, as `assemble` makes them and `export` writes them out."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from shapely.geometry import Polygon

from .city import City, load_pickle, save_pickle
from .materials import Material
from .stories import Stories


class Source(StrEnum):
    """Where a part's height came from."""

    NETWORK = "read"  # the neural network read a story number
    EYE = "eye"  # read by eye from an enlarged crop
    MAP_NOTE = "noted"  # a height written on the map, such as "30' to eaves"
    GUESS = "guess"  # no number found


@dataclass(frozen=True)
class Mansard:
    """A French roof, as the map marks it: ∧ for wood and △ for iron, with a 2 if it is higher."""

    frame: str  # "wood" or "iron"
    stories: int = 1  # inside the roof, 1 or 2

    def __str__(self) -> str:
        """Such as "wood" or "iron 2"."""
        return self.frame if self.stories == 1 else f"{self.frame} {self.stories}"

    @classmethod
    def parse(cls, text: str) -> Mansard:
        frame, _, stories = text.partition(" ")
        if frame not in ("wood", "iron") or stories not in ("", "2"):
            raise ValueError(f"{text!r} is not a French roof such as wood or iron 2")
        return cls(frame, int(stories or 1))


@dataclass
class BuildingPart:
    material: Material
    outline: Polygon  # in map pixels
    traced_as: tuple[int, int]  # its chunk, and its place in that chunk's list
    stories: Stories | None = None
    as_tall_as: Stories | None = None  # from a label such as 1=3, which has height but few floors
    source: Source = Source.GUESS
    confidence: float = 0.0  # the network's score for the story number, or 1 if read by eye
    group: int = 0  # parts that share walls have the same group
    height_m: float = 0.0  # ground to the top of the walls
    spire_m: float = 0.0  # ground to the tip of the spire, or 0 if there isn't one
    mansard: Mansard | None = None  # the French roof, if the map marks one

    @property
    def label(self) -> str:
        """The number of stories as the map writes it, such as "3B" or "1=3"."""
        return f"{self.stories}={self.as_tall_as}" if self.as_tall_as else str(self.stories)

    def estimate_height(self, city: City, as_tall_as: Stories | None = None) -> float:
        """Height of the walls, from `as_tall_as` if given, or else from the part's own label."""
        stories = as_tall_as or self.as_tall_as or self.stories
        ground_m2 = city.square_meters(self.outline.area)
        return stories.height_m(self.material, ground_m2, city.size_bonus)


def load_buildings(city: City) -> list[BuildingPart]:
    return load_pickle(city.work / "buildings.pkl")


def save_buildings(city: City, parts: list[BuildingPart]) -> None:
    save_pickle(parts, city.work / "buildings.pkl")
