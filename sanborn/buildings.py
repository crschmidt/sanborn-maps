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


@dataclass
class BuildingPart:
    material: Material
    outline: Polygon  # in map pixels
    traced_as: tuple[int, int]  # its chunk, and its place in that chunk's list
    stories: Stories | None = None
    source: Source = Source.GUESS
    confidence: float = 0.0  # the network's score for the story number, or 1 if read by eye
    group: int = 0  # parts that share walls have the same group
    height_m: float = 0.0  # ground to the top of the walls
    spire_m: float = 0.0  # ground to the tip of the spire, or 0 if there isn't one


def load_buildings(city: City) -> list[BuildingPart]:
    return load_pickle(city.work / "buildings.pkl")


def save_buildings(city: City, parts: list[BuildingPart]) -> None:
    save_pickle(parts, city.work / "buildings.pkl")
