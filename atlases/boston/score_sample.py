"""Score the 3D model against a random sample of building parts that were read by eye.

``downtown-sample.json`` has 300 places. Half were drawn evenly from all the parts, so they stand
for the parts, and half by ground area, so they stand for the ground. Each place is scored by the
part that is there now, so the score can be made again after the buildings are retraced. The file
also has 40 random squares, with the buildings in them that weren't traced. Run it as
``python atlases/boston/score_sample.py [-v]``, where ``-v`` also lists the mistakes.

The outlines were marked by eye on the trace of January 2027. Those marks can't be scored again
without looking at the new outlines.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # the buildings package, not the folder beside this file

from buildings.buildings import BuildingPart, load_buildings  # noqa: E402
from buildings.city import City  # noqa: E402

LARGE_M2 = 120
CHECKS = ("material", "stories", "mansard")


def find_parts(parts: list[BuildingPart], places: list[dict]) -> list[BuildingPart | None]:
    """The smallest part at each place, or None where nothing is traced."""
    tree = STRtree([part.outline for part in parts])
    found = []
    for place in places:
        here = tree.query(Point(place["x"], place["y"]), predicate="intersects")
        smallest = min(here, key=lambda i: parts[i].outline.area, default=None)
        found.append(None if smallest is None else parts[smallest])
    return found


def check(place: dict, part: BuildingPart | None) -> dict[str, bool]:
    """Which of the things that the map shows at a place are right in the model.

    Stories are left out where the map has no number. Any of the numbers will do for a part that
    covers several buildings, as its outline is already marked as wrong.
    """
    if not place["material"]:
        return {}  # not a building
    shown = {"material": bool(part) and part.material.label in place["material"]}
    if place["stories"]:
        shown["stories"] = bool(part) and part.label in place["stories"]
        shown["mansard"] = bool(part) and bool(part.mansard) == place["mansard"]
    return shown


def find_range(right: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval of a share."""
    z = 1.96
    share, spread = right / total, z * z / total
    middle = (share + spread / 2) / (1 + spread)
    half = z / (1 + spread) * math.sqrt(share * (1 - share) / total + spread / total / 4)
    return middle - half, middle + half


def describe(results: list[bool]) -> str:
    if not results:
        return "none"
    low, high = find_range(sum(results), len(results))
    share = sum(results) / len(results)
    return f"{sum(results)}/{len(results)} = {share:.0%} ({low:.0%} to {high:.0%})"


def print_scores(city: City, places: list[dict], parts: list[BuildingPart | None]) -> None:
    checks = [check(place, part) for place, part in zip(places, parts)]

    def show(title: str, belongs: Callable[[dict, BuildingPart | None], bool]) -> None:
        chosen = [c for c, place, part in zip(checks, places, parts) if belongs(place, part)]
        print(title)
        for name in CHECKS:
            print(f"  {name:9}{describe([c[name] for c in chosen if name in c])}")

    show("Share of parts", lambda place, _: place["drawn"] == "evenly")
    show("Share of ground", lambda place, _: place["drawn"] == "by area")

    print("\nBoth halves together, which has more large parts than the model does")
    for source in sorted({part.source for part in parts if part}):
        show(f"Stories: {source}", lambda _, part, source=source: part and part.source == source)
    for material in sorted({name for place in places for name in place["material"]}):
        show(f"Drawn as {material}", lambda place, _, name=material: name in place["material"])

    def is_large(part: BuildingPart) -> bool:
        return city.square_meters(part.outline.area) > LARGE_M2

    show(f"Over {LARGE_M2} m²", lambda _, part: part and is_large(part))
    show(f"Up to {LARGE_M2} m²", lambda _, part: part and not is_large(part))


def print_mistakes(places: list[dict], parts: list[BuildingPart | None]) -> None:
    for place, part in zip(places, parts):
        wrong = [name for name, right in check(place, part).items() if not right]
        if not wrong:
            continue
        drawn = f"{'/'.join(place['material'])} {'/'.join(place['stories'])}"
        drawn += "^" if place["mansard"] else ""
        made = "nothing"
        if part:
            made = (
                f"{part.material.label} {part.label}{'^' if part.mansard else ''} ({part.source})"
            )
        print(f"{place['x']:.0f},{place['y']:.0f}: {', '.join(wrong)}: map {drawn}, model {made}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="list the mistakes")
    parser.add_argument("--city", type=Path, default=HERE / "buildings", help="a city folder")
    options = parser.parse_args()

    city = City.load(options.city)
    sample = json.loads((HERE / "downtown-sample.json").read_text())
    places, squares = sample["places"], sample["squares"]
    buildings = load_buildings(city)
    parts = find_parts(buildings, places)
    print_scores(city, places, parts)

    missed = [{"x": x, "y": y} for square in squares for x, y in square["missed"]]
    still = find_parts(buildings, missed).count(None)
    print(f"\nBuildings missing in {len(squares)} squares: {len(missed)}, and {still} still are")
    if options.verbose:
        print()
        print_mistakes(places, parts)


if __name__ == "__main__":
    main()
