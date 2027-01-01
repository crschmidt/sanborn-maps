"""Map an atlas's fire alarm boxes.

    python -m alarms search atlases/boston   look for circles on every scan
    python -m alarms read atlases/boston     read their numbers by machine
    python -m alarms save atlases/boston     join copies and write alarm-boxes.geojson

The sheets come from the city's ``map`` folder. Everything else is in its ``alarms`` folder, where
``work`` holds progress and small pictures. ``by_hand.json`` has what was read or judged by eye:
``town``, the name of the city; ``numbers``, by the name of the circle, where null means that it
can't be read; ``not_boxes``; and ``towns``, for each box that belongs to another town.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from georeference.atlas import Atlas

from .boxes import flag_conflicts, join_copies, place_volume
from .export import read_outlines, save_boxes
from .numbers import read_votes, recognize, write_pictures
from .search import Sighting, is_box, read_sightings, search_volume

OCR = Path(__file__).parents[1] / "buildings" / "ocr.swift"
BY_EYE, BY_BOTH = 0.9, 1.0  # how sure a number is that was read by eye, or by eye and machine


def found_boxes(folder: Path) -> list[Sighting]:
    """The circles that are boxes, after what was judged by eye."""
    by_hand = _by_hand(folder)
    wrong, missed = set(by_hand["not_boxes"]), set(by_hand["numbers"])
    return [
        sighting
        for sighting in read_sightings(folder / "work")
        if sighting.name not in wrong and (is_box(sighting.circle) or sighting.name in missed)
    ]


def _by_hand(folder: Path) -> dict:
    path = folder / "by_hand.json"
    nothing = {"town": None, "numbers": {}, "not_boxes": [], "towns": {}}
    return nothing | (json.loads(path.read_text()) if path.exists() else {})


def read_numbers(folder: Path) -> None:
    work, pictures = folder / "work", folder / "work" / "numbers"
    write_pictures(found_boxes(folder), work / "pictures", pictures)
    recognize(pictures, OCR)
    (work / "numbers.json").write_text(json.dumps(read_votes(pictures), indent=0, sort_keys=True))


def settle_numbers(
    machine: dict[str, tuple[str | None, float]], by_eye: dict[str, int | None]
) -> dict[str, tuple[str | None, float, str]]:
    """Each box's number, how sure it is, and who read it. The eye has the last word."""
    settled = {name: (number, share, "machine") for name, (number, share) in machine.items()}
    for name, seen in by_eye.items():
        if seen is None:
            settled[name] = (None, 0.0, "eye")
        elif name in machine and machine[name][0] == str(seen):
            settled[name] = (str(seen), BY_BOTH, "eye and machine")
        else:
            settled[name] = (str(seen), BY_EYE, "eye")
    return settled


def save(joined: Atlas, folder: Path) -> None:
    machine = json.loads((folder / "work" / "numbers.json").read_text())
    by_hand = _by_hand(folder)
    numbers = settle_numbers(machine, by_hand["numbers"])
    outlines = read_outlines(joined.outlines_file, joined.crs)
    copies, unplaced = [], []
    for atlas in joined.volumes:
        volume = atlas.folder.name
        sightings = [sighting for sighting in found_boxes(folder) if sighting.volume == volume]
        placed, left = place_volume(atlas, volume, sightings, numbers, outlines, by_hand["towns"])
        copies += placed
        unplaced += left
        print(f"volume {volume}: {len(placed)} circles, {len(left)} not placed", flush=True)
    boxes = flag_conflicts(join_copies(copies, outlines))
    save_boxes(boxes, by_hand["town"], joined.crs, folder / "alarm-boxes.geojson")
    flagged = sum(box.conflict is not None for box in boxes)
    print(f"{len(copies)} circles are {len(boxes)} boxes, {flagged} flagged")
    for sighting in unplaced:
        print(f"not placed: {sighting.name} {numbers.get(sighting.name)}")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("search", "read", "save"):
        sys.exit(__doc__)
    command, city = sys.argv[1], Path(sys.argv[2])
    joined, folder = Atlas.load(city / "map"), city / "alarms"
    if command == "search":
        for atlas in joined.volumes:
            search_volume(atlas, atlas.folder.name, folder / "work")
    elif command == "read":
        read_numbers(folder)
    else:
        save(joined, folder)


if __name__ == "__main__":
    main()
