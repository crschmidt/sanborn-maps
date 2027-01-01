"""Look through every sheet of a city, and keep what was found on each in a file of its own.

Stopping and starting again loses nothing: sheets that already have a file are skipped.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from georeference.atlas import Atlas
from georeference.sheets import read_scan, usable_page

from .hydrants import CROP, Dot, crop_dot, find_dots
from .ink import find_marks
from .pipes import Pipe, find_pipes

VERSION = 3  # raise this after changing what is looked for, to look again


def dot_name(sheet: str, dot: Dot) -> str:
    """Such as 2-19-4899-766: volume 2, sheet 19, and the place on the scan."""
    return f"{sheet}-{dot.x:.0f}-{dot.y:.0f}"


@dataclass(frozen=True)
class SheetMarks:
    """Everything found on one sheet, in scan pixels."""

    dots: list[Dot]
    crops: np.ndarray  # a gray picture of each dot
    pipes: list[Pipe]


def sheet_list(city: Atlas) -> Iterator[tuple[Atlas, str, str]]:
    """Each volume, its sheets, and their names on the joined map, such as 2-5."""
    for volume in city.volumes:
        for name in volume.sheet_names():
            yield volume, name, f"{volume.folder.name}-{name}"


def write_json(path: Path, value: Any) -> None:
    """A file only gets its real name once it is whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    unfinished.write_text(json.dumps(value), encoding="utf-8")
    unfinished.replace(path)


def read_marks(folder: Path, sheet: str) -> SheetMarks:
    saved = json.loads((folder / f"{sheet}.json").read_text(encoding="utf-8"))
    crops = np.load(folder / f"{sheet}.npy")
    pipes = [
        Pipe(np.array(pipe["points"]), pipe["pairs"], pipe["filled"]) for pipe in saved["pipes"]
    ]
    return SheetMarks([Dot(*dot) for dot in saved["dots"]], crops, pipes)


def is_done(path: Path) -> bool:
    """Whether this version has finished a sheet."""
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["version"] == VERSION


def look_through(
    city: Atlas, folder: Path, only: Callable[[str], bool] = lambda sheet: True
) -> None:
    for volume, name, sheet in sheet_list(city):
        path = folder / f"{sheet}.json"
        if not only(sheet) or is_done(path):
            continue
        scan = read_scan(volume, name)
        usable = usable_page(volume, name)
        marks = find_marks(scan, usable, volume.paint_color, volume.paper_color)
        dots, pipes = find_dots(scan, marks), find_pipes(marks)
        folder.mkdir(parents=True, exist_ok=True)
        crops = np.array([crop_dot(scan, dot) for dot in dots], np.uint8)
        np.save(folder / f"{sheet}.npy", crops.reshape(-1, CROP, CROP))
        found = {
            "version": VERSION,
            "dots": [list(dot) for dot in dots],
            "pipes": [
                {
                    "points": pipe.points.round(1).tolist(),
                    "pairs": pipe.pairs,
                    "filled": pipe.filled,
                }
                for pipe in pipes
            ],
        }
        write_json(path, found)
        print(f"{sheet}: {len(dots)} dots, {len(pipes)} pipes", flush=True)
