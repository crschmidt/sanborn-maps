"""Read the numbers in the boxes, with the text recognition built into macOS.

Each box is read many times: at two sizes, tilted by several angles, and with the number lifted out
of its red filling in two ways. The readings vote. Numbers stand nearly upright on the scans, though
not on the joined map, where many sheets are turned.

The recognition is `buildings/ocr.swift`. It reads every picture in four directions, and only the
upright one is used here.
"""

from __future__ import annotations

import csv
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .search import PICTURE_PX, Sighting

TILTS = (-16, -8, 0, 8, 16)  # degrees
SIZES = (130, 190)  # the width of the circle, in pixels
CELL_PX = 260  # the room that each version gets
LOOKS_LIKE = str.maketrans("OoQDIl|i!SsBZzGgqbTA", "00001111155822699674")
LONGEST = 4  # digits
SURE = 0.7  # share of the readings that must agree


def lift_number(picture: np.ndarray, radius: float, thickness: float, strong: bool) -> np.ndarray:
    """The number alone, black on white, without the outline around it.

    Red paint is nearly as bright as paper in the red channel, so it drops out by itself.
    """
    red = picture[..., 0]
    y, x = np.mgrid[: red.shape[0], : red.shape[1]] - (PICTURE_PX // 2)
    inside = np.hypot(x, y) < radius - thickness / 2 - 1
    paint, ink = np.percentile(red[inside], [75, 2])
    gray = np.clip((red - float(ink)) / max(float(paint) - ink, 30), 0, 1)
    if strong:
        gray = np.clip((gray - 0.3) / 0.35, 0, 1)
    gray[~inside] = 1
    return (gray * 255).astype(np.uint8)


def write_pictures(sightings: list[Sighting], pictures: Path, folder: Path) -> None:
    """Write one picture for each box, with every version of its number side by side."""
    folder.mkdir(parents=True, exist_ok=True)
    middle = PICTURE_PX / 2 - 0.5
    for sighting in sightings:
        picture = cv2.imread(str(pictures / f"{sighting.name}.jpg"))[..., ::-1]
        circle = sighting.circle
        rows = []
        for strong in (False, True):
            number = lift_number(picture, circle.radius, circle.thickness, strong)
            for size in SIZES:
                versions = []
                for tilt in TILTS:
                    turn = cv2.getRotationMatrix2D(
                        (middle, middle), tilt, size / (2 * circle.radius)
                    )
                    turn[:, 2] += CELL_PX / 2 - middle
                    versions.append(
                        cv2.warpAffine(
                            number,
                            turn,
                            (CELL_PX, CELL_PX),
                            flags=cv2.INTER_CUBIC,
                            borderValue=255,
                        )
                    )
                rows.append(np.hstack(versions))
        cv2.imwrite(str(folder / f"{sighting.name}.jpg"), np.vstack(rows))


def recognize(folder: Path, ocr: Path) -> None:
    """Read the pictures in a folder, into ``text.tsv`` in it."""
    with open(folder / "text.tsv", "w", encoding="utf-8") as output:
        subprocess.run(["swift", str(ocr), str(folder)], stdout=output, check=True)


def as_number(text: str) -> str | None:
    """The digits in a piece of text, or None if it can't be a box's number."""
    digits = text.replace(" ", "").strip(".,'-·:").translate(LOOKS_LIKE)
    good = digits.isascii() and digits.isdigit() and len(digits) <= LONGEST and digits[0] != "0"
    return digits if good else None


def vote(readings: list[str], most: int) -> tuple[str | None, float]:
    """The commonest reading, and the share of ``most`` possible readings that gave it."""
    if not readings:
        return None, 0.0
    number, count = Counter(readings).most_common(1)[0]
    return number, round(count / most, 2)


def read_votes(folder: Path) -> dict[str, tuple[str | None, float]]:
    """What the machine reads in each box, and how well its readings agree."""
    columns, rows = len(TILTS), 2 * len(SIZES)
    readings = defaultdict(dict)
    with open(folder / "text.tsv", encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            number = as_number(row["text"]) if row["turn"] == "0" else None
            if number:
                # Each version of the number has a vote of its own.
                cell = int(float(row["x"]) * columns), int(float(row["y"]) * rows)
                readings[Path(row["file"]).stem][cell] = number
    return {name: vote(list(cells.values()), columns * rows) for name, cells in readings.items()}
