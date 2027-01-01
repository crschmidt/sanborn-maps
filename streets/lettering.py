"""Read street names and printed street widths on the original sheets.

Names run in any direction, but never upside down on their own sheet, so each page is read at
several turns from reading down the page to reading up it. Printed widths are small, slanted numbers
with a foot mark, such as 50', in the middle of a street. Reading whole pages misses most of them,
so they are found by their shape, turned to lie across the street, and read close together.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import rasterio

from .edges import find_ink, find_paint, join_strokes

OCR_SOURCE = Path(__file__).with_name("ocr.swift")
TURNS = range(-90, 91, 30)  # degrees that the lettering climbs
TILE, OVERLAP = 2000, 400
BLANK = 225  # the gray of bare paper
CROP = (160, 90)  # scan pixels around a printed width
FEET = 0.3048

Reading = dict


@cache
def _text_reader() -> Path:
    """The program that reads text. It is built from `ocr.swift` when that is new or has changed."""
    program = OCR_SOURCE.parent / "work" / "ocr"
    if not program.exists() or program.stat().st_mtime < OCR_SOURCE.stat().st_mtime:
        program.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", OCR_SOURCE, "-o", program], check=True)
    return program


def _recognize(folder: Path) -> list[tuple[str, np.ndarray, list[str]]]:
    """Every piece of text in the folder's pictures: file, box as shares, and readings."""
    run = subprocess.run([_text_reader(), folder], capture_output=True, text=True, check=True)
    found = []
    for line in run.stdout.splitlines():
        name, *box, texts = line.split("\t")
        found.append((Path(name).stem, np.array(box, float), texts.split("|")))
    return found


def _read_turned(gray: np.ndarray, folder: Path) -> list[Reading]:
    """The text on a half-size page, with its corners in scan pixels."""
    height, width = gray.shape
    tiles = {}
    for turn in TURNS:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -turn, 1)
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        size = int(width * cos + height * sin), int(height * cos + width * sin)
        matrix[:, 2] += [(size[0] - width) / 2, (size[1] - height) / 2]
        turned = cv2.warpAffine(gray, matrix, size, borderValue=BLANK)
        back = cv2.invertAffineTransform(matrix) * 2
        for top in range(0, max(1, size[1] - OVERLAP), TILE - OVERLAP):
            for left in range(0, max(1, size[0] - OVERLAP), TILE - OVERLAP):
                tile = turned[top : top + TILE, left : left + TILE]
                if tile.std() < 4:
                    continue
                name = f"{turn}_{left}_{top}"
                cv2.imwrite(str(folder / f"{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 88])
                tiles[name] = turn, np.array([left, top]), np.array(tile.shape[::-1]), back
    readings = []
    for name, box, texts in _recognize(folder):
        turn, corner, size, back = tiles[name]
        left, top, right, bottom = (corner + box.reshape(2, 2) * size).ravel()
        corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        corners = corners @ back[:, :2].T + back[:, 2]
        readings.append({"texts": texts, "turn": turn, "corners": corners.round(1).tolist()})
    return readings


def across(
    barrier: np.ndarray, point: np.ndarray, angles: np.ndarray, reach: int
) -> tuple[float, float, float]:
    """The narrowest way across a street at a point: its angle, and the pixels to each side."""
    steps = np.arange(4, reach)
    sides = []
    for turn in (0, 180):
        radians = -np.radians(angles + turn)
        x = np.round(point[0] + np.outer(np.cos(radians), steps)).astype(int)
        y = np.round(point[1] + np.outer(np.sin(radians), steps)).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < barrier.shape[1] - 1) & (y < barrier.shape[0])
        x, y = np.where(inside, x, 0), np.where(inside, y, 0)
        hit = inside & ((barrier[y, x] | barrier[y, np.minimum(x + 1, barrier.shape[1] - 1)]) > 0)
        sides.append(np.where(hit.any(axis=1), steps[hit.argmax(axis=1)], np.inf))
    best = int(np.argmin(sides[0] + sides[1]))
    return float(angles[best]), float(sides[0][best]), float(sides[1][best])


def _find_digits(small: np.ndarray) -> list[np.ndarray]:
    """The pixels of each group of marks that has the size and weight of a printed width."""
    count, labels, boxes, middles = cv2.connectedComponentsWithStats(small, connectivity=8)
    depth = cv2.distanceTransform(small, cv2.DIST_L2, 3)
    thickest = np.zeros(count)
    np.maximum.at(thickest, labels.ravel(), depth.ravel())
    marks = []
    for mark in range(1, count):
        left, top, width, height, area = boxes[mark]
        longest = max(width, height)
        if area < 35 or not 18 <= longest <= 75 or thickest[mark] > 2.9:
            continue  # specks, lines, and the heavy lettering of names
        inside = labels[top : top + height, left : left + width] == mark
        pixels = (np.argwhere(inside)[:, ::-1] + [left, top]).astype(np.float32)
        sides = sorted(cv2.minAreaRect(pixels)[1])
        if 4 <= sides[0] + 1 and 18 <= sides[1] <= 62:
            marks.append((middles[mark], pixels))
    if not marks:
        return []
    middles = np.array([middle for middle, _ in marks])
    near = np.hypot(*(middles[:, None] - middles[None]).transpose(2, 0, 1)) < 36
    groups = list(range(len(marks)))
    for first, second in zip(*np.nonzero(np.triu(near, 1))):
        old, new = groups[second], groups[first]
        groups = [new if group == old else group for group in groups]
    found = []
    for group in set(groups):
        members = [marks[index][1] for index, other in enumerate(groups) if other == group]
        if len(members) <= 4:
            found.append(np.vstack(members))
    return found


def _find_widths(half: np.ndarray, gray: np.ndarray, feet: float) -> list[Reading]:
    """Where printed widths may be, with an upright crop of each. ``feet`` is for a scan pixel."""
    ink, paint = find_ink(half, 22), find_paint(half)
    lines = join_strokes(find_ink(half))
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    long = np.hypot(boxes[:, 2], boxes[:, 3]) > 130
    long[0] = False
    small = ((ink > 0) & ~long[labels] & (cv2.dilate(paint, np.ones((9, 9))) == 0)).astype(np.uint8)
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(lines | paint, connectivity=8)
    barrier = (np.hypot(boxes[:, 2], boxes[:, 3]) > 90)[labels] & (labels > 0)
    found = []
    for pixels in _find_digits(small):
        middle, sides, _ = cv2.minAreaRect(pixels)
        if not (26 <= max(sides) <= 85 and 17 <= min(sides) <= 50):
            continue
        angle, left, right = across(
            barrier, np.array(middle), np.arange(-90, 90, 1.5), int(130 / feet / 2)
        )
        total = left + right
        if not np.isfinite(total) or min(left, right) < 0.16 * total or total * 2 * feet < 8:
            continue
        x, y = 2 * middle[0], 2 * middle[1]
        matrix = cv2.getRotationMatrix2D((x, y), -angle, 1)
        matrix[:, 2] += [CROP[0] / 2 - x, CROP[1] / 2 - y]
        crop = cv2.warpAffine(gray, matrix, CROP, borderValue=BLANK)
        found.append({"scan": [round(x), round(y)], "feet": total * 2 * feet, "crop": crop})
    return found


def _read_widths(found: list[Reading], folder: Path) -> None:
    """Read the crops several ways and count the votes, in grids, as lone crops are skipped."""
    ways = [(0, 1), (-8, 1), (8, 1), (-14, 1), (0, 1.5), (0, 0.75), (180, 1), (172, 1)]
    for way, (turn, size) in enumerate(ways):
        for start in range(0, len(found), 40):
            page = np.full((1300, 960), BLANK, np.uint8)
            for place, one in enumerate(found[start : start + 40]):
                row, column = divmod(place, 4)
                matrix = cv2.getRotationMatrix2D((CROP[0] / 2, CROP[1] / 2), turn, size)
                matrix[:, 2] += [20, 10]
                crop = cv2.warpAffine(one["crop"], matrix, (200, 110), borderValue=BLANK)
                page[row * 130 + 10 : row * 130 + 120, column * 240 + 20 : column * 240 + 220] = (
                    crop
                )
            cv2.imwrite(str(folder / f"{way}_{start}.jpg"), page)
    votes = [Counter() for _ in found]
    for name, box, texts in _recognize(folder):
        way, start = map(int, name.split("_"))
        x, y = (box[0] + box[2]) / 2 * 960, (box[1] + box[3]) / 2 * 1300
        place = start + int(y // 130) * 4 + int(x // 240)
        if place >= len(found) or abs(x % 240 - 120) > 45 or abs(y % 130 - 65) > 32:
            continue
        for share, text in zip((1, 0.4, 0.2), texts):
            number = read_number(text)
            if number:
                votes[place][number] += share * (0.5 if turn_over(ways[way][0]) else 1)
    for one, vote in zip(found, votes):
        del one["crop"]
        one["feet"] = round(one["feet"], 1)
        one["votes"] = {str(number): round(count, 1) for number, count in vote.most_common(5)}


def turn_over(degrees: float) -> bool:
    return abs(degrees) > 90


def read_number(text: str) -> int | None:
    """The feet in a reading such as 50' or 5O'. A foot mark is often read as a 1."""
    match = re.fullmatch(r"\W*([\dOoS]{2,3})\s?\W{0,2}", text.strip())
    if not match:
        return None
    digits = match[1].upper().replace("O", "0").replace("S", "5")
    if len(digits) == 3 and digits[2] == "1":
        digits = digits[:2]
    return int(digits) if 8 <= int(digits) <= 200 else None


def read_page(scan: Path, feet: float) -> dict[str, list[Reading]]:
    """All the text on a page, and the printed widths. ``feet`` is for each scan pixel."""
    with rasterio.open(scan) as file:
        full = np.moveaxis(file.read(), 0, 2)
    gray = cv2.cvtColor(full, cv2.COLOR_RGB2GRAY)
    half = cv2.resize(full, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    del full
    with tempfile.TemporaryDirectory() as names, tempfile.TemporaryDirectory() as numbers:
        text = _read_turned(cv2.cvtColor(half, cv2.COLOR_RGB2GRAY), Path(names))
        widths = _find_widths(half, gray, feet)
        if widths:
            _read_widths(widths, Path(numbers))
    return {"text": text, "widths": widths}
