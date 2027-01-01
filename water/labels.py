"""Read the sizes printed along the pipes, such as 6" W. PIPE.

The strip of map along each pipe is cut out and straightened, so that its lettering is level, and
macOS's text recognition reads it both ways up. Read the right way up, a label stands just above
its own pipe. One that hangs below belongs to the next pipe over.
"""

from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .pipes import Pipe

# Inches. Anything else is a misreading.
SIZES = (4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 40, 42, 48)

ZOOM = 2  # lettering is read better when it is larger
HALF_HEIGHT = 52  # scan pixels on each side of the pipe
BEYOND = 110  # scan pixels past each end
STEP = 8  # scan pixels between the points that the strip is bent to follow
ABOVE = (8, 42)  # scan pixels from the pipe up to the middle of its label
HALF_ERASED = 8  # scan pixels on each side of the pipe. Its dashes confuse the recognition.
SAME_PLACE = 60  # scan pixels between two readings of one label
SMOOTHING = 60  # scan pixels

ORDINARY, HIGH_SERVICE, FIRE_SERVICE = "ordinary", "high service", "fire service"
_MARKS = r"[\"'”“’`´*°•.,:;~\s]"
_SIZE = re.compile(rf"(?<![A-Z\d|])(\d{{1,2}}){_MARKS}{{0,5}}(?=[A-Z(])")
_WATER = re.compile(r"[WNMH]|PI|IP")
_FIRE = re.compile(r"\(\s?[FE][.,\s]{0,2}S|FIRE|SERV|P[IL1]?[PR]E?.{0,4}F[.,\s]{0,2}S\b")
_OTHER_USE = re.compile(r"\b(OIL|GAS|STEAM|SUCTION)\b")
_HIGH = re.compile(r"H[.,\s]{0,2}S[.,\s]{0,2}[WMNH]")
# How the recognition writes some hand-drawn numbers that stand before an inch mark. Its S and B
# aren't here: they are 8 in some places and 6 in others.
_SMALL_G = re.compile(rf"(?<![A-Za-z\d|.])g(?={_MARKS}{{1,5}}[WMNH])")  # an 8, unlike a capital G
_LOOK_ALIKES = [
    (re.compile(rf"(?<![A-Z\d|.]){letters}(?={_MARKS}{{1,5}}[WMNH])"), number)
    for letters, number in [
        ("[IL|]0", "10"),
        ("[IL|][2Z]", "12"),
        ("[IL|][6GE]", "16"),
        ("[GÔÖÓ]", "6"),
        ("A", "4"),
    ]
]


@dataclass(frozen=True)
class Text:
    """A piece of lettering that the text recognition found next to a pipe."""

    along: float  # scan pixels from the pipe's first point to the middle of the text
    above: float  # scan pixels from the pipe up to the text, read the right way up
    sure: float
    text: str


@dataclass(frozen=True)
class Label:
    along: float
    size: int | None  # inches
    service: str
    sure: float
    text: str


def unroll(scan: np.ndarray, pipe: Pipe) -> np.ndarray:
    """The map along a pipe, straightened. The pipe runs through the middle, left to right."""
    path = _smooth_path(pipe)
    along = np.arange(0, len(path) * STEP * ZOOM) / (STEP * ZOOM)
    at = np.arange(len(path))
    x, y = (np.interp(along, at, path[:, axis]) for axis in (0, 1))
    heading = np.gradient(path, axis=0)
    heading /= np.hypot(*heading.T)[:, None]
    ahead_x, ahead_y = (np.interp(along, at, heading[:, axis]) for axis in (0, 1))
    down = np.arange(-HALF_HEIGHT * ZOOM, HALF_HEIGHT * ZOOM)[:, None] / ZOOM
    map_x, map_y = (x - down * ahead_y), (y + down * ahead_x)
    return cv2.remap(
        scan,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _smooth_path(pipe: Pipe) -> np.ndarray:
    """Points STEP apart along the pipe and straight on past both ends."""
    steps = np.hypot(*np.diff(pipe.points, axis=0).T)
    at = np.concatenate([[0], np.cumsum(steps)])
    ends = []
    for near, sign in ((at <= SMOOTHING * 2, -1), (at >= at[-1] - SMOOTHING * 2, 1)):
        some = pipe.points[near] if near.sum() > 1 else pipe.points
        way = some[-1] - some[0]
        ends.append(sign * way / np.hypot(*way))
    points = np.vstack(
        [pipe.points[0] + ends[0] * BEYOND, pipe.points, pipe.points[-1] + ends[1] * BEYOND]
    )
    at = np.concatenate([[-BEYOND], at, [at[-1] + BEYOND]])
    even = np.arange(-BEYOND, at[-1], STEP)
    path = np.column_stack([np.interp(even, at, points[:, axis]) for axis in (0, 1)])
    return (
        cv2.GaussianBlur(
            path, (1, 0), sigmaX=0.001, sigmaY=SMOOTHING / STEP / 2, borderType=cv2.BORDER_REPLICATE
        )
        if len(path) > 3
        else path
    )


def erase_pipe(strip: np.ndarray) -> np.ndarray:
    """The strip without its dashes, which the recognition would take for letters."""
    strip = strip.copy()
    middle, half = len(strip) // 2, HALF_ERASED * ZOOM
    paper = np.median(strip[::7, ::7].reshape(-1, 3), axis=0)
    strip[middle - half : middle + half] = paper.astype(np.uint8)
    return strip


def read_strips(ocr: Path, folder: Path, scan: np.ndarray, pipes: list[Pipe]) -> list[list[Text]]:
    """All the lettering near each pipe. ``folder`` is used for pictures, and emptied again."""
    strips = [unroll(scan, pipe) for pipe in pipes]
    texts = _recognize(ocr, folder, dict(enumerate(map(erase_pipe, strips))))
    # Sometimes the label touches the dashes, and loses too much with them.
    unread = [index for index in range(len(pipes)) if not has_size(texts[index])]
    for index, more in _recognize(ocr, folder, {index: strips[index] for index in unread}).items():
        texts[index] += more
    return [texts[index] for index in range(len(pipes))]


def has_size(texts: list[Text]) -> bool:
    return any(label.size for label in own_labels(texts))


def _recognize(ocr: Path, folder: Path, strips: dict[int, np.ndarray]) -> dict[int, list[Text]]:
    texts: dict[int, list[Text]] = defaultdict(list)
    if not strips:
        return texts
    folder.mkdir(parents=True, exist_ok=True)
    _clear(folder)
    for index, strip in strips.items():
        quality = [cv2.IMWRITE_JPEG_QUALITY, 92]
        cv2.imwrite(str(folder / f"{index:04d}.jpg"), strip[:, :, ::-1], quality)
    output = subprocess.run([str(ocr), str(folder)], capture_output=True, text=True, check=True)
    _clear(folder)
    for line in output.stdout.splitlines():
        name, turn, sure, x, y, text = line.split("\t", 5)
        index = int(name[:4])
        above = (0.5 - float(y)) * 2 * HALF_HEIGHT * (-1 if turn == "180" else 1)
        along = float(x) * strips[index].shape[1] / ZOOM - BEYOND
        texts[index].append(Text(round(along, 1), round(above, 1), float(sure), text))
    return texts


def _clear(folder: Path) -> None:
    for strip in folder.glob("[0-9][0-9][0-9][0-9].jpg"):
        strip.unlink()


def parse_label(text: Text) -> Label | None:
    """What a piece of lettering says about its pipe, or None if it isn't a pipe's label."""
    words = _SMALL_G.sub("8", text.text).upper().replace("=", " ").strip(" -.#_")
    for pattern, number in _LOOK_ALIKES:
        words = pattern.sub(number, words)
    fire, high = bool(_FIRE.search(words)), bool(_HIGH.search(words))
    found = _SIZE.search(words)
    size = int(found[1]) if found and int(found[1]) in SIZES else None
    after = words[found.end() :] if found else words
    if not (fire or high or (size and _WATER.search(after))):
        return None
    service = FIRE_SERVICE if fire else HIGH_SERVICE if high else ORDINARY
    return Label(text.along, size, service, text.sure, text.text)


def is_water_main(texts: list[Text]) -> bool:
    """False for the few pipes on private ground that carry oil, or draw from the harbor."""
    near = [text.text.upper() for text in texts if abs(text.above) <= ABOVE[1]]
    return not any(_OTHER_USE.search(words) for words in near)


def own_labels(texts: list[Text]) -> list[Label]:
    """The labels that belong to this pipe, from its first end to its last.

    A label is read more than once. The size that most readings agree on wins.
    """
    near = [text for text in texts if ABOVE[0] <= text.above <= ABOVE[1]]
    readings = sorted(filter(None, map(parse_label, near)), key=lambda label: label.along)
    places: list[list[Label]] = []
    for reading in readings:
        if places and reading.along - places[-1][0].along < SAME_PLACE:
            places[-1].append(reading)
        else:
            places.append([reading])
    return [_agree(place) for place in places]


def _agree(readings: list[Label]) -> Label:
    votes: dict[int, float] = defaultdict(float)
    for reading in readings:
        if reading.size:
            votes[reading.size] += reading.sure
    size = max(votes, key=votes.__getitem__) if votes else None
    services = {reading.service for reading in readings}
    service = next((kind for kind in (FIRE_SERVICE, HIGH_SERVICE) if kind in services), ORDINARY)
    agreed = [reading for reading in readings if reading.size == size]
    best = max(agreed, key=lambda reading: reading.sure)
    sure = votes[size] / sum(votes.values()) * best.sure if size else 0.0
    return Label(best.along, size, service, round(sure, 2), best.text)
