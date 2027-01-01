"""Find the heights that the map writes in feet, such as 47' or 135'.

The foot mark is often too faint, or too close to the last digit, to search for it first. So this
looks at every two pieces of ink that could be the last two digits, and at every piece as long as
two digits that touch. Each is turned level and cut out with the ink around it.

A small neural network then says whether it is a height, and reads the digits. It has to tell them
from wall thicknesses such as 12", house numbers, notes, and a story number with a letter beside
it. A wrong height is worse than none, so `assemble.py` only uses clear readings that suit the
building's number of stories.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import shapely
import torch
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from torch import nn
from torch.nn import functional

from .city import Box, City, load_pickle, save_pickle
from .colors import brightness_shift
from .images import as_bytes, shrink
from .originals import find_sheet_turns, find_zooms
from .trace import load_traced_parts, traced_chunks

MODEL_FOLDER = Path(__file__).parents[1] / "models" / "feet_reader"

# Lengths are in map pixels, or twice that on a sheet of half the usual scale.
CROP_SHAPE = (48, 96)  # rows and columns. The last two digits are in the middle.
WINDOW_MARGIN_PX = 60
DARKNESS_LIMITS = (100, 115, 128, 140, 155)  # one may break a digit, and another join two
DIGIT_LENGTH, DIGIT_AREA = (13, 34), (35, 360)
PAIR_LENGTH, PAIR_AREA = (22, 52), (100, 650)  # two digits that touch
DIGIT_GAPS = (8, 27)  # from middle to middle
MAX_LENGTH_RATIO = 1.8  # of one digit to the other
MIN_PAIR_STRETCH = 1.3  # length over width, both as standard deviations
SAME_PLACE_PX, SAME_ANGLE = 6, 12  # candidates closer than this, in pixels and degrees, are one
SHEET_ANGLES = (-125, 80)  # which way labels run on their own sheet, in degrees clockwise
SAME_LABEL_PX = 22
CANDIDATES_AT_ONCE = 4096  # cut out before they are read
CROPS_AT_ONCE = 256  # read together. Thousands would take gigabytes
BAND_PX = 512  # rows of the map to read at a time, to save memory
BAND_MARGIN_PX = 16  # more than `brightness_shift` looks around each pixel
LABEL_MARGIN_PX = 90  # more than the length of two digits

OUTPUTS = (2, 2, 10, 10)  # is it a height, a 1 for hundreds, tens, units
MIN_SCORE = 0.5  # to keep a reading at all. `assemble.py` asks for more
PROCESSES = 2
MAP_CACHE_MB = 64
TRAINING_STEPS = 6000
BATCH = 128
LEARNING_RATE = 3e-3
MAX_LEAN = math.radians(14)  # how far crops are turned in training
MAX_SHIFT_PX = 5
SWAPPED_SHARE = 0.4  # of the heights in training
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  # for training


# ---- Finding what may be two digits ----


@dataclass
class Candidates:
    """All arrays have one entry per candidate."""

    part: np.ndarray  # the part's place in its chunk's list
    center: np.ndarray  # (x, y) in map pixels, between the last two digits
    angle: np.ndarray  # of the label, in degrees clockwise
    crops: np.ndarray  # how dark each pixel is, turned level


def _runs_right_way(angles: np.ndarray, turn: float) -> np.ndarray:
    """Whether labels at these angles are upright on their sheet, or read up or down it."""
    low, high = SHEET_ANGLES
    on_sheet = (np.degrees(angles) + turn + 180) % 360 - 180
    return (on_sheet > low) & (on_sheet < high)


def _between(values: np.ndarray, limits: tuple[int, int]) -> np.ndarray:
    return (values >= limits[0]) & (values <= limits[1])


def _find_places(brightness: np.ndarray) -> np.ndarray:
    """Where two digits may be: x, y and the angle from the first to the second."""
    found = []
    for top in range(0, len(brightness), BAND_PX):
        start = max(top - LABEL_MARGIN_PX, 0)
        places = _find_places_in(brightness[start : top + BAND_PX + LABEL_MARGIN_PX])
        places[:, 1] += start
        found.append(places[(places[:, 1] >= top) & (places[:, 1] < top + BAND_PX)])
    return np.concatenate(found)


def _find_places_in(brightness: np.ndarray) -> np.ndarray:
    """The same, for one band of the picture."""
    found = [np.zeros((0, 3))]
    for limit in DARKNESS_LIMITS:
        ink = as_bytes(brightness < limit)
        _, marks, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        left, top, width, height, area = stats.T
        length = np.maximum(width, height)
        middles = np.c_[left + width / 2, top + height / 2]

        digits = np.flatnonzero(_between(length, DIGIT_LENGTH) & _between(area, DIGIT_AREA))
        if len(digits) > 1:
            pairs = cKDTree(middles[digits]).query_pairs(DIGIT_GAPS[1], output_type="ndarray")
            one, other = digits[pairs].T
            longer = np.maximum(length[one], length[other])
            alike = longer < MAX_LENGTH_RATIO * np.minimum(length[one], length[other])
            across, down = (middles[other] - middles[one]).T
            apart = np.hypot(across, down) > DIGIT_GAPS[0]
            places = np.c_[(middles[one] + middles[other]) / 2, np.arctan2(down, across)]
            found.append(places[alike & apart])

        for mark in np.flatnonzero(_between(length, PAIR_LENGTH) & _between(area, PAIR_AREA)):
            where = np.s_[
                top[mark] : top[mark] + height[mark], left[mark] : left[mark] + width[mark]
            ]
            points = np.argwhere(marks[where] == mark)[:, ::-1]
            spread, directions = np.linalg.eigh(np.cov(points.T))
            if spread[1] > MIN_PAIR_STRETCH**2 * spread[0]:
                x, y = directions[:, 1]
                found.append(np.array([[*middles[mark], math.atan2(y, x)]]))
    return np.concatenate(found)


def _rough(places: np.ndarray) -> np.ndarray:
    """Places and angles in large steps, so that the same label found twice gives the same."""
    angles = np.degrees(places[:, 2]) % 360
    return np.c_[np.round(places[:, :2] / SAME_PLACE_PX), np.round(angles / SAME_ANGLE)]


def _level_crop(brightness: np.ndarray, place: np.ndarray) -> np.ndarray:
    """How dark the ink around a place is, from 0 to 255, turned level."""
    x, y, angle = place.tolist()
    rows, columns = CROP_SHAPE
    reach = math.ceil(math.hypot(rows, columns) / 2) + 2
    left, top = max(int(x) - reach, 0), max(int(y) - reach, 0)
    around = brightness[top : int(y) + reach, left : int(x) + reach]
    darkness = (np.clip((175 - around) / 120, 0, 1) * 255).astype(np.uint8)
    move = cv2.getRotationMatrix2D((x - left, y - top), math.degrees(angle), 1)
    move[:, 2] += (columns / 2 - x + left, rows / 2 - y + top)
    return cv2.warpAffine(darkness, move, (columns, rows))


def _read_brightness(city: City, box: Box) -> np.ndarray:
    """How bright each pixel is. Reading all of a large window at once would take gigabytes."""
    brightness = np.empty((box.height, box.width), np.float32)
    for top in range(0, box.height, BAND_PX):
        bottom = min(top + BAND_PX, box.height)
        band = Box(box.left, box.top + top, box.right, box.top + bottom)
        image = city.read_map(
            Box(band.left, band.top - BAND_MARGIN_PX, band.right, band.bottom + BAND_MARGIN_PX)
        )
        shades = np.mean(image, axis=2, dtype=np.float32) + brightness_shift(image, city.colors)
        brightness[top:bottom] = shades[BAND_MARGIN_PX:-BAND_MARGIN_PX]
    return brightness


def find_candidates(city: City, box: Box, outlines: list[Polygon]) -> Iterator[Candidates]:
    """What may be a height inside some outlines. `box` is the piece of the map that holds them."""
    full_size = _read_brightness(city, box)
    zooms = find_zooms(city, shapely.get_coordinates(shapely.point_on_surface(outlines)))
    for zoom in np.unique(zooms).tolist():
        members = np.flatnonzero(zooms == zoom)
        to_picture = [1 / zoom, 0, 0, 1 / zoom, -box.left / zoom, -box.top / zoom]
        tree = shapely.STRtree([affine_transform(outlines[part], to_picture) for part in members])
        brightness = shrink(full_size, zoom)
        places = _find_places(brightness)
        rows, parts = tree.query(shapely.points(places[:, :2]), "intersects")
        places, parts = places[rows], members[parts]
        centers = places[:, :2] * zoom + (box.left, box.top)
        turns = find_sheet_turns(city, centers)
        # Each pair of digits can run either way.
        places = np.r_[places, places + (0, 0, math.pi)]
        parts, centers, turns = np.r_[parts, parts], np.r_[centers, centers], np.r_[turns, turns]
        keep = np.flatnonzero(_runs_right_way(places[:, 2], turns))
        _, first = np.unique(_rough(places[keep]), axis=0, return_index=True)
        keep = keep[np.sort(first)]
        for start in range(0, len(keep), CANDIDATES_AT_ONCE):
            some = keep[start : start + CANDIDATES_AT_ONCE]
            crops = np.array([_level_crop(brightness, places[row]) for row in some])
            angles = np.degrees(places[some, 2]) % 360
            yield Candidates(parts[some], centers[some], angles, crops)


# ---- The network ----


def _block(before: int, middle: int, after: int) -> list[nn.Module]:
    return [
        nn.Conv2d(before, middle, 3, padding=1),
        nn.GroupNorm(4, middle),
        nn.ReLU(),
        nn.Conv2d(middle, after, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    ]


class FeetReader(nn.Module):
    """Takes level crops. Gives scores for "is a height", "has a 1 for hundreds", and two digits."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.ReLU(),
            *_block(24, 32, 32),
            *_block(32, 48, 64),
            *_block(64, 96, 96),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(96 * (CROP_SHAPE[0] // 16) * (CROP_SHAPE[1] // 16), 160),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(160, sum(OUTPUTS)),
        )

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.layers(crops).split(OUTPUTS, dim=1)


def prepare(crops: np.ndarray) -> torch.Tensor:
    return torch.tensor(crops)[:, None].float() / 255


@torch.no_grad()
def read_crops(network: FeetReader, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The height in each crop in feet, and the chance that it is one and was read right."""
    network.eval()
    feet, scores = [np.zeros(0, int)], [np.zeros(0, np.float32)]
    for start in range(0, len(crops), CROPS_AT_ONCE):
        ready = prepare(crops[start : start + CROPS_AT_ONCE])
        is_height, *digits = [answer.softmax(1).numpy() for answer in network(ready)]
        hundreds, tens, units = [digit.argmax(1) for digit in digits]
        feet.append(100 * hundreds + 10 * tens + units)
        scores.append(is_height[:, 1] * np.prod([digit.max(1) for digit in digits], axis=0))
    return np.concatenate(feet), np.concatenate(scores)


def _vary(crops: torch.Tensor) -> torch.Tensor:
    """Turn, slant, resize, move and lighten crops at random."""
    count, device = len(crops), crops.device
    rows, columns = CROP_SHAPE
    angle = (torch.rand(count, device=device) * 2 - 1) * MAX_LEAN
    size = 0.85 + 0.3 * torch.rand(count, device=device)
    slant = (torch.rand(count, device=device) - 0.5) * 0.4
    shift = (torch.rand(count, 2, device=device) - 0.5) * 2 * MAX_SHIFT_PX
    cosine, sine = angle.cos() * size, angle.sin() * size
    # Positions run from -1 to 1 both ways, so a turn has to allow for the crop's shape.
    wide = columns / rows
    top_row = torch.stack([cosine, (slant * cosine - sine) / wide, 2 * shift[:, 0] / columns], 1)
    bottom_row = torch.stack([sine * wide, slant * sine + cosine, 2 * shift[:, 1] / rows], 1)
    grid = functional.affine_grid(
        torch.stack([top_row, bottom_row], 1), crops.shape, align_corners=False
    )
    crops = functional.grid_sample(crops, grid, align_corners=False)
    crops = crops * (0.6 + 0.6 * torch.rand(count, 1, 1, 1, device=device))
    return crops + 0.05 * torch.rand(count, 1, 1, 1, device=device) * torch.randn_like(crops)


def _swap_digits(
    crops: torch.Tensor, answers: list[torch.Tensor]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Give some heights the last digit of another one, so that rare numbers occur too."""
    is_height, hundreds, tens, units = answers
    rows = torch.nonzero(is_height == 1)[:, 0]
    swapped = rows[torch.rand(len(rows), device=rows.device) < SWAPPED_SHARE]
    if not len(swapped):
        return crops, answers
    how_many = torch.bincount(units[rows], minlength=10)  # of each last digit
    others = rows[torch.multinomial(1 / how_many[units[rows]], len(swapped), replacement=True)]
    middle = CROP_SHAPE[1] // 2
    crops, units = crops.clone(), units.clone()
    crops[swapped, :, :, middle:] = crops[others, :, :, middle:]
    units[swapped] = units[others]
    return crops, [is_height, hundreds, tens, units]


def train_network(
    crops: np.ndarray, feet: np.ndarray, seed: int = 1, steps: int = TRAINING_STEPS
) -> FeetReader:
    """`feet` is the height in each crop, or 0 where there is none."""
    torch.manual_seed(seed)
    network = FeetReader().to(DEVICE)
    ready, feet = torch.tensor(crops)[:, None].to(DEVICE), torch.tensor(feet).long()
    is_height = (feet > 0).long()
    answers = [x.to(DEVICE) for x in (is_height, feet // 100, feet // 10 % 10, feet % 10)]
    # Half of each batch has heights in it, and rare ones come up more often than they occur.
    _, kind = torch.unique(feet, return_inverse=True)
    chance = (1 / torch.bincount(kind).float().sqrt())[kind]
    for group in (is_height == 0, is_height == 1):
        chance[group] /= chance[group].sum()
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    network.train()
    for _ in range(steps):
        batch = torch.multinomial(chance, BATCH, replacement=True).to(DEVICE)
        some_crops, right = _swap_digits(ready[batch], [answer[batch] for answer in answers])
        guesses = network(_vary(some_crops.float() / 255))
        has_height = right[0] == 1
        loss = functional.cross_entropy(guesses[0], right[0], label_smoothing=0.02)
        for guess, answer in zip(guesses[1:], right[1:]):
            loss = loss + functional.cross_entropy(
                guess[has_height], answer[has_height], label_smoothing=0.02
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network.cpu()


def train_feet_reader() -> None:
    """Train the network on the saved labels, and replace the saved one."""
    with np.load(MODEL_FOLDER / "labels.npz") as file:
        network = train_network(file["crops"], file["feet"])
    torch.save(network.state_dict(), MODEL_FOLDER / "network.pt")


def load_network() -> FeetReader:
    network = FeetReader()
    network.load_state_dict(torch.load(MODEL_FOLDER / "network.pt", map_location="cpu"))
    return network


# ---- Reading the whole city ----


@dataclass
class FeetMark:
    center: tuple[float, float]  # in map pixels, between the last two digits
    feet: int
    score: float


def _best_of_each(marks: list[FeetMark], reach: float) -> list[FeetMark]:
    """Each label is found several times over. Keep its most convincing reading."""
    if not marks:
        return []
    marks = sorted(marks, key=lambda mark: -mark.score)
    near = cKDTree([mark.center for mark in marks])
    taken: set[int] = set()
    kept = []
    for index, mark in enumerate(marks):
        if index not in taken:
            kept.append(mark)
            taken.update(near.query_ball_point(mark.center, reach))
    return kept


def _marks_path(city: City) -> Path:
    return city.work / "feet.pkl"


def _chunk_path(city: City, chunk: int) -> Path:
    return city.work / "feet" / f"{chunk}.pkl"


def load_feet_marks(city: City) -> list[FeetMark]:
    return load_pickle(_marks_path(city)) if _marks_path(city).exists() else []


def _start_worker() -> None:
    """Use one core, and stop if the main program is gone. Otherwise a worker would carry on."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    # Otherwise each worker keeps up to a twentieth of the computer's memory full of map.
    os.environ["GDAL_CACHEMAX"] = str(MAP_CACHE_MB)
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _read_chunk(city: City, chunk: int) -> None:
    outlines = [part.outline for part in load_traced_parts(city, chunk)]
    marks: list[FeetMark] = []
    if outlines:
        network = load_network()
        box = Box.around(outlines, WINDOW_MARGIN_PX)
        for candidates in find_candidates(city, box, outlines):
            feet, scores = read_crops(network, candidates.crops)
            for row in np.flatnonzero(scores > MIN_SCORE):
                center = tuple(candidates.center[row].tolist())
                marks.append(FeetMark(center, int(feet[row]), float(scores[row])))
    save_pickle(marks, _chunk_path(city, chunk))


def read_feet(city: City) -> None:
    """Find the heights in feet. This needs to know how the sheets were turned."""
    marks: list[FeetMark] = []
    if city.crowded and city.sheet_outlines:
        chunks = traced_chunks(city)
        left = [chunk for chunk in chunks if not _chunk_path(city, chunk).exists()]
        with Pool(PROCESSES, _start_worker, maxtasksperchild=40) as pool:
            finished = pool.imap_unordered(partial(_read_chunk, city), left)
            for count, _ in enumerate(finished, start=1):
                if count % 50 == 0:
                    print(f"{count} of {len(left)} windows", flush=True)
        for chunk in chunks:
            marks += load_pickle(_chunk_path(city, chunk))
        marks = _best_of_each(marks, SAME_LABEL_PX)
    save_pickle(marks, _marks_path(city))
    print(f"found {len(marks)} heights in feet")
