"""Find the marks for French (mansard) roofs.

The map marks these roofs beside the story number: ``∧`` for a wooden roof and ``△`` for an iron
one. Either has a ``2`` inside if the roof is two stories high. The 2 counts only those stories.

Each mark is one stroke of ink by itself, so this looks at single strokes instead of the clusters
that `figures.py` cuts out. Those often join the ∧ to the number or letter beside it. A small
neural network then tells the ∧ from corners, letters and wall ticks. It sees each stroke alone
and with the ink around it, turned the way its sheet was drawn.

The network only knows ∧. △ is too rare to train it on: we found 34 of them in all of Boston, which
are entered by hand in ``data/mansards_by_eye.json``. A number inside a ∧ isn't read either: a piece
of ink there that is about as large as a digit counts as a 2.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import shapely
import torch
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from torch import nn
from torch.nn import functional

from .buildings import Mansard
from .city import Box, City, load_pickle, save_pickle
from .colors import brightness_shift
from .figures import INK_DARKNESS, PALE_INK_DARKNESS
from .images import as_bytes, shrink, square
from .originals import find_sheet_turns, find_zooms
from .shapes import ring_points
from .trace import load_traced_parts, traced_chunks

MODEL_FOLDER = Path(__file__).parents[1] / "models" / "mansard_reader"

# Lengths are in map pixels, or twice that on a sheet of half the usual scale.
CROP_PX = 64
WINDOW_MARGIN_PX = 100
MARK_LENGTH = (13, 46)
MARK_AREA = (28, 600)
MAX_FILL = 0.55  # of the smallest upright box around the mark
SAME_MARK_PX = 7
WALL_PX = 9  # width of the wall to rub out, for strokes that touch it

# To look for a number inside a ∧, its legs are made this many times longer.
LEG_STRETCH = 1.5
MIN_NUMBER_INSIDE = 0.5  # share of it that lies between the legs
MIN_NUMBER_AREA = 95
MAX_NUMBER_LENGTH = 22  # walls and the letters below the mark are longer
NUMBER_FILL = (0.35, 0.62)  # of the box around it. A roof dot fills more, and a stroke less

MIN_SCORE = 0.5
TRAINING_STEPS = 1500
BATCH = 96
LEARNING_RATE = 3e-3
MAX_LEAN = math.radians(35)  # how far marks are turned in training
PROCESSES = 2  # each needs up to about 3 GB of memory


# ---- Finding strokes of ink ----


@dataclass
class Strokes:
    """Single strokes of about the right size. All arrays have one entry per stroke."""

    part: np.ndarray  # the part's place in its chunk's list
    center: np.ndarray  # (x, y) in map pixels
    crops: np.ndarray  # two squares for each: all the ink around it, and the stroke alone

    @classmethod
    def none(cls) -> Strokes:
        crops = np.zeros((0, 2, CROP_PX, CROP_PX), np.uint8)
        return cls(np.zeros(0, int), np.zeros((0, 2)), crops)

    @classmethod
    def joined(cls, groups: list[Strokes]) -> Strokes:
        return cls(
            *(np.concatenate([getattr(g, name) for g in groups]) for name in vars(groups[0]))
        )


def find_strokes(city: City, box: Box, outlines: list[Polygon]) -> Strokes:
    """The strokes inside some outlines. `box` is the piece of the map that holds them."""
    image = city.read_map(box)
    full_size = image.astype(np.float32).mean(axis=2) + brightness_shift(image, city.colors)
    zooms = find_zooms(city, shapely.get_coordinates(shapely.point_on_surface(outlines)))
    found = [Strokes.none()]
    for zoom in np.unique(zooms).tolist():
        members = np.flatnonzero(zooms == zoom)
        to_picture = [1 / zoom, 0, 0, 1 / zoom, -box.left / zoom, -box.top / zoom]
        shrunk = [affine_transform(outlines[part], to_picture) for part in members]
        brightness = shrink(full_size, zoom)
        picked = list(_pick_strokes(brightness, shrunk))
        if not picked:
            continue
        centers = np.array([center for _, center, _ in picked])
        on_map = centers * zoom + (box.left, box.top)
        turns = find_sheet_turns(city, on_map)
        crops = [
            _cut_out(brightness, alone, center, turn)
            for (_, center, alone), turn in zip(picked, turns)
        ]
        parts = members[[part for part, _, _ in picked]]
        found.append(Strokes(parts, on_map, np.array(crops, np.uint8)))
    return Strokes.joined(found)


def _pick_strokes(
    brightness: np.ndarray, outlines: list[Polygon]
) -> Iterator[tuple[int, np.ndarray, tuple[np.ndarray, int]]]:
    """Give the outline, the middle and the pixels of each stroke.

    The pixels are a picture with a number for each stroke, and this one's number.
    """
    tree = shapely.STRtree(outlines)
    known = np.zeros((0, 2))
    ink = brightness < INK_DARKNESS
    walls = np.zeros(ink.shape, np.uint8)
    rings = [np.round(ring).astype(np.int32) for shape in outlines for ring in ring_points(shape)]
    cv2.polylines(walls, rings, isClosed=True, color=1, thickness=WALL_PX)
    for some_ink in (ink, brightness < PALE_INK_DARKNESS, ink & (walls == 0)):
        _, strokes, stats, _ = cv2.connectedComponentsWithStats(as_bytes(some_ink), connectivity=8)
        left, top, width, height, area = stats.T
        length = np.maximum(width, height)
        fits = (length >= MARK_LENGTH[0]) & (length <= MARK_LENGTH[1])
        fits &= (area >= MARK_AREA[0]) & (area <= MARK_AREA[1])
        fits &= area <= MAX_FILL * width * height
        chosen = np.flatnonzero(fits)
        middles = np.c_[left + width / 2, top + height / 2][chosen]
        for place, outline in zip(*tree.query(shapely.points(middles), "intersects")):
            # Most strokes are found more than once.
            if np.any(np.abs(known - middles[place]).max(axis=1) < SAME_MARK_PX):
                continue
            known = np.vstack([known, middles[place]])
            yield outline, middles[place], (strokes, chosen[place])


def _cut_out(
    brightness: np.ndarray, pixels: tuple[np.ndarray, int], center: np.ndarray, turn: float
) -> list[np.ndarray]:
    """The stroke in the middle of two squares, turned the way its sheet was drawn."""
    x, y = np.round(center).astype(int)
    # Twice as wide as the square, to fill its corners after turning.
    left, top = max(x - CROP_PX, 0), max(y - CROP_PX, 0)
    where = slice(top, y + CROP_PX), slice(left, x + CROP_PX)
    darkness = np.clip((175 - brightness[where]) / 120, 0, 1).astype(np.float32)
    strokes, number = pixels
    alone = np.where(strokes[where] == number, darkness, 0)
    middle = center - (left, top)
    move = cv2.getRotationMatrix2D(middle.tolist(), -float(turn), 1)
    move[:, 2] += CROP_PX / 2 - middle
    return [cv2.warpAffine(layer, move, (CROP_PX, CROP_PX)) * 255 for layer in (darkness, alone)]


# ---- The network ----


class MansardReader(nn.Module):
    """Takes a stroke and the ink around it, 32 by 32 pixels. Gives scores for "no" and "yes"."""

    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = []
        channels = 2
        for wider in (16, 32, 64):
            layers += [nn.Conv2d(channels, wider, 3, padding=1), nn.GroupNorm(4, wider), nn.ReLU()]
            layers += [nn.Conv2d(wider, wider, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            channels = wider
        self.layers = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(channels * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        return self.layers(crops)


def halve(crops: np.ndarray) -> np.ndarray:
    """Crops at half size, as the network takes them. Its labels are stored this way too."""
    count, layers, height, width = crops.shape
    blocks = crops.reshape(count, layers, height // 2, 2, width // 2, 2)
    return blocks.mean(axis=(3, 5), dtype=np.float32).round().astype(np.uint8)


@torch.no_grad()
def score(network: MansardReader, crops: np.ndarray) -> np.ndarray:
    """The chance that each stroke is a ∧."""
    network.eval()
    batches = [crops[start : start + 2048] for start in range(0, len(crops), 2048)]
    scores = [network(torch.tensor(halve(batch)) / 255).softmax(1)[:, 1] for batch in batches]
    return torch.cat([torch.zeros(0), *scores]).numpy()


def _vary(crops: torch.Tensor) -> torch.Tensor:
    """Turn, slant, resize, move and lighten crops at random."""
    count = len(crops)
    angle = (torch.rand(count) * 2 - 1) * MAX_LEAN
    size = 0.8 + 0.45 * torch.rand(count)
    slant = (torch.rand(count) - 0.5) * 0.4
    cosine, sine = angle.cos() * size, angle.sin() * size
    shift = (torch.rand(count, 2) - 0.5) * 0.12
    top_row = torch.stack([cosine, slant * cosine - sine, shift[:, 0]], 1)
    bottom_row = torch.stack([sine, slant * sine + cosine, shift[:, 1]], 1)
    grid = functional.affine_grid(
        torch.stack([top_row, bottom_row], 1), crops.shape, align_corners=False
    )
    crops = functional.grid_sample(crops, grid, align_corners=False)
    crops = crops * (0.6 + 0.6 * torch.rand(count, 1, 1, 1))
    return crops + 0.05 * torch.rand(count, 1, 1, 1) * torch.randn_like(crops)


def train_network(
    crops: np.ndarray, is_mansard: np.ndarray, seed: int = 1, steps: int = TRAINING_STEPS
) -> MansardReader:
    """Train on crops of half size."""
    torch.manual_seed(seed)
    network = MansardReader()
    ready, answers = torch.tensor(crops) / 255, torch.tensor(is_mansard).long()
    # Show ∧ more often than it occurs, but not as often as everything else together.
    chance = (1 / torch.bincount(answers, minlength=2).float().sqrt())[answers]
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    network.train()
    for _ in range(steps):
        batch = torch.multinomial(chance, BATCH, replacement=True)
        guesses = network(_vary(ready[batch]))
        loss = functional.cross_entropy(guesses, answers[batch], label_smoothing=0.02)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network


def train_mansard_reader() -> None:
    """Train the network on the saved labels, and replace the saved one."""
    with np.load(MODEL_FOLDER / "labels.npz") as file:
        network = train_network(file["crops"], file["is_mansard"])
    torch.save(network.state_dict(), MODEL_FOLDER / "network.pt")


def load_network() -> MansardReader:
    network = MansardReader()
    network.load_state_dict(torch.load(MODEL_FOLDER / "network.pt", map_location="cpu"))
    return network


# ---- Reading the whole city ----


def has_number_inside(crop: np.ndarray) -> bool:
    """Whether another stroke, as large as a digit, stands between the legs of a ∧."""
    around, alone = crop
    dark = as_bytes(alone > 0.4 * alone.max())
    outlines, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(outlines, key=len, default=())
    if len(outline) < 4:
        return False
    # OpenCV refuses corners that are out of order, as they may be where a stroke is thin.
    hull = np.sort(cv2.convexHull(outline, returnPoints=False), axis=0)[::-1]
    hollows = cv2.convexityDefects(outline, hull)
    if hollows is None or not len(hollows):
        return False
    # The deepest hollow of a ∧ runs from foot to foot, and is deepest under its top.
    foot, other_foot, top, _ = max(hollows.reshape(-1, 4).tolist(), key=lambda hollow: hollow[3])
    corners = outline.reshape(-1, 2)[[top, foot, other_foot]].astype(float)
    corners = corners[0] + LEG_STRETCH * (corners - corners[0])
    between = np.zeros(alone.shape, np.uint8)
    cv2.fillConvexPoly(between, np.round(corners).astype(np.int32), 1)

    others = (around > 110) & (cv2.dilate(as_bytes(alone > 20), square(3)) == 0)
    _, strokes, stats, _ = cv2.connectedComponentsWithStats(as_bytes(others), connectivity=8)
    _, _, width, height, area = stats.T
    fill = area / (width * height)
    fits = (area > MIN_NUMBER_AREA) & (np.maximum(width, height) <= MAX_NUMBER_LENGTH)
    fits &= (fill > NUMBER_FILL[0]) & (fill < NUMBER_FILL[1])
    fits[0] = False  # everything that isn't ink
    return any(
        between[strokes == stroke].mean() > MIN_NUMBER_INSIDE for stroke in np.flatnonzero(fits)
    )


@dataclass
class MansardMark:
    center: tuple[float, float]  # in map pixels
    mansard: Mansard
    score: float


def _read_chunk(city: City, chunk: int) -> list[MansardMark]:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    outlines = [part.outline for part in load_traced_parts(city, chunk)]
    if not outlines:
        return []
    strokes = find_strokes(city, Box.around(outlines, WINDOW_MARGIN_PX), outlines)
    scores = score(load_network(), strokes.crops)
    return [
        MansardMark(
            center=tuple(strokes.center[row].tolist()),
            mansard=Mansard("wood", 2 if has_number_inside(strokes.crops[row]) else 1),
            score=float(scores[row]),
        )
        for row in np.flatnonzero(scores > MIN_SCORE)
    ]


def _marks_path(city: City) -> Path:
    return city.work / "mansards.pkl"


def load_mansard_marks(city: City) -> list[MansardMark]:
    return load_pickle(_marks_path(city)) if _marks_path(city).exists() else []


def read_mansards(city: City) -> None:
    """Find every ∧. This needs to know how the sheets were turned, or it would be a V or a >."""
    marks: list[MansardMark] = []
    if city.sheet_outlines:
        with Pool(PROCESSES) as pool:
            chunks = traced_chunks(city)
            found = pool.imap(partial(_read_chunk, city), chunks)
            for finished, some_marks in enumerate(found, start=1):
                marks += some_marks
                if finished % 50 == 0:
                    print(f"{finished} of {len(chunks)} windows, {len(marks)} marks", flush=True)
    save_pickle(marks, _marks_path(city))
    print(f"found {len(marks)} marks for French roofs")
