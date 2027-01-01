"""Step 5: say which story number each cluster of ink is, or that it isn't one.

The reader is a small convolutional neural network trained on about 3,000 labeled clusters from
this atlas. General text recognition does badly here: the numbers are single hand-drawn digits,
turned to follow each building, among many other marks.

Two networks are trained from different random starts. Their scores are averaged, which is
steadier than either alone.

The networks and their training labels are in ``models/number_reader/``. Most cities share one
pair, which reads a cluster at any angle. Where config.json names the outlines of the atlas's
sheets, a second pair is used. Each cluster is first turned the way its sheet was drawn, which
makes it nearly upright, so these only have to tell apart numbers that lean a little. They also
know taller buildings.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .city import City, load_pickle, save_pickle
from .equals import is_upside_down, split_sides
from .figures import CROP_PX, STORED_SCALE, EqualsLabels, Figures
from .originals import find_sheet_turns
from .stories import Stories
from .trace import traced_chunks

SHARED_FOLDER = Path(__file__).parents[1] / "models" / "number_reader"
UPRIGHT_FOLDER = SHARED_FOLDER / "upright"

NOT_A_NUMBER = "none"
# The order matters: the trained networks give their scores in it.
CLASSES = [NOT_A_NUMBER, "1", "1.5", "2", "2.5", "3", "3.5", "4", "5", "6"]
CLASSES += ["1B", "1.5B", "2B", "2.5B", "3B", "3.5B", "4B", "5B", "4.5", "4.5B"]
TALL_CLASSES = ["6B", "7", "7B", "8", "8B"]

SEEDS = (1, 2)  # one network is trained from each
TRAINING_STEPS = 2200
BATCH = 128
LEARNING_RATE = 2e-3

# Each cluster is read at several angles, in radians, and the scores are averaged.
ALL_AROUND = tuple(2 * math.pi * turn / 6 for turn in range(6))
NEARLY_UPRIGHT = tuple(math.radians(degrees) for degrees in (-24, -12, 0, 12, 24))
LEVEL = tuple(math.radians(degrees) for degrees in (-10, -5, 0, 5, 10))
MAX_LEAN = math.radians(40)  # how far upright clusters are turned in training
FIRST_TRY_STEPS = 1200

CLUSTERS_AT_ONCE = 8192

MIN_STRICT_SCORE = 0.4  # for a number right by a wall or a box
MAX_PIECE_DISTANCE_PX = 42  # between the middles of a number and a piece of it
MIN_INK = 40  # of STORED_SCALE

# Where a side of a label such as 1=3 is, for `prepare_places`. Its real place says little.
SIDE_WALL_DISTANCE, SIDE_PART_AREA = 40, 40000
MIN_SIDE_SCORE = 0.5  # the least chance that both sides are numbers
# A 1 by itself looks a lot like a piece of wall, so less will do beside a clear second number.
MIN_LONE_ONE_SCORE, CLEAR_SIDE_SCORE = 0.08, 0.8

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass(frozen=True)
class Model:
    """A pair of trained networks, and what they expect."""

    folder: Path
    classes: list[str]
    angles: tuple[float, ...]  # to read each cluster at
    upright: bool  # turn each cluster with its sheet first

    def network_path(self, seed: int) -> Path:
        return self.folder / f"network{seed}.pt"

    def load(self, seed: int) -> NumberReader:
        network = NumberReader(len(self.classes)).to(DEVICE)
        network.load_state_dict(torch.load(self.network_path(seed), map_location=DEVICE))
        return network


SHARED = Model(SHARED_FOLDER, CLASSES, ALL_AROUND, upright=False)
UPRIGHT = Model(UPRIGHT_FOLDER, CLASSES + TALL_CLASSES, NEARLY_UPRIGHT, upright=True)


def model_for(city: City) -> Model:
    return UPRIGHT if city.sheet_outlines else SHARED


class NumberReader(nn.Module):
    """Takes a 42 by 42 pixel crop and two facts about where it is. Gives a score per class."""

    def __init__(self, class_count: int):
        super().__init__()
        layers: list[nn.Module] = []
        channels = 1
        for wider in (24, 48, 96, 128):
            for before in (channels, wider):
                layers += [
                    nn.Conv2d(before, wider, 3, padding=1),
                    nn.GroupNorm(8, wider),
                    nn.ReLU(),
                ]
            layers.append(nn.MaxPool2d(2))
            channels = wider
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(channels * 4 * 4 + 2, 192),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(192, class_count),
        )

    def forward(self, crops: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        features = functional.adaptive_avg_pool2d(self.features(crops), 4).flatten(1)
        return self.classifier(torch.cat([features, places], 1))


def prepare_crops(crops: np.ndarray) -> torch.Tensor:
    """Stored crops, at half size to make the network smaller and faster."""
    darkness = torch.tensor(crops)[:, None].float() / STORED_SCALE
    return functional.avg_pool2d(darkness, 2)


def prepare_places(wall_distance: np.ndarray, part_area: np.ndarray) -> torch.Tensor:
    """Where a cluster is, scaled to around -1 to 1. Story numbers are drawn close to a corner."""
    closeness = np.minimum(wall_distance, 60) / 30 - 1
    size = np.log(np.maximum(part_area, 100)) / 3 - 3
    return torch.tensor(np.c_[closeness, size], dtype=torch.float32)


def _turn(
    crops: torch.Tensor,
    angles: torch.Tensor,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Turn each crop by its own angle in radians, and optionally resize and move it."""
    count = len(crops)
    scale = torch.ones(count, device=crops.device) if scale is None else scale
    shift = torch.zeros(count, 2, device=crops.device) if shift is None else shift
    cosine, sine = angles.cos() * scale, angles.sin() * scale
    top_row = torch.stack([cosine, -sine, shift[:, 0]], 1)
    bottom_row = torch.stack([sine, cosine, shift[:, 1]], 1)
    grid = functional.affine_grid(
        torch.stack([top_row, bottom_row], 1), crops.shape, align_corners=False
    )
    return functional.grid_sample(crops, grid, align_corners=False)


def _vary(crops: torch.Tensor, max_turn: torch.Tensor | None) -> torch.Tensor:
    """Turn, resize, move, darken and roughen crops at random, so that no two batches match.

    Crops turn at most `max_turn` radians either way, or any amount if it is None.
    """
    count, device = len(crops), crops.device

    def per_crop() -> torch.Tensor:
        return torch.rand(count, 1, 1, 1, device=device)

    angles = torch.rand(count, device=device) * 2 * math.pi
    if max_turn is not None:
        angles = (angles / math.pi - 1) * max_turn
    scale = 1 + (torch.rand(count, device=device) - 0.5) * 0.3
    shift = (torch.rand(count, 2, device=device) - 0.5) * 0.1
    crops = _turn(crops, angles, scale, shift)
    crops = crops * (0.7 + 0.6 * per_crop())
    noise = 0.05 * per_crop() * torch.randn_like(crops)
    return (crops + noise).clamp(0, 1.2)


@torch.no_grad()
def score(
    network: NumberReader,
    crops: torch.Tensor,
    places: torch.Tensor,
    angles: tuple[float, ...] = ALL_AROUND,
) -> torch.Tensor:
    """The chance of each class for each crop, averaged over several turns of it."""
    network.eval()
    batches = []
    for some_crops, some_places in zip(crops.split(2048), places.split(2048)):
        some_crops, some_places = some_crops.to(DEVICE), some_places.to(DEVICE)
        total = 0
        for angle in angles:
            turns = torch.full((len(some_crops),), angle, device=DEVICE)
            total = total + network(_turn(some_crops, turns), some_places).softmax(1)
        batches.append(total.cpu() / len(angles))
    return torch.cat(batches)


# ---- Training ----


@dataclass
class Labels:
    """Clusters of ink with the right answer for each, read from the map."""

    crops: torch.Tensor
    places: torch.Tensor
    answers: torch.Tensor  # positions in CLASSES
    parts: np.ndarray  # the building part each came from

    @classmethod
    def load(cls, folder: Path = SHARED_FOLDER) -> Labels:
        """Every label from every atlas. The labels folder has one file for each."""
        paths = sorted((folder / "labels").glob("*.npz"))
        return cls.joined([cls._load_atlas(path) for path in paths])

    @classmethod
    def joined(cls, atlases: list[Labels]) -> Labels:
        return cls(
            torch.cat([labels.crops for labels in atlases]),
            torch.cat([labels.places for labels in atlases]),
            torch.cat([labels.answers for labels in atlases]),
            np.concatenate([labels.parts for labels in atlases]),
        )

    @classmethod
    def _load_atlas(cls, path: Path) -> Labels:
        with np.load(path) as file:
            crops = prepare_crops(file["crops"])
            if "sheet_turn" in file:
                crops = turn_with_sheets(crops, file["sheet_turn"])
            return cls(
                crops,
                prepare_places(file["wall_distance"], file["part_area"]),
                torch.tensor([UPRIGHT.classes.index(label) for label in file["label"]]),
                # Two atlases may use the same names for their parts.
                np.array([f"{path.stem} {part}" for part in file["part"]]),
            )

    def __len__(self) -> int:
        return len(self.answers)

    def only(self, chosen: np.ndarray) -> Labels:
        keep = torch.tensor(chosen)
        return Labels(self.crops[keep], self.places[keep], self.answers[keep], self.parts[chosen])


def _train_network(
    labels: Labels,
    seed: int,
    class_count: int = len(CLASSES),
    max_turns: torch.Tensor | None = None,  # one for each label, in radians
    steps: int = TRAINING_STEPS,
) -> NumberReader:
    torch.manual_seed(seed)
    network = NumberReader(class_count).to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    # Show rare numbers more often than they occur, but not so often that they are learned by
    # heart. Marks that aren't numbers vary the most, so they get extra turns too.
    counts = torch.bincount(labels.answers, minlength=class_count).float()
    chance = (1 / counts.clamp(min=1).sqrt())[labels.answers]
    chance[labels.answers == CLASSES.index(NOT_A_NUMBER)] *= 3

    crops, places = labels.crops.to(DEVICE), labels.places.to(DEVICE)
    answers = labels.answers.to(DEVICE)
    network.train()
    max_turns = None if max_turns is None else max_turns.to(DEVICE)
    for _ in range(steps):
        batch = torch.multinomial(chance, BATCH, replacement=True).to(DEVICE)
        varied = _vary(crops[batch], None if max_turns is None else max_turns[batch])
        guesses = network(varied, places[batch])
        loss = functional.cross_entropy(guesses, answers[batch], label_smoothing=0.03)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network


def train_readers() -> None:
    """Train the shared networks on every shared label, and replace the saved ones."""
    labels = Labels.load()
    for seed in SEEDS:
        network = _train_network(labels, seed)
        torch.save(network.state_dict(), SHARED.network_path(seed))
        print(f"trained network {seed} of {len(SEEDS)}")


def train_upright_readers() -> None:
    """Train the networks for clusters that were turned with their sheets.

    The shared labels help too, but nobody noted how their sheets were turned. So a first network
    learns from the upright labels alone, and finds the angle at which it best sees the right
    answer in each of the others.
    """
    upright, shared = Labels.load(UPRIGHT_FOLDER), Labels.load()
    class_count = len(UPRIGHT.classes)
    leans = torch.full((len(upright),), MAX_LEAN)
    first = _train_network(upright, SEEDS[0], class_count, leans, FIRST_TRY_STEPS)

    angles = [math.radians(degrees) for degrees in range(0, 360, 15)]
    right_answer = torch.arange(len(shared)), shared.answers
    sureness = [score(first, shared.crops, shared.places, (a,))[right_answer] for a in angles]
    best = torch.tensor(angles)[torch.stack(sureness, 1).argmax(1)]
    shared.crops = _turn_all(shared.crops, best)
    # Marks that aren't numbers have no right way up.
    is_mark = shared.answers == CLASSES.index(NOT_A_NUMBER)
    max_turns = torch.cat([torch.where(is_mark, math.pi, MAX_LEAN), leans])

    labels = Labels.joined([shared, upright])
    UPRIGHT_FOLDER.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        network = _train_network(labels, seed, class_count, max_turns)
        torch.save(network.state_dict(), UPRIGHT.network_path(seed))
        print(f"trained upright network {seed} of {len(SEEDS)}")


def test_training() -> None:
    """Train without a fifth of the labeled parts, then report how many of those it reads right."""
    labels = Labels.load()
    parts = sorted(set(labels.parts))
    random.Random(7).shuffle(parts)
    held_out = np.isin(labels.parts, parts[: len(parts) // 5])
    network = _train_network(labels.only(~held_out), seed=1)

    test = labels.only(held_out)
    confidence, guesses = score(network, test.crops, test.places).max(1)
    right = guesses == test.answers
    is_number = test.answers != CLASSES.index(NOT_A_NUMBER)
    sure = confidence > 0.8
    print(f"held out {len(test)} clusters of ink")
    print(f"numbers read right: {(right & is_number).sum()} of {is_number.sum()}")
    print(f"other marks spotted: {(right & ~is_number).sum()} of {(~is_number).sum()}")
    print(f"right when over 0.8 sure: {(right & sure).sum()} of {sure.sum()}")


# ---- Reading the whole city ----


@dataclass
class Readings:
    """What the networks made of every cluster of ink. All arrays have one entry per cluster."""

    chunk: np.ndarray
    part: np.ndarray  # the part's place in its chunk's list
    center: np.ndarray  # (x, y) in map pixels
    scores: np.ndarray  # one column for each of the model's classes

    @classmethod
    def load(cls, city: City) -> Readings:
        with np.load(city.work / "readings.npz") as file:
            return cls(**file)

    @classmethod
    def joined(cls, groups: list[Readings]) -> Readings:
        return cls(
            *(
                np.concatenate([getattr(group, field.name) for group in groups])
                for field in fields(cls)
            )
        )


def turn_with_sheets(crops: torch.Tensor, sheet_turns: np.ndarray) -> torch.Tensor:
    """Turn each crop back to how its sheet was drawn. Turns are in degrees counterclockwise."""
    return _turn_all(crops, torch.tensor(np.radians(-sheet_turns), dtype=torch.float32))


def _turn_all(crops: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    batches = zip(crops.split(2048), angles.split(2048))
    return torch.cat([_turn(some.to(DEVICE), turns.to(DEVICE)).cpu() for some, turns in batches])


def _silence(readings: Readings, clusters: np.ndarray) -> None:
    """Say that some clusters are not numbers."""
    readings.scores[clusters] = 0
    readings.scores[clusters, 0] = 1


def _silence_doubtful(readings: Readings, strict: np.ndarray) -> None:
    """Be strict with clusters found right by a wall or a box. Most are bits of those.

    A 1 there is most likely a dash or a tick, so it never counts.
    """
    numbers = readings.scores[:, 1:]
    is_one = numbers.argmax(axis=1) == CLASSES.index("1") - 1
    _silence(readings, strict & (is_one | (numbers.max(axis=1) < MIN_STRICT_SCORE)))


def _silence_needless(readings: Readings, second_choice: np.ndarray) -> None:
    """Some clusters only count in parts where the others hold no number."""
    _, owner = np.unique(np.c_[readings.chunk, readings.part], axis=0, return_inverse=True)
    has_number = np.zeros(owner.max(initial=-1) + 1, bool)
    has_number[owner[~second_choice & (readings.scores[:, 0] < 0.5)]] = True
    _silence(readings, second_choice & has_number[owner])


def _silence_pieces(readings: Readings, crops: np.ndarray, zoom: np.ndarray) -> None:
    """Where a whole cluster reads as a number, such as 3B, ignore the 3 that was cut from it."""
    ink = crops > MIN_INK
    size = ink.sum(axis=(1, 2))
    is_number = readings.scores[:, 0] < 0.5
    silent = np.zeros(len(crops), bool)
    _, owner = np.unique(np.c_[readings.chunk, readings.part], axis=0, return_inverse=True)
    order = np.argsort(owner, kind="stable")
    for members in np.split(order, np.flatnonzero(np.diff(owner[order])) + 1):
        for whole in members[is_number[members]]:
            moves = readings.center[members] - readings.center[whole]
            moves = np.round(moves / zoom[whole]).astype(int)
            near = np.abs(moves).max(axis=1) < MAX_PIECE_DISTANCE_PX
            smaller = size[whole] > size[members] * 1.15
            for piece, move in zip(members[near & smaller], moves[near & smaller]):
                rows, columns = np.nonzero(ink[piece])
                rows, columns = rows + move[1], columns + move[0]
                fits = (np.minimum(rows, columns) >= 0) & (np.maximum(rows, columns) < CROP_PX)
                if ink[whole][rows[fits], columns[fits]].sum() > 0.8 * len(rows):
                    silent[piece] = True
    _silence(readings, silent)


@dataclass
class EqualsReading:
    """A label such as 1=3: one story that is as tall as three."""

    chunk: int
    part: int
    center: tuple[float, float]  # in map pixels
    stories: Stories
    as_tall_as: Stories
    score: float


def _equals_path(city: City) -> Path:
    return city.work / "equals.pkl"


def load_equals(city: City) -> list[EqualsReading]:
    return load_pickle(_equals_path(city)) if _equals_path(city).exists() else []


def cut_sides(labels: EqualsLabels, sheet_turns: np.ndarray) -> np.ndarray:
    """The left and right side of each label, right way up and ready to read."""
    sides = np.zeros((len(labels.part), 2, CROP_PX, CROP_PX), np.uint8)
    for row, (strip, angle, turn) in enumerate(zip(labels.strips, labels.angle, sheet_turns)):
        strip = np.rot90(strip, 2) if is_upside_down(angle, turn) else strip
        left_and_right = split_sides(strip.astype(np.float32) / STORED_SCALE, CROP_PX)
        sides[row] = np.round(np.multiply(left_and_right, STORED_SCALE))
    return sides


def read_sides(sides: np.ndarray) -> list[tuple[str, str, float] | None]:
    """Both numbers of each label, and how sure it is that they are numbers.

    The second is always larger, so the best pair for which that holds wins.
    """
    if not len(sides):
        return []
    crops = prepare_crops(sides.reshape(-1, CROP_PX, CROP_PX))
    places = prepare_places(
        np.full(len(crops), SIDE_WALL_DISTANCE), np.full(len(crops), SIDE_PART_AREA)
    )
    total = sum(score(UPRIGHT.load(seed), crops, places, LEVEL) for seed in SEEDS)
    scores = (total / len(SEEDS)).numpy().reshape(len(sides), 2, -1)
    numbers = UPRIGHT.classes[1:]
    count = np.array([Stories.parse(number).count for number in numbers])
    is_larger = count[None, :] > count[:, None]
    readings = []
    for left, right in scores:
        sureness = float(min(1 - left[0], 1 - right[0]))
        pair = np.where(is_larger, np.outer(left[1:], right[1:]), 0)
        low, high = np.unravel_index(pair.argmax(), pair.shape)
        is_label = sureness > MIN_SIDE_SCORE
        if numbers[left[1:].argmax()] == "1" and 1 - right[0] > CLEAR_SIDE_SCORE:
            is_label |= sureness > MIN_LONE_ONE_SCORE
        readings.append((numbers[low], numbers[high], sureness) if is_label else None)
    return readings


def _read_equals(city: City, chunks: list[int]) -> None:
    # Chunks without any buildings, such as open water, have no file of labels.
    chunks = [chunk for chunk in chunks if EqualsLabels.exist(city, chunk)]
    groups = [EqualsLabels.load(city, chunk) for chunk in chunks]
    labels = EqualsLabels.joined(groups)
    chunk_of = np.repeat(chunks, [len(group.part) for group in groups])
    sides = cut_sides(labels, find_sheet_turns(city, labels.center))
    found = [
        EqualsReading(
            chunk=int(chunk_of[row]),
            part=int(labels.part[row]),
            center=tuple(labels.center[row].tolist()),
            stories=Stories.parse(reading[0]),
            as_tall_as=Stories.parse(reading[1]),
            score=reading[2],
        )
        for row, reading in enumerate(read_sides(sides))
        if reading
    ]
    save_pickle(found, _equals_path(city))
    print(f"read {len(found)} labels such as 1=3")


def _groups(city: City) -> Iterator[list[tuple[int, Figures]]]:
    """The clusters of a few chunks at a time. All of a city's crops would fill the memory."""
    group: list[tuple[int, Figures]] = []
    for chunk in traced_chunks(city):
        group.append((chunk, Figures.load(city, chunk)))
        if sum(len(figures.part) for _, figures in group) >= CLUSTERS_AT_ONCE:
            yield group
            group = []
    if group:
        yield group


def _read_group(
    city: City, model: Model, networks: list[NumberReader], group: list[tuple[int, Figures]]
) -> Readings:
    """Read the clusters of some chunks. Nothing here depends on parts in other chunks."""
    figures = [some for _, some in group]
    crops = np.concatenate([some.crops for some in figures])
    places = prepare_places(
        np.concatenate([some.wall_distance for some in figures]),
        np.concatenate([some.part_area for some in figures]),
    )
    centers = np.concatenate([some.center for some in figures])
    ready = prepare_crops(crops)
    if model.upright:
        ready = turn_with_sheets(ready, find_sheet_turns(city, centers))
    scores = sum(score(network, ready, places, model.angles).numpy() for network in networks)
    readings = Readings(
        chunk=np.repeat([chunk for chunk, _ in group], [len(some.part) for some in figures]),
        part=np.concatenate([some.part for some in figures]),
        center=centers,
        scores=scores / len(networks),
    )
    if city.crowded:
        _silence_doubtful(readings, np.concatenate([some.strict for some in figures]))
        _silence_needless(readings, np.concatenate([some.second_choice for some in figures]))
        _silence_pieces(readings, crops, np.concatenate([some.zoom for some in figures]))
    return readings


def read_city(city: City) -> None:
    model = model_for(city)
    networks = [model.load(seed) for seed in SEEDS]
    readings = Readings.joined([_read_group(city, model, networks, some) for some in _groups(city)])
    if city.crowded and model.upright:
        _read_equals(city, traced_chunks(city))
    # `build` takes this file as the sign that reading is done, so it comes last.
    np.savez(city.work / "readings.npz", **vars(readings))
    numbers = (readings.scores.argmax(axis=1) != CLASSES.index(NOT_A_NUMBER)).sum()
    print(f"read {numbers} numbers among {len(readings.part)} clusters of ink")
