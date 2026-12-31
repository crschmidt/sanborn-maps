"""Step 5: say which story number each cluster of ink is, or that it isn't one.

The reader is a small convolutional neural network trained on about 3,000 labeled clusters from
this atlas. General text recognition does badly here: the numbers are single hand-drawn digits,
turned to follow each building, among many other marks.

Two networks are trained from different random starts. Their scores are averaged, which is
steadier than either alone.

The networks and their training labels are shared by every city, in ``models/number_reader/``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .city import City
from .figures import STORED_SCALE, Figures
from .trace import traced_chunks

SHARED_FOLDER = Path(__file__).parents[1] / "models" / "number_reader"
LABELS_FOLDER = SHARED_FOLDER / "labels"

NOT_A_NUMBER = "none"
# The order matters: the trained networks give their scores in it.
CLASSES = [NOT_A_NUMBER, "1", "1.5", "2", "2.5", "3", "3.5", "4", "5", "6"]
CLASSES += ["1B", "1.5B", "2B", "2.5B", "3B", "3.5B", "4B", "5B", "4.5", "4.5B"]

SEEDS = (1, 2)  # one network is trained from each
TRAINING_STEPS = 2200
BATCH = 128
LEARNING_RATE = 2e-3
TURNS = 6  # each cluster is read this many times, turned a little further each time

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class NumberReader(nn.Module):
    """Takes a 42 by 42 pixel crop and two facts about where it is. Gives a score per class."""

    def __init__(self):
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
            nn.Linear(192, len(CLASSES)),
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


def _vary(crops: torch.Tensor) -> torch.Tensor:
    """Turn, resize, move, darken and roughen crops at random, so that no two batches match."""
    count, device = len(crops), crops.device

    def per_crop() -> torch.Tensor:
        return torch.rand(count, 1, 1, 1, device=device)

    angles = torch.rand(count, device=device) * 2 * math.pi
    scale = 1 + (torch.rand(count, device=device) - 0.5) * 0.3
    shift = (torch.rand(count, 2, device=device) - 0.5) * 0.1
    crops = _turn(crops, angles, scale, shift)
    crops = crops * (0.7 + 0.6 * per_crop())
    noise = 0.05 * per_crop() * torch.randn_like(crops)
    return (crops + noise).clamp(0, 1.2)


@torch.no_grad()
def score(network: NumberReader, crops: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """The chance of each class for each crop, averaged over several turns of it."""
    network.eval()
    batches = []
    for some_crops, some_places in zip(crops.split(2048), places.split(2048)):
        some_crops, some_places = some_crops.to(DEVICE), some_places.to(DEVICE)
        total = 0
        for turn in range(TURNS):
            angle = torch.full((len(some_crops),), 2 * math.pi * turn / TURNS, device=DEVICE)
            total = total + network(_turn(some_crops, angle), some_places).softmax(1)
        batches.append(total.cpu() / TURNS)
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
    def load(cls) -> Labels:
        """Every label from every atlas. The labels folder has one file for each."""
        atlases = [cls._load_atlas(path) for path in sorted(LABELS_FOLDER.glob("*.npz"))]
        return cls(
            torch.cat([labels.crops for labels in atlases]),
            torch.cat([labels.places for labels in atlases]),
            torch.cat([labels.answers for labels in atlases]),
            np.concatenate([labels.parts for labels in atlases]),
        )

    @classmethod
    def _load_atlas(cls, path: Path) -> Labels:
        with np.load(path) as file:
            return cls(
                prepare_crops(file["crops"]),
                prepare_places(file["wall_distance"], file["part_area"]),
                torch.tensor([CLASSES.index(label) for label in file["label"]]),
                # Two atlases may use the same names for their parts.
                np.array([f"{path.stem} {part}" for part in file["part"]]),
            )

    def __len__(self) -> int:
        return len(self.answers)

    def only(self, chosen: np.ndarray) -> Labels:
        keep = torch.tensor(chosen)
        return Labels(self.crops[keep], self.places[keep], self.answers[keep], self.parts[chosen])


def _train_network(labels: Labels, seed: int) -> NumberReader:
    torch.manual_seed(seed)
    network = NumberReader().to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LEARNING_RATE, total_steps=TRAINING_STEPS
    )
    # Show rare numbers more often than they occur, but not so often that they are learned by
    # heart. Marks that aren't numbers vary the most, so they get extra turns too.
    counts = torch.bincount(labels.answers, minlength=len(CLASSES)).float()
    chance = (1 / counts.clamp(min=1).sqrt())[labels.answers]
    chance[labels.answers == CLASSES.index(NOT_A_NUMBER)] *= 3

    crops, places = labels.crops.to(DEVICE), labels.places.to(DEVICE)
    answers = labels.answers.to(DEVICE)
    network.train()
    for _ in range(TRAINING_STEPS):
        batch = torch.multinomial(chance, BATCH, replacement=True).to(DEVICE)
        guesses = network(_vary(crops[batch]), places[batch])
        loss = functional.cross_entropy(guesses, answers[batch], label_smoothing=0.03)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network


def _network_path(seed: int) -> Path:
    return SHARED_FOLDER / f"network{seed}.pt"


def train_readers() -> None:
    """Train the networks on every label, and replace the saved ones."""
    labels = Labels.load()
    for seed in SEEDS:
        network = _train_network(labels, seed)
        torch.save(network.state_dict(), _network_path(seed))
        print(f"trained network {seed} of {len(SEEDS)}")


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
    scores: np.ndarray  # one column per entry in CLASSES

    @classmethod
    def load(cls, city: City) -> Readings:
        with np.load(city.work / "readings.npz") as file:
            return cls(**file)


def read_city(city: City) -> None:
    chunks = traced_chunks(city)
    figures = [Figures.load(city, chunk) for chunk in chunks]
    crops = np.concatenate([group.crops for group in figures])
    places = prepare_places(
        np.concatenate([group.wall_distance for group in figures]),
        np.concatenate([group.part_area for group in figures]),
    )
    scores = np.zeros((len(crops), len(CLASSES)), np.float32)
    for seed in SEEDS:
        network = NumberReader().to(DEVICE)
        network.load_state_dict(torch.load(_network_path(seed), map_location=DEVICE))
        # Preparing all of the crops at once would take too much memory.
        for start in range(0, len(crops), 8192):
            some = slice(start, start + 8192)
            scores[some] += score(network, prepare_crops(crops[some]), places[some]).numpy()
    np.savez(
        city.work / "readings.npz",
        chunk=np.repeat(chunks, [len(group.part) for group in figures]),
        part=np.concatenate([group.part for group in figures]),
        center=np.concatenate([group.center for group in figures]),
        scores=scores / len(SEEDS),
    )
    numbers = (scores.argmax(axis=1) != CLASSES.index(NOT_A_NUMBER)).sum()
    print(f"read {numbers} numbers among {len(crops)} clusters of ink")
