"""Say which dots are hydrants, and read the letter that gives a hydrant's type.

The reader is a small convolutional neural network, trained on dots from this atlas that were
labeled by eye. Two networks are trained from different random starts, and their scores averaged.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional

NOT_HYDRANT, UNKNOWN = "not", "unknown"
# The order matters: the trained networks give their scores in it.
CLASSES = [NOT_HYDRANT, UNKNOWN, "L", "B", "P"]
TYPES = {"L": "Lowry", "B": "Boston", "P": "Post"}  # from the printed key

INPUT = 70  # pixels across, half of hydrants.CROP
SEEDS = (1, 2)
TRAINING_STEPS = 900
BATCH = 96
LEARNING_RATE = 2e-3
MAX_TURN = math.radians(14)
MAX_SHIFT = 0.06  # of the crop's width

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class LetterReader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for before, after in ((1, 24), (24, 48), (48, 96), (96, 128)):
            layers += [nn.Conv2d(before, after, 3, padding=1), nn.BatchNorm2d(after), nn.ReLU()]
            layers += [nn.MaxPool2d(2)]
        self.look = nn.Sequential(*layers)
        # Keep where things are: a letter counts only next to the dot.
        self.decide = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 16, len(CLASSES))
        )

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        return self.decide(self.look(crops))


def prepare(crops: np.ndarray) -> torch.Tensor:
    """Ink from 0 to 1 whatever the color of the paper, at the size that the network reads."""
    ready = np.zeros((len(crops), 1, INPUT, INPUT), np.float32)
    for index, crop in enumerate(crops):
        small = cv2.resize(crop, (INPUT, INPUT), interpolation=cv2.INTER_AREA).astype(np.float32)
        paper, dark = np.percentile(small, 80), small[30:40, 30:40].mean()
        ready[index, 0] = np.clip((paper - small) / max(paper - dark, 30), 0, 1)
    return torch.from_numpy(ready).to(DEVICE)


def _vary(crops: torch.Tensor) -> torch.Tensor:
    count, device = len(crops), crops.device
    turn = (torch.rand(count, device=device) * 2 - 1) * MAX_TURN
    shift = (torch.rand(count, 2, device=device) * 2 - 1) * MAX_SHIFT
    scale = 1 + (torch.rand(count, device=device) - 0.5) * 0.16
    across = torch.stack([scale * turn.cos(), -scale * turn.sin(), shift[:, 0]], 1)
    down = torch.stack([scale * turn.sin(), scale * turn.cos(), shift[:, 1]], 1)
    grid = functional.affine_grid(torch.stack([across, down], 1), crops.shape, align_corners=False)
    varied = functional.grid_sample(crops, grid, padding_mode="border", align_corners=False)
    strength = 0.8 + 0.4 * torch.rand(count, 1, 1, 1, device=device)
    return (varied + 0.06 * torch.randn_like(varied)) * strength


def train(
    crops: np.ndarray, labels: np.ndarray, seed: int, steps: int = TRAINING_STEPS
) -> LetterReader:
    torch.manual_seed(seed)
    inputs = prepare(crops)
    answers = torch.tensor([CLASSES.index(label) for label in labels], device=DEVICE)
    counts = torch.bincount(answers, minlength=len(CLASSES)).float()
    weights = (1 / counts.clamp(min=10).sqrt())[answers]  # show the rare classes more often
    network = LetterReader().to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    for _ in range(steps):
        batch = torch.multinomial(weights, BATCH, replacement=True)
        scores = network(_vary(inputs[batch]))
        loss = functional.cross_entropy(scores, answers[batch], label_smoothing=0.05)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network.eval()


@torch.no_grad()
def score(networks: list[LetterReader], crops: np.ndarray) -> np.ndarray:
    """The chance of each class for each crop."""
    if not len(crops):
        return np.zeros((0, len(CLASSES)), np.float32)
    inputs = prepare(crops)
    parts = [inputs[start : start + 512] for start in range(0, len(inputs), 512)]
    chances = [torch.cat([network(part).softmax(1) for part in parts]) for network in networks]
    return torch.stack(chances).mean(0).cpu().numpy()


def save_networks(folder: Path, networks: list[LetterReader]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for seed, network in zip(SEEDS, networks):
        weights = {name: value.cpu() for name, value in network.state_dict().items()}
        torch.save(weights, folder / f"network{seed}.pt")


def load_networks(folder: Path) -> list[LetterReader]:
    networks = []
    for seed in SEEDS:
        network = LetterReader()
        network.load_state_dict(torch.load(folder / f"network{seed}.pt", weights_only=True))
        networks.append(network.to(DEVICE).eval())
    return networks
