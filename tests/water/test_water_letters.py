"""The saved networks still read the dots that they were trained on."""

from pathlib import Path

import numpy as np

import water.letters
from water.letters import CLASSES, load_networks, prepare, score

MODEL = Path(water.letters.__file__).parent / "model"


def test_the_saved_networks_read_their_labels():
    with np.load(MODEL / "labels.npz") as saved:
        crops, labels = saved["crops"][::10], saved["label"][::10]
    read = np.array(CLASSES)[score(load_networks(MODEL), crops).argmax(1)]
    assert (read == labels).mean() > 0.95


def test_the_paper_does_not_matter():
    crop = np.full((140, 140), 240, np.uint8)
    crop[50:90, 50:90] = 40
    light, dark = prepare(np.array([crop, (crop * 0.7).astype(np.uint8)])).cpu().numpy()
    assert np.abs(light - dark).max() < 0.05
