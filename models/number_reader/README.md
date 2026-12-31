# Story-Number Reader Model

This folder holds the shared PyTorch neural networks and training datasets used by [`buildings/reader.py`](../../buildings/reader.py) to read hand-lettered story numbers (such as `2`, `2½`, `3B`, or `none` for non-number ink) from Sanborn maps.

## Contents

| Path | Description |
| --- | --- |
| `network1.pt`, `network2.pt` | Two identically structured CNNs trained from different random seeds. At inference time their class probabilities are averaged for steadier predictions. |
| `labels/cambridge-1900.npz` | 3,029 labeled ink crops from Cambridge (1900). |
| `labels/eau-claire-1883.npz` | 1,279 labeled ink crops from Eau Claire (1883). |

Labels were read from the maps with Claude. For Cambridge, a human audited 100 random crops and questioned 4; all 4 proved correct against the full map. The remaining labels have not been audited by a human.

## Which Data Used Which Networks

The published data for Cambridge and Somerville was made with an earlier pair, trained only on Cambridge. Eau Claire's was made with these. Rebuilding the older two will not give exactly the published numbers:

- **Cambridge:** the story count changes on 487 of 35,396 parts, and the total floor area by 0.1%.
- **Somerville:** the networks agree on 98.8% of the numbers the earlier pair read. Of 1,459 harder ones that Claude read by eye, this pair gets 96 right and the earlier pair got 27.

## Label File Format

Each `.npz` file in `labels/` stores aligned NumPy arrays with one entry per candidate ink crop:

| Array | Contents |
| --- | --- |
| `crops` | `84 × 84` grayscale images at 5 cm/pixel, values `0` (blank) to `200` (darkest ink). |
| `label` | Target class string (e.g. `2.5B`, `1`, `none`). |
| `wall_distance` | Distance in pixels from the nearest wall of the building part. |
| `part_area` | Area of the enclosing building part in square pixels. |
| `part` | Identifier for the building part so all crops from one part stay in the same train/validation split. |

Training automatically loads every `.npz` file in `labels/`. The `buildings figures` step extracts all fields except `label` and `part` names, though there is not yet a dedicated CLI tool for authoring new label files.

## Training and Evaluation

Run from the repository root (uses Apple Silicon MPS automatically if available, otherwise CPU):

```sh
# Fixed-seed 80/20 holdout check: trains on 80% of parts and evaluates on the remaining 20%
python -m buildings test-training

# Retrains both ensemble members and overwrites network1.pt and network2.pt
python -m buildings train
```

In our run, `test-training` got 425 of 459 numbers right (93%).

Because training uses random initialization and augmentation (rotations so numbers can be read at any orientation), retraining produces slightly different weights.
