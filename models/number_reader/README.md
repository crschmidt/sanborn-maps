# Story-Number Reader Model

This folder holds the shared PyTorch neural networks and training datasets used by [`buildings/reader.py`](../../buildings/reader.py) to read hand-lettered story numbers (such as `2`, `2½`, `3B`, or `none` for non-number ink) from Sanborn maps.

## Contents

| Path | Description |
| --- | --- |
| `network1.pt`, `network2.pt` | The shared pair, used by most cities. Two identically structured CNNs trained from different random seeds. At inference time their class probabilities are averaged for steadier predictions. |
| `labels/cambridge-1900.npz` | 3,029 labeled ink crops from Cambridge (1900). |
| `labels/eau-claire-1883.npz` | 1,279 labeled ink crops from Eau Claire (1883). |
| `upright/` | A second pair, and 3,034 labeled crops from Boston (1895-1900). 405 of them are the two sides of labels such as `1=3`, or of marks that only look like one. Used by cities whose `config.json` names their `sheet_outlines`. |

Labels were read from the maps with Claude. For Cambridge, a human audited 100 random crops and questioned 4; all 4 proved correct against the full map. The remaining labels have not been audited by a human.

## The Upright Pair

The shared pair reads a crop at six angles all the way around. That makes `6` and `9`, or `2` and a sideways `N`, hard to tell apart. The upright pair gets crops that were first turned back to how their sheet was drawn, and reads them at five angles within 24° of that. It also has classes for `6B`, `7`, `7B`, `8` and `8B`.

It was trained on the Boston labels and on all the shared ones. Nobody noted the sheets' turns for those, so a first network, trained on Boston alone, finds the angle at which each looks most like its label.

On 481 Boston buildings that Claude marked by eye, in 20 blocks kept out of training, the whole process got this many story counts right. The first two rows are from before the other changes for Boston:

| Reader | Stories right |
| --- | --- |
| Shared pair, Somerville's color limits | 334 of 469 |
| Shared pair, Boston's color limits | 371 |
| Upright pair, with the settings for a `crowded` city | 432 |

Most misses are downtown.

**Numbers above 8 have no class** and have to be corrected by hand. We tried to add them. Downtown has too few to learn from, so we trained a network on made-up ones: a turned `6` for `9`, and a `1` beside another number for `10` to `19`. Then we looked at its 588 surest finds. Only 16 were real. The rest were `1=2`, `No 4`, `1ST`, `125'`, numbers of factory buildings, and words.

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
| `sheet_turn` | Only in `upright/`: how far the crop's sheet was turned on the map, in degrees counterclockwise. |
| `part` | Identifier for the building part so all crops from one part stay in the same train/validation split. |

Training automatically loads every `.npz` file in `labels/`. The `buildings figures` step extracts all fields except `label` and `part` names, though there is not yet a dedicated CLI tool for authoring new label files.

## Training and Evaluation

Run from the repository root (uses Apple Silicon MPS automatically if available, otherwise CPU):

```sh
# Fixed-seed 80/20 holdout check: trains on 80% of parts and evaluates on the remaining 20%
python -m buildings test-training

# Retrains both ensemble members and overwrites network1.pt and network2.pt
python -m buildings train

# The same for the upright pair (about 4 minutes)
python -m buildings train-upright
```

In our run, `test-training` got 425 of 459 numbers right (93%).

Because training uses random initialization and augmentation (rotations so numbers can be read at any orientation), retraining produces slightly different weights.
