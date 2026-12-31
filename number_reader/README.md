# The number reader

Two small neural networks that read the story numbers on Sanborn maps, such as 2, 2½ or 3B. Every city in this repository uses them. They were trained only on Cambridge’s 1900 atlas. On [Somerville’s](../somerville/buildings/README.md), drawn the same year, they do as well on the numbers they find, but miss more of those that a line runs through.

| Path | What it is |
| --- | --- |
| `network1.pt`, `network2.pt` | The trained networks, as PyTorch weights. They have the same design but started training from different random values. Their scores are averaged. |
| `labels/` | The training examples, with one file for each atlas |

The code is in [`sanborn/reader.py`](../sanborn/reader.py).

## Labels

Each label is a small picture of ink cut from a map, with the right answer: a story number, or `none` for lettering, wall ticks and other marks. `labels/cambridge-1900.npz` has 3,029 of them. Claude read them from the map. A person reviewed a random 100 from the crops alone and questioned four. All four were right when checked against the map. The rest have not been checked by a person.

A file holds NumPy arrays with one entry per label:

| Array | Contents |
| --- | --- |
| `crops` | 84 by 84 pixel pictures at 5 cm per pixel, from 0 (blank) to 200 (darkest) |
| `label` | What it says, such as `2.5B`, or `none` |
| `wall_distance` | Pixels from the nearest wall of the building part |
| `part_area` | Area of the part in square pixels |
| `part` | A name for the part. Labels from one part are kept together when testing. |

To teach the networks another atlas, add a file in the same format. Training uses every file in the folder. The `figures` step makes all of these except `label` and names for `part`, but there is no tool yet for writing labels.

## Training

Run these from the top of the repository:

- `python -m sanborn test-training` trains one network without a fifth of the labeled parts, then reads those. In our run it got 363 of 381 numbers right (95%).
- `python -m sanborn train` replaces both networks. A new pair will give slightly different results.
