# The number reader

Two small neural networks that read the story numbers on Sanborn maps, such as 2, 2½ or 3B. Every city in this repository uses them. They were trained on the 1900 atlas of Cambridge and the 1883 atlas of [Eau Claire](../eau-claire/buildings/README.md).

The published data for Cambridge and [Somerville](../somerville/buildings/README.md) was made with an earlier pair, trained only on Cambridge. On Somerville, the new pair gives the same answer for 98.8% of the numbers the earlier pair read. Of 1,459 harder ones that Claude read by eye, it gets 96 right, and the earlier pair got 27.

| Path | What it is |
| --- | --- |
| `network1.pt`, `network2.pt` | The trained networks, as PyTorch weights. They have the same design but started training from different random values. Their scores are averaged. |
| `labels/` | The training examples, with one file for each atlas |

The code is in [`sanborn/reader.py`](../sanborn/reader.py).

## Labels

Each label is a small picture of ink cut from a map, with the right answer: a story number, or `none` for lettering, wall ticks and other marks. `labels/cambridge-1900.npz` has 3,029 of them. Claude read them from the map. A person reviewed a random 100 from the crops alone and questioned four. All four were right when checked against the map. The rest have not been checked by a person. `labels/eau-claire-1883.npz` has 1,279 more, also read by Claude and not checked by a person.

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

- `python -m sanborn test-training` trains one network without a fifth of the labeled parts, then reads those. In our run it got 425 of 459 numbers right (93%).
- `python -m sanborn train` replaces both networks. A new pair will give slightly different results.
