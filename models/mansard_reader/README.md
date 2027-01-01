# Mansard Reader

A small neural network that finds `∧`, the mark for a French (mansard) roof of wood. Step 6 of [`buildings`](../../buildings/README.md) uses it, in cities whose `config.json` names their `sheet_outlines`.

| File | Contents |
| --- | --- |
| `network.pt` | The trained network |
| `labels.npz` | 11,690 strokes of ink from Boston (1895-1900). 1,690 of them are a `∧` |

Claude labeled the strokes, by looking at enlarged crops. No person has checked them.

## How Well It Works

None of this ink was used for training:

| Where | Marks found | False alarms |
| --- | --- | --- |
| The 20 blocks in `atlases/boston/test-blocks.json` | 75 of 76 marked buildings | 1 of about 404 unmarked buildings |
| 12 other places in seven of the eight volumes, 180 m wide | 136 of 137 marks | 3 |

- The test blocks list 409 buildings without a mark. The network found one on six of those. Five turned out to have a mark that the list had missed, or that belongs to a house traced together with its neighbor.
- In the 12 places, the marks were listed with the help of an earlier version of the network. Only three places were also searched by eye, so a few marks may be missing from the count.

A run over downtown and South Boston found 6,409 marks. In a random sample of 204, Claude judged 198 to be right. Some of that area was used for training.

## Weak Spots

- **Iron roofs (`△`) are not read by the network.** A search of all of Boston for closed triangles found only 34, nearly all on large downtown buildings and the Hotel Vendome. They are listed in `atlases/boston/buildings/data/mansards_by_eye.json` instead. A △ that touches a wall or a letter may have been missed.
- **Any number inside a `∧` counts as a 2.** This is a simple rule about the size of the ink, not the network, and it was fitted to the 13 such marks that we saw downtown. It finds 12 of them. One of those holds a 3. How well it does elsewhere isn't known.
- Most false alarms are letters, such as the A of `A.S.`, or an `x` or a 1 beside other lines.
- A mark that runs into other ink can be missed.

## Training

```sh
python -m buildings train-mansards
```

`labels.npz` has one entry per stroke in each array:

| Array | Contents |
| --- | --- |
| `crops` | Two `32 × 32` images at 10 cm/pixel: all the ink around the stroke, and the stroke alone. Values run from `0` (blank) to `255`. They are turned the way the sheet was drawn. |
| `is_mansard` | Whether it is a `∧` |
| `center` | Its position on the joined Boston map, in pixels of 5 cm |
