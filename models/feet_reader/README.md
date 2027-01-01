# Feet Reader

A small neural network that reads heights written in feet, such as `47'` and `135'`. Step 7 of [`buildings`](../../buildings/README.md) uses it, in `crowded` cities whose `config.json` names their `sheet_outlines`.

| File | Contents |
| --- | --- |
| `network.pt` | The trained network |
| `labels.npz` | 5,257 crops from Boston (1895-1900). 1,755 of them show a height |

Claude labeled the crops, by looking at contact sheets. No person has checked them. Heights of chimneys, towers and steeples, and lengths of hose, count as "no height" where the crop shows the word.

## How Well It Works

`assemble` uses a reading with a score of at least 0.9, if it is likely for the building. None of these places were used for training, but the limits were set after looking at some of them:

| Where | Printed heights | Used and right | Used and wrong | Not used |
| --- | --- | --- | --- | --- |
| 10 places downtown, 75 m wide, searched by eye | 53 | 38 | 0 | 15 |
| The 20 blocks in `atlases/boston/test-blocks.json` | 44 | 29 | 0 | 15 |

- The test blocks list 40 heights. The network found four more, and all four are on the map.
- In 180 clear readings away from the training labels, Claude found one that was wrong (`41'` read as 47) and one that was doubtful. In 48 finished buildings there, every height was right.

## Weak Spots

- **Last digits of 1.** `41'` and `71'` are rare, so there were few to learn from. Most other numbers that were read wrong scored below 0.9.
- Labels crossed by other lines, or without a visible foot mark, are often missed.
- A height belongs to the traced part it stands in. Where a building was traced in several parts, the others keep an estimate. Where a small tower was traced with its building, the building can get the tower's height.
- A `25' TO EAVES` counts as the height, because the 3D model wants the top of the walls.

## Training

```sh
python -m buildings train-feet
```

`labels.npz` has one entry per crop in each array:

| Array | Contents |
| --- | --- |
| `crops` | `48 × 96` pixels at 5 cm/pixel, turned level, with the last two digits in the middle. Values run from `0` (blank) to `255`. |
| `feet` | The height, or `0` if it isn't one |
| `center` | Its position on the joined Boston map, in pixels of 5 cm |
