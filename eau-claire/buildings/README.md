# Eau Claire's buildings, 1883

Buildings traced from the [joined map of Eau Claire](../map/README.md) with the [`sanborn`](../../README.md) tools: 4,494 building parts.

| Path | What it is |
| --- | --- |
| `buildings.geojson` | One feature per building part, in longitude and latitude. The [fields](../../cambridge/README.md#fields-in-buildingsgeojson) are the same as Cambridge's. |
| `totals.csv` | Square feet by type of construction |
| `config.json` | Where the map is, and the settings that suit this atlas |
| `data/` | Corrections made by eye |
| `web/` | The data for the 3D page, which the [`website`](../../website/README.md) tools make |

## Make it again

Make the [map](../map/README.md) first. Then, from the top of the repository:

```sh
python -m sanborn build eau-claire/buildings
```

To see the 3D page, run `python -m website build eau-claire-1883` and then `python -m website serve`.

## How much of each type

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 4,031 | 1,500,000 | 2,251,000 |
| Brick | 316 | 157,000 | 263,000 |
| Special (green on the map) | 86 | 35,000 | 51,000 |
| Stone (blue on the map) | 61 | 34,000 | 40,000 |
| Total | 4,494 | 1,725,000 | 2,604,000 |

These are approximate and measured to the outside of the walls. All stories means ground area times stories. A half story counts as half, basements are left out, and one tall room counts as one story.

## How accurate it is

**Checked by eye.** Claude looked at nearly every part over 20 m² with its story number beside it, and corrected about 210 of them. No person has checked the readings.

**A random sample.** Claude then read 160 random parts of at least 14 m² without seeing the values in the data. 128 had a legible number, and the data agreed on 119 of them (93%): 104 of 108 over 20 m², and 15 of 20 smaller ones. Eight of the nine differences have been corrected. The other, a brick shop, was hard to read.

**Guesses.** 1,429 parts have no number that could be found. All but 42 are under 20 m², mostly porches and sheds. They take the height of the neighbor they share the most wall with, or one story.

## What Eau Claire needed

This atlas is 17 years older than Cambridge's and Somerville's, and is drawn differently.

**Paler ink.** Walls and numbers broke into specks. `pale_ink` in `config.json` makes up for it.

**Bluish green.** Workshops marked as special hazards came out as stone. `min_green_over_blue` tells the two apart.

**Brick veneer.** Many shops are wooden with a thin layer of brick, drawn as a yellow building with a pink edge. With `join_unwalled_parts`, that is one part instead of a wooden building in a thin brick frame. It gets the material that covers more of it, which is usually wood.

**Other handwriting.** The [number reader](../../number_reader/README.md) was trained again with 1,279 labels from this atlas.

**Things that aren't buildings.** Rivers, ponds, a flume, wells, bare foundations and raised lumber tramways have the colors of buildings. They are removed by hand in `data/fixes.json`.

## What is missing or wrong

- **Small sheds and porches.** About one in four of the sampled numbers under 20 m² was wrong.
- **Heights in feet.** Notes such as “38' TO EAVES” haven't been used, so grain elevators and churches may be too low.
- **“1=2”.** This marks one story as tall as two. It counts as one story.
- **Lumber yards.** Stacks of lumber are drawn as outlines with no color, and are not in the model.
- **Outlying mills.** Six insets aren't on the [joined map](../map/README.md), so their buildings aren't here.
- **Position.** The buildings are only as well placed as [their sheets](../map/README.md#how-well-the-sheets-fit).
