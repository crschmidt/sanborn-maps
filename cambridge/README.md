# Cambridge, Massachusetts, 1900

Buildings traced from *Insurance Maps of Cambridge, Mass.*, Sanborn-Perris Map Company, 1900. The scans are from the [Harvard Map Collection, Harvard University](https://nrs.lib.harvard.edu/URN-3:FHCL:1076273), joined into [one map at 5 cm per pixel](https://open-cambridge.crschmidt.net/sanborn-1900/).

| Path | What it is |
| --- | --- |
| `buildings.geojson` | One feature per building part, in longitude and latitude |
| `totals.csv` | Square feet by type of construction |
| `web/` | The [web page](https://open-cambridge.crschmidt.net/sanborn-1900-3d/). It reads the map from the hosted GeoTIFF. |
| `data/` | Inputs made by hand or by training (below) |

## Fields in buildings.geojson

| Field | Meaning |
| --- | --- |
| `group` | Parts that touch share a group. A group can be one house or a whole row. |
| `material` | `wood` (yellow on the map), `brick` (pink), `stone` (blue), `special` (green) or `fireproof` (tan) |
| `stories`, `basement` | As written: “2½B” is 2.5 and true |
| `height_m` | Estimated height in meters, to the tip for a spire |
| `spire` | True if the part is drawn as a spire |
| `ground_sq_ft` | Area of the outline |
| `stories_source` | `read` by the network, `eye` (read by Claude from an enlarged crop), `noted` (from a height written on the map) or `guess` |
| `confidence` | The network’s own score, 0 to 1. It is 1 for `eye` and `noted`, and 0 for `guess`. |

## How much of each type

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 32,337 | 17,727,000 | 35,097,000 |
| Brick | 2,687 | 3,189,000 | 8,421,000 |
| Fireproof (tan on the map) | 76 | 162,000 | 432,000 |
| Stone | 88 | 159,000 | 269,000 |
| Special (green on the map) | 208 | 152,000 | 268,000 |
| Total | 35,396 | 21,389,000 | 44,487,000 |

These are approximate and measured to the outside of the walls. All stories means ground area times stories. A half story counts as half, basements are left out, and one tall room counts as one story.

## How accurate it is

- **Numbers:** in a random sample of 195 parts, 163 had a legible number, and the model matched a separate reading by Claude on 157 of them (96%). When the network’s score was at least 0.8, it matched on 131 of 134. Mistakes found then and in a later look at the largest buildings were fixed. No new random sample has been taken since, and no person has checked the readings.
- **Guesses:** about 6,800 parts, mostly porches and sheds, had no number that could be found. They take the height of the neighbor they share the most wall with, or one story.
- **Heights are assumptions.** The map gives stories, not measured heights:

| | Wood | Brick, stone, fireproof |
| --- | --- | --- |
| Ground to first floor | 0.6 m, or 1.2 m with a basement | same |
| First story | 3.2 m | 4.0 m |
| Each story above | 3.0 m | 3.3 m |
| Half story | 1.7 m | 1.7 m |

- **Roofs are flat**, apart from spires.

## What Cambridge needed

**Water.** The tint along the Charles and around ponds is close to the pale blue of stone buildings. A real building has an inked outline, so `assemble.py` drops any part with ink on less than 30% of its edge, and any blue paler than the stone color.

**Paper stains.** Stained paper looks tan, the color for fireproof. A few stains and specks were first marked as fireproof buildings. They are listed as `remove` and `set_wood` in `data/fixes.json`.

**Pale green and pale blue.** The first color rule missed these, along with several stone buildings. `plan.py` has a second, looser rule for them.

**Mottled blue ink.** It leaves pinholes in stone buildings, so those are closed.

**Resolution.** Finding buildings on a coarse copy is fine, but tracing on one loses thin walls and small parts. Tracing uses the full 5 cm map.

**Work windows.** A building near the edge of a window can be traced twice. `assemble.py` keeps one copy.

**Numbers in any direction.** Numbers are turned to follow each building, so the network was trained on rotated copies. A 6 and a 9 look the same upside down. No building was given 9 stories.

**3 and 5.** The network confused these on a few large buildings, and read some roof lines as 1. The largest buildings were all read again by eye.

**“1=2”.** This marks one story as tall as two. The model counts it as one story and gives it the height of two. Only large buildings were checked for this, so some smaller ones are too low.

**Heights in feet.** Churches and halls often say “30' TO EAVES”. Text recognition on every large group of buildings found these, and each was then checked by eye.

**Towers and spires.** Most are drawn with dashed lines inside a larger building, so tracing can’t separate them. `data/towers.json` holds their corners. The map usually gives only the total height, so the height where the spire starts is a guess, usually 45% of the total. City Hall’s tower has no height on the map and is drawn as tall as the building around it.

## The data folder

Corrections are tied to a point, in map pixels from the top left, and not to a part number. So they still work if the tracing changes.

| File | Contents |
| --- | --- |
| `labels.npz` | 3,029 crops of ink with what each one is, used to train the reader. Claude read them from the map. |
| `reader1.pt`, `reader2.pt` | The trained networks. Their scores are averaged. |
| `stories_by_eye.json` | Stories read by eye. These win over the network. `null` means there is no number. |
| `height_notes.json` | Heights written on the map: `wall_ft`, or `spire_ft` to the tip. “1=2” is `"stories": "1", "as_tall_as": "2"`. |
| `towers.json` | Corners of towers and spires, with the heights of the walls and the tip in feet |
| `fixes.json` | Single corrections: parts to remove, trim, recolor or set to one story |
| `extra_walls.json` | Walls the tracing missed, added by hand |

`python -m sanborn test-training cambridge` trains without a fifth of the labeled building parts, then reads those. In our run it got 363 of 381 numbers right (95%). `python -m sanborn train cambridge` replaces the two networks. A new pair will give slightly different results.
