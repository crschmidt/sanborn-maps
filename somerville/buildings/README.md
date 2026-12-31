# Somerville's buildings, 1900

Buildings traced from the [joined map of Somerville](../map/README.md) with the [`sanborn`](../../README.md) tools: 28,828 building parts.

| Path | What it is |
| --- | --- |
| `buildings.geojson` | One feature per building part, in longitude and latitude. The [fields](../../cambridge/README.md#fields-in-buildingsgeojson) are the same as Cambridge’s. |
| `totals.csv` | Square feet by type of construction |
| `config.json` | Where the map is, and the color limits that suit this atlas |
| `data/` | Corrections made by eye |
| `web/` | The 3D page. It shares Cambridge’s scripts. |

## Make it again

Make the [map](../map/README.md) first. Then, from the top of the repository:

```sh
python -m sanborn build somerville/buildings
```

This took about 8 minutes on a Mac laptop. To see the page, the server has to send parts of files, because the map is so large. Python’s own `http.server` can’t do that. `python -m georeference view somerville/map` can: leave it running, and open `/somerville/buildings/web/` at the same address and port.

## How much of each type

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 27,603 | 12,840,000 | 26,024,000 |
| Brick | 950 | 1,170,000 | 3,247,000 |
| Special (green on the map) | 157 | 100,000 | 149,000 |
| Stone | 112 | 51,000 | 66,000 |
| Fireproof (tan on the map) | 6 | 3,000 | 16,000 |
| Total | 28,828 | 14,163,000 | 29,501,000 |

These are approximate and measured to the outside of the walls. All stories means ground area times stories. A half story counts as half, basements are left out, and one tall room counts as one story.

## How accurate it is

**Ordinary buildings.** In a random sample of 200 parts of at least 14 m², 182 had a legible number, and 180 of those (99%) matched a separate reading by Claude. The two that didn’t have been fixed. No person has checked the readings.

**Large buildings.** These are full of lettering, and the network did worse on them. It matched Claude on about 82% of the largest 160 it had read, and 91% of the next 300. Claude looked again at most of the disagreements and corrected them, so nearly every building over about 160 m² has been read twice.

**Guesses.** 7,420 parts, mostly porches and small sheds, have no number that could be found. They take the height of the neighbor they share the most wall with, or one story.

**Readings by eye.** Claude read 1,459 of the numbers. Most were ones the network had missed, because a line runs through them or they touch the lettering beside them.

## What Somerville needed

**Paler pink.** Brick is paler here than on Cambridge’s atlas, and was first traced in pieces.

**Darker green.** Some green shops are as dark as ink, and were first left out or cut up.

**Stables.** A large X marks a stable. It often crosses the story number, and that was the commonest reason for a missed one.

**Merged buildings.** Several packing plants came out as one part, because arches and doors break the walls between them. The walls are drawn in `data/extra_walls.json`.

**One fireproof building.** The tan here is close to yellow. Only the smokehouse of John P. Squire’s packing plant was found to have it, so it is marked by hand in `data/fixes.json`.

## What is missing or wrong

- **Iron buildings.** They are gray on the map, and are not traced.
- **Heights in feet.** Notes such as “40' TO EAVES”, and the heights of towers and spires, haven’t been used. Churches and halls are too low.
- **“1=2”.** This marks one story as tall as two. It counts as one story, and gets the height of only one.
- **Stables side by side.** Some are still one part. It has the stories of one of them.
- **Small pieces.** A few spots of building color under 100 m² aren’t covered by any outline. `python -m sanborn missed somerville/buildings` lists them.
- **Dates.** Sheets 122 and 124 were added in December 1923.
- **Position.** The buildings are only as well placed as [their sheets](../map/README.md#how-well-the-sheets-fit). Sheets 111 to 114 are a rough fit.
