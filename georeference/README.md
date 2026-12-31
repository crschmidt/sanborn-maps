# Place and join the sheets of an atlas

These tools find where each scanned sheet of a Sanborn atlas belongs on the ground, and then join the sheets into one map. They match the buildings painted on the sheets to buildings that still stand, and the lots to today's parcels if you have them, so they don't need an older map that is already georeferenced.

They have been used on [Somerville, Massachusetts](../somerville/map/README.md) and [Eau Claire, Wisconsin](../eau-claire/map/README.md). The map they make is the kind of GeoTIFF that the [`sanborn`](../sanborn) package turns into 3D buildings.

## Use them

Install the packages as the [main README](../README.md#rebuild-cambridge) says. Then run these from the top folder of the repository:

```sh
python -m georeference download somerville/map
python -m georeference find somerville/map
python -m georeference fit somerville/map
python -m georeference check somerville/map
python -m georeference join somerville/map
python -m georeference view somerville/map
```

| Command | What it does | Time for Somerville |
| --- | --- | --- |
| `download` | Downloads the scans from the Library of Congress: 119 pages, 961 MB | |
| `find` | Finds about where each sheet goes, and writes `rough.json`. It keeps sheets that it found before, but always does the ones under `not_searched` again. To find others again, name them: `find somerville/map 20 105b`. | 5 minutes |
| `points` | Makes a page, `work/points.html`, that shows every position in `key_map.json` and `by_hand.json` on its scan, next to today's map of the same place. | 1 minute |
| `fit` | Fits and bends all the sheets together. Writes `placements.json` and `matches.csv`. | 5 minutes |
| `check` | Measures how far off the sheets are, with buildings that were hidden from the fit, and compares lot lines with today's parcels. Lists sheets that may have slid. | 5 to 15 minutes |
| `join` | Evens out the paper color, cuts the sheets along the streets, and writes one map, `work/map.tif`, with 5 cm pixels. Writes `sheets.geojson`, the outline of each sheet's part of the map, which any map program can open. | 6 minutes |
| `view` | Opens the joined map in your browser with the sheets and today's buildings and parcels outlined over it. The green lines show where one sheet's part of the map ends, and the green numbers are the sheets. Drag to move and scroll to zoom. It uses the first file of buildings in `atlas.json`. | |

These draw pictures in `work/pictures`, for the parts that need a person:

| Command | What it draws |
| --- | --- |
| `scan somerville/map 113` | A scan with rulers, to read positions from. Add `300 6200 1300 7200` (left, top, right, bottom) to zoom in. |
| `review somerville/map` | Every sheet where `find` put it, over today's buildings and streets |
| `draw somerville/map` | Each fitted sheet under today's buildings, and `overlaps.jpg`, all of them on top of each other |
| `close somerville/map 89 3000 3500` | All the fitted sheets that reach one spot. Lines that show double are where sheets disagree. |

## How it works

| Step | Module | What it does |
| --- | --- | --- |
| 1 | `sheets.py` | Finds the painted buildings and the ink on each scan. |
| 2 | `search.py` | Starts from the key map's position and tries every turn. The best place covers today's buildings and avoids today's streets. |
| 3 | `matches.py` | Finds groups of buildings that match today's outlines, and ink that two neighboring sheets share. |
| 4 | `lots.py` | Finds where the edges of blocks and lots line up with today's parcels. This helps most where the houses are gone. |
| 5 | `fit.py` | Turns, scales and shifts all the sheets together to fit those matches. |
| 6 | `bend.py` | Bends each sheet gently, because some were drawn slanted or stretched. Drops matches that the others contradict. |
| 7 | `tone.py` | Gives all the sheets the same paper color. The scans are darker toward their edges, so it works out the lighting all over each page. |
| 8 | `seams.py` | Decides which sheet to show where. It keeps buildings whole and in the sheet that draws them, which puts the seams in the streets. |

`place.py` runs steps 1 to 6, and `join.py` runs the rest. `ground.py` has the arithmetic for positions, and `reference.py` reads today's buildings, streets and parcels. The page that `view` opens is in `web/`. It shares its map code with the [Cambridge page](../cambridge/web).

## Do another atlas

You need an atlas at the Library of Congress, and files of today's buildings and streets for its town. Today's parcels help too, if you can get them and they pass the check described below.

1. Make a folder with the three files below. [Somerville's](../somerville/map) are an example. In `by_hand.json`, start with only the insets and any sheets at another scale.
2. Run `download`, and then `find`. It marks the sheets it isn't sure of with `CHECK THIS ONE`.
3. Run `review` and look at every sheet. Some of the marked ones are right.
4. For each sheet in the wrong place, draw it with `scan` and read off two or more street corners. Add them to `by_hand.json` as `points`, list the sheet under `not_searched`, and run `find` again. Then run `points`, and check that every cross is on the same place in both pictures. For Somerville that was 22 of 124. Use corners of streets that haven't been moved since: a new highway ramp can shift a corner by 10 m.
5. Run `fit`, `check` and `draw`. Look closely at the sheets with large errors, few tests, or a place in the lists of sheets that may have slid. Repeat step 4 for any that are wrong.
6. Run `join`, and look over the map with `view`. Where only part of a sheet is off, add a few `points`, and run `fit` and `join` again.

To trace the buildings on it as well, give the folder a `config.json` like [Cambridge's](../cambridge/config.json). The [main README](../README.md) says how to go on from there.

### The files

You write three files:

- **`atlas.json`** names the library item, the coordinate system, and files of today's buildings (zipped shapefiles) and streets (in [Open Somerville's](https://github.com/crschmidt/open-somerville) layer format). `parcels` is optional: a zipped shapefile of today's parcels. See below for when to use it. The file also gives the scale, in meters for each scan pixel.
- **`key_map.json`** has positions read by eye from the page that shows how the sheets fit together. `page` is that page's name in `pages.json`. `corners` are a dozen or more street corners, with today's street names. `sheets` gives the middle of each sheet's colored area. All are in pixels of the full-size scan.
- **`by_hand.json`** has the exceptions. It has six parts, and any of them can be empty:
  - `not_searched` lists the sheets that the search can't place, usually because everything on them has been rebuilt. They are placed only by what you read by hand, and need two or more `points` or `joins`.
  - `points` has places on a sheet that are still there. For the crossing of two streets, give their names today as `streets`. For anything else, such as the corner of a lot or a porch, give its position today as `ground`, in the atlas's coordinate system. In a row of similar houses, compare the street numbers, because the whole row can fit almost as well one lot over. A sheet that the search did place can have points too, where one part of it is off. Look for that in `view`, where the parcels drift away from the printed lines. `fit` then bends that part into place.
  - `joins` has places that two sheets both show, such as the corner of a factory. They count as `points` once the other sheet is placed.
  - `insets` outlines the parts of a page that show other ground. An inset on sheet 73 is called 73b, and is placed like a sheet.
  - `scales` has sheets drawn at another scale. 2 means that a pixel covers twice as many meters.
  - `newer` has pairs of sheets where the first is a later drawing of ground that the second also shows. The map shows the first.

The commands write everything else. What is small enough to keep in Git goes in `generated/`, and the scans, the map and other large files go in `work/`, which Git ignores. Don't edit `generated/`. To make sure your three files are enough to make all of it again, copy only them to a new folder and run the commands there.

**Parcels help, but you can do without them.** They place sheets where few houses still stand, because lots change less than houses do. Massachusetts publishes them for every town, but other places may not. Without them, everything still runs, and sheets like those need more points by hand.

Even where you can get them, they may not end where Sanborn's lot lines do. Some places draw parcels to the middle of the street, for example, so the edges of blocks are missing. So check them once:

1. Run `fit` and then `check`. `check` fits the sheets again without parcels, and measures how far their lot lines are from the parcels.
2. Look at its lines “near old houses” and “the parcels lean”. There, the houses hold the sheets in place, so any difference comes from the parcels. In Somerville it is 0.9 m, and they don't lean.
3. If it is several meters, or they lean, take the parcels out of `atlas.json` and run `fit` again. They would pull the other sheets off too.
4. If they are good, turn them on in `view` and compare them with the printed lot lines. This shows sheets that are off even where no house is left.

`find` doesn't use parcels, because streets and lots repeat. In a test on Somerville, it was sure of 9 wrong places when it only used parcels, and of none when it only used buildings.

**Don't trust the printed scale bar.** Somerville's says 0.0517 meters for each pixel, but its buildings fit at about 0.0498. A scale that is wrong by 3% makes the search much less sure. If several sheets are marked `CHECK THIS ONE`, try other scales.
