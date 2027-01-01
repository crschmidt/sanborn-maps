# Buildings: Extract 3D Buildings from a Joined Map

`buildings` turns a 5 cm/pixel georeferenced Sanborn GeoTIFF into vector building polygons with construction material, story count, and estimated height. It exports GeoJSON for GIS use, material area totals in CSV, and compact JSON data for the 3D browser viewer.

## Quick Start

From the repository root:

```sh
python -m buildings build atlases/cambridge/buildings
```

`build` downloads the GeoTIFF if configured with a URL (or reads the local `work/map.tif` produced by `georeference`) and runs steps 1 through 9 in order, skipping any step whose output already exists.

To re-run a single step (for example after editing manual corrections in `data/`), run it by name followed by downstream steps:

```sh
python -m buildings assemble atlases/cambridge/buildings
python -m buildings export atlases/cambridge/buildings
```

If you change tracing parameters or the underlying GeoTIFF, delete the city's `work/` folder (keeping `work/map.tif` if it was downloaded) and run `build` again.

## Pipeline Steps

Each step corresponds to one module in `buildings/`. Tuning constants are defined at the top of each module (generally in 5 cm pixels).

| Step | Command | Module | What it does |
| --- | --- | --- | --- |
| 1 | `plan` | `plan.py` | Scans a downsampled copy for painted areas and partitions the map into processing windows that never split a building. Works in 2.4 km regions, so that a whole city fits in memory. |
| 2 | `trace` | `trace.py` | Traces building parts at full 5 cm resolution using the five geometry modules below (the slowest step). |
| 3 | `measure` | `measure.py` | Computes what fraction of each polygon's perimeter is inked, distinguishing real buildings from water tint and paper stains. |
| 4 | `figures` | `figures.py` | Extracts candidate ink clusters inside each building part that may be story numbers. |
| 5 | `read` | `reader.py` | Runs the story-number CNN ([`models/number_reader/`](../models/number_reader/README.md)) on every candidate crop. With `sheet_outlines` set, it first turns each crop to match its original sheet. |
| 6 | `mansards` | `mansards.py` | Where `sheet_outlines` is set, finds the `∧` that marks a French (mansard) roof, with its own small network ([`models/mansard_reader/`](../models/mansard_reader/README.md)). |
| 7 | `feet` | `feet.py` | In a `crowded` city with `sheet_outlines`, reads heights written in feet, such as `47'`, with its own small network ([`models/feet_reader/`](../models/feet_reader/README.md)). |
| 8 | `assemble` | `assemble.py` | Filters stains and window duplicates, merges manual corrections from `data/`, fills missing stories, and estimates heights. |
| 9 | `export` | `export.py` | Writes `buildings.geojson`, `totals.csv`, and `web/{meta,parts}.json`. |

### Tracing Sub-Modules

| Module | Role |
| --- | --- |
| `colors.py` | Classifies pixels into ink, paper, and the Sanborn building colors (`ColorLimits`). |
| `footprints.py` | Builds clean binary building masks from classified pixels. |
| `partitions.py` | Detects interior dividing walls and closes small gaps in broken ink lines. |
| `regions.py` | Splits footprints along interior walls and merges narrow slivers. |
| `walls.py` | Simplifies pixel boundaries into straight wall segments and crisp corners. |
| `equals.py` | In a `crowded` city, finds labels such as `1=3` by their equals sign, for steps 4 and 5. |
| `fronts.py` | In a `crowded` city, tells the number at the front of a building from the one at its rear, for step 8. |
| `kinks.py` | With `remove_kinks` set, takes small notches out of straight walls, for step 8. |
| `crosses.py` | In a `crowded` city, finds the large X drawn across each stable, so that it isn't taken for walls. |
| `originals.py` | Looks up how each original sheet was turned and scaled, for steps 2 and 4 to 7. |
| `boxes.py` | In a `crowded` city, joins elevators, skylights and other small boxes to the building around them. |

## Limits of Number Reading

The networks that read numbers learned from Cambridge, Eau Claire and Boston. **Nothing here has been tested on a city with many tall buildings, such as New York or Chicago.** Expect these limits:

| What | Limit |
| --- | --- |
| Stories, without `sheet_outlines` | `1` to `6`, with a basement up to `5B` |
| Stories, with `sheet_outlines` | `1` to `8`, with a basement up to `8B` |
| Heights in feet (`crowded` cities with `sheet_outlines`) | 12 to 199 feet |

- **A taller building gets no number, or a wrong, smaller one.** The confidence score catches many of these, but not all. Of 18 parts of Boston with a label of 9 or more, 13 had no number or a score under 0.8, so `review` lists them. The other five looked sure. The Devonshire Building's `11B` was read as `1½B` with a score of 0.90, and a `12B` as `5` with 0.99.
- The real share that is caught is probably lower. Some of the 18 were found only because their score was low.
- So run `review` first, with a larger `--min-area` to see the large buildings alone. Then look over the other large brick, stone and fireproof buildings by eye. A printed height that doesn't suit the stories is a good hint too.
- Without `sheet_outlines`, a `9` can also pass for a `6`, because each number is read at every angle.

See [Numbers Above 8](../models/number_reader/README.md#numbers-above-8) for why, and for what we would try next.

## Review, Correction, and Training Commands

Run `python -m buildings COMMAND atlases/<city>/buildings` (or pass `--help` for options):

| Command | Purpose |
| --- | --- |
| `review` | Generates numbered contact sheets of building parts whose story number is missing or low-confidence (`--min-area`, default 14 m²). |
| `check` | Opens a page that shows random finished buildings on the map, one at a time, beside their type, stories, height and French roof. You mark each as right or wrong. `--count`, `--min-area` and `--seed` choose the buildings. Answers are saved in `data/checks.json` and don't change the buildings. |
| `answer CITY SHEET CROP=VAL ...` | Records manual readings from a review sheet into `data/stories_by_eye.json` (e.g., `answer atlases/cambridge/buildings 0 12=2.5B 13=1=3 14=none`). |
| `view CITY X Y WIDTH` | Renders traced outlines over a square patch of the map (meters from top-left corner). |
| `missed` | Lists contiguous areas of building color not covered by any traced polygon. |
| `crop-notes`, `collect-notes` | Optional workflow to locate written heights like `30' TO EAVES` or `SPIRE 120'` on large buildings. Between the two commands, run `swift buildings/ocr.swift <notes_dir> > <notes_dir>/text.tsv` (macOS only; not required for `build`). |
| `train-mansards` | Retrain the network that finds French roofs (about 5 minutes, no city argument needed). |
| `train-feet` | Retrain the network that reads heights in feet (about 10 minutes, no city argument needed). |
| `train`, `train-upright`, `test-training` | Retrain the shared story-number CNN, retrain the one for cities with `sheet_outlines`, or cross-validate the shared one. All live in [`models/number_reader/`](../models/number_reader/README.md) (no city argument needed). |

## Configuration (`config.json`)

Each city's `buildings/config.json` specifies the map source, coordinate origin, viewer shortcuts, and optional atlas-specific tuning:

```json
{
  "name": "Somerville, Massachusetts, 1900",
  "map": "../map/work/map.tif",
  "crs": "EPSG:26986",
  "origin_x": 229944,
  "origin_y": 907138.5,
  "pixel_m": 0.05,
  "colors": {
    "min_saturation": 0.14,
    "min_pink": 28
  },
  "join_unwalled_parts": false,
  "places": [
    {"name": "Union Square", "longitude": -71.095, "latitude": 42.3797, "width_m": 420}
  ]
}
```

- **`map` / `sha256`:** Either a URL + SHA-256 checksum (downloaded into `work/map.tif`, as in Cambridge) or a relative path to a local GeoTIFF from `georeference join` (no `sha256` needed, as in Somerville and Eau Claire).
- **`origin_x`, `origin_y`, `pixel_m`, `crs`:** Must match the top-left corner and pixel size of `map.tif` (`check_corner()` verifies this before exporting).
- **`colors` *(optional)*:** Overrides fields of `ColorLimits` in `colors.py` when an atlas's ink or washes are paler/darker than Cambridge's.
- **`max_iron_brightness` *(optional, inside `colors`)*:** Gray that is darker than this, as the average of red, green and blue, is an iron building. Without it, gray is not traced at all. Boston uses 207, where its bare paper is 231. Shaded paper stays yellower than gray paint, and the pale blue along the shore stays greener. A gray edge, such as an iron front or `IRON CLAD`, joins the building behind it if `join_unwalled_parts` is set too. This changes steps 1 and 2, so delete `work/plan` and `work/parts` and everything after them.
- **`min_faded_tan` *(optional, inside `colors`)*:** Tan paint normally has over 22 more green than blue. Some scans fade toward their edges, and parts of large tan buildings drop below that. With a lower number here, paint down to it also counts, where it is part of a patch that is clearly tan elsewhere, and is darker and stronger than stained paper. Boston uses 15. This changes step 2.
- **`min_olive` *(optional, inside `colors`)*:** On some sheets, special hazard green is so yellow that it passes for wood. With this set, yellow paint with more than this much more green than red counts as special hazard green. Boston uses -1: its olive measures 1 to 4, and its yellow wood -4 or less. Leave it out if an atlas has no olive. This changes step 2.
- **`join_unwalled_parts` *(optional)*:** When `true`, merges adjacent colors that have no inked dividing wall between them (useful for brick-veneer buildings drawn as a yellow interior with a pink rim, as in Eau Claire).
- **`min_stone_ink` *(optional)*:** Drops blue areas with less of their outline inked than this share, from 0 to 1. Set it where the water along the shore gets traced as stone buildings. Boston uses 0.59.
- **`remove_kinks` *(optional)*:** When `true`, step 8 takes small notches out of walls that are otherwise straight. They come from letters and lines that touch the wall. Bays, porches and steps in a wall stay.
- **`size_bonus` *(optional)*:** Draws large brick, stone and fireproof buildings taller than small ones with as many stories. `{"from_m2": 75, "to_m2": 800, "per_doubling_m": 0.75}` adds 0.75 m each time the ground area doubles above 75 m², and stops at 800 m². One-story buildings stay as they are. Boston's values come from heights printed on its map. See [Height Assumptions](../atlases/README.md#height-assumptions).
- **`crowded` *(optional)*:** Set to `true` for a large city with busy downtown blocks, such as Boston. It changes these things:
  - Boxes under 14 m² (elevators, skylights, vaults) join the building around them.
  - Green inside a pink rim is one brick building.
  - Walls are looked for a little farther from where the color changes. This matters with `join_unwalled_parts`.
  - Long straight walls are followed through spots where their ink is pale, and the X across a stable is ignored.
  - Numbers that touch a wall, run into other lettering or are crossed by a line are cut out whole.
  - A number written across the line between two parts, such as a building and its blue front, is read whole if no wall lies between them. Both parts get it. Plain `1`s don't count here, because dashes look the same.
  - Numbers that touch the box of an elevator or a hatch are cut off it.
  - A building without a number gets the one on its stone or iron front, if that was traced as a narrow part of its own.
  - Where a part has no number, it is searched again for one in paler ink.
  - Small red circles are fire alarm boxes, and are left out.
  - Narrow wooden strips without a number are porches, with one story.
  - Labels such as `1=3` are read, where `sheet_outlines` is set too. It means one story that is as tall as three, so the height comes from the 3.
  - Where a building has one number at the front and another at the rear, the one at the front counts. The front is the end nearer to a street. If both ends are about as near, the smaller number counts when they are one story apart, since a house on a slope has one more story at the back. Otherwise the larger one does, since the other is a low rear wing.
  - A `1` that isn't clear loses to a fairly likely other number, unless that is a `5` or a `6`. Letters such as `S` and `O` look like those.
  - Heights in feet such as `47'` are read, where `sheet_outlines` is set too. They win over the height estimated from the stories, and heights entered by hand win over both. The part's source becomes `noted`. A height isn't used if it is unclear, if it is less than 8.5 feet for each story, or if two in one part disagree by more than a tenth. It may be too much for the stories, because then the number of stories is usually wrong, but only up to 100 feet: more is often a tower. Where a part has several numbers, one that suits the height is preferred.
  - A clear `4B` or `2½` wins over plain digits, which are often floor names in a note.
- **`sheet_outlines` *(optional)*:** The `sheets.geojson` that `georeference join` writes. Lettering is nearly upright on its original sheet, so knowing each sheet's turn makes numbers easier to read. This uses the networks in `models/number_reader/upright/`, which also know 6B to 8B. Some sheets are drawn at half the usual scale, which makes their lettering and dashes twice as large on the map. With each sheet's `scale`, those are shrunk to the usual size before numbers are read, walls are found and small notches are taken out. The outside of each building still comes from the full-size picture. Outlines written before `join` saved each sheet's `turn` and `scale` need a new `join`.
- **`area_m` *(optional)*:** `[left, top, width, height]` in meters from the map's top-left corner. Only this part is traced. Positions stay those of the whole map, so corrections stay valid if the area grows. To change the area, delete `work/`.

See [`atlases/README.md`](../atlases/README.md) for the `buildings.geojson` schema, height assumptions, and `data/` hand-correction file formats.
