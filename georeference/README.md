# Georeference: Align and Join Atlas Sheets

`georeference` takes scanned pages of a Sanborn fire insurance atlas from the Library of Congress, places every sheet and inset on modern ground coordinates, and joins them into a single 5 cm/pixel Cloud-Optimized GeoTIFF (`work/map.tif`).

It aligns sheets by matching painted historical buildings against modern building footprints (and optionally modern parcel lot lines), so it does not require an already-georeferenced historical map.

## Quick Start (Rebuilding an Existing Atlas)

Each atlas under `atlases/<city>/map/` already checks its fitted sheet placements into `generated/`. You do **not** need to re-run `find` or `fit` just to build and view the joined map:

```sh
python -m georeference download atlases/somerville/map
python -m georeference join atlases/somerville/map
python -m georeference view atlases/somerville/map
```

To run the entire alignment pipeline from scratch (including downloading scans, searching, fitting, checking accuracy, joining, and viewing):

```sh
python -m georeference download atlases/somerville/map
python -m georeference find atlases/somerville/map
python -m georeference fit atlases/somerville/map
python -m georeference check atlases/somerville/map
python -m georeference join atlases/somerville/map
python -m georeference view atlases/somerville/map
```

*Note:* For Somerville, `download` fetches ~961 MB of scans and the full `work/` directory uses ~1.4 GB. For Eau Claire, run `python atlases/eau-claire/map/fetch_reference.py` first so modern reference layers are available to `find`, `view`, and `website build` (see [Eau Claire's notes](../atlases/eau-claire/README.md)).

## Command Reference

Run commands from the repository root as `python -m georeference COMMAND atlases/<city>/map`.

### Main Pipeline

| Command | What it does | Typical time (Somerville) |
| --- | --- | --- |
| `download` | Downloads atlas scans from the Library of Congress and writes `generated/pages.json`. Skips files already downloaded. | Network-bound (961 MB) |
| `find` | Estimates where each sheet belongs and writes `generated/rough.json`. Keeps previously found sheets unless listed in `not_searched` or passed explicitly (`find atlases/somerville/map 20 105b`). | ~5 min |
| `fit` | Matches buildings, parcels, and overlapping sheet ink, then fits and gently bends all sheets together. Writes `generated/placements.json` and `generated/matches.csv`. | ~5 min |
| `check` | Evaluates accuracy using held-out buildings and parcel-free lot lines, and flags sheets that may have slid. | 5–15 min |
| `join` | Evens out page lighting, routes seams along streets, writes `work/map.tif` (5 cm/px COG), and exports `generated/sheets.geojson`, with the outline, turn and scale of each sheet. With `--keep`, later runs only redraw what changed. | ~6 min |
| `view` | Starts a local server and opens the joined map in the browser with sheet boundaries, modern buildings, and parcels overlaid. | Instant |

### Inspection and Debugging

These commands write diagnostic images to `work/pictures/` or an HTML inspection page to `work/points.html`:

| Command | What it produces |
| --- | --- |
| `points` | `work/points.html` showing every manual control point in `key_map.json` and `by_hand.json` side-by-side with the modern map (~1 min). |
| `scan ATLAS SHEET [L T R B]` | A scan with pixel rulers for reading coordinates. Pass `left top right bottom` to crop. |
| `review ATLAS [SHEET ...]` | Contact sheets (12 per image) showing `find` placements over modern buildings and streets. |
| `draw ATLAS` | Each fitted sheet under modern buildings, plus `overlaps.jpg`. |
| `close ATLAS SHEET X Y` | Close-up of every fitted sheet covering one pixel coordinate (double lines indicate sheet disagreement). |

## Pipeline Architecture

| Stage | Module | Role |
| --- | --- | --- |
| 1 | `sheets.py` | Extracts painted building masks and ink lines from each scan. |
| 2 | `search.py` | Searches rotations and positions near the key-map estimate, maximizing overlap with modern buildings while avoiding modern streets. |
| 3 | `matches.py` | Finds building-group matches against modern footprints and shared ink between neighboring sheets. |
| 4 | `lots.py` | Aligns printed block and lot edges against modern parcels (especially helpful where historical buildings are gone). |
| 5 | `fit.py` | Globally solves rotation, scale, and translation across all sheets simultaneously. |
| 6 | `bend.py` | Applies a gentle non-linear warp per sheet to correct paper stretch or drafting slant, rejecting outlier matches. |
| 7 | `tone.py` | Models per-page illumination falloff and normalizes paper color across sheets. |
| 8 | `seams.py` | Assigns each ground pixel to a sheet while keeping buildings intact, naturally routing seams along streets. |

`place.py` orchestrates stages 1–6, `join.py` runs stages 7–8, `ground.py` handles coordinate math, `reference.py` loads modern reference layers, and `view.py` serves the browser viewer from [`viewer/map/`](../viewer/map/).

## Adding a New Atlas

You need a Sanborn atlas on the Library of Congress website and modern building footprints and street centerlines for the city (modern parcels are optional but helpful).

### 1. Create the three hand-written config files

Place these in `atlases/<city>/map/` (see [Somerville](../atlases/somerville/map/) and [Eau Claire](../atlases/eau-claire/map/) for complete examples):

- **`atlas.json`** — Identifies the Library of Congress item URL (`library_item`), projected coordinate system (`crs`, in meters), nominal scan scale (`meters_per_scan_pixel`), and modern reference data:
  - `buildings`: list of zipped shapefiles (`url`, `sha256`).
  - `streets`: list of gzipped JSON street files (`url`, `sha256`). This is [Open Somerville's](https://github.com/crschmidt/open-somerville) layer format, not GeoJSON. `atlases/eau-claire/map/fetch_reference.py` shows how to make one from GIS road centerlines.
  - `parcels` *(optional)*: zipped shapefile of modern tax parcels (`url`, `sha256`).
  - `paint_color` *(optional)*: minimum Lab color distance from paper to count as painted building wash (default `14`; lower values like `8` help on aged, pale scans).
  - `paper_color` *(optional)*: the usual color of bare paper, as `[a, b]` in OpenCV's 8-bit Lab colors. Set it where brick blocks cover most of some pages. Otherwise the paint on them is taken for paper, and their buildings come out bleached.
  - `skip_pages_ending` *(optional)*: leaves out pages whose names end this way, such as `"s"` for the outline copies ("skeletons") of some sheets.
  - `compare_with` *(optional)*: URL of an adjacent georeferenced GeoTIFF for cross-border accuracy checks.
- **`key_map.json`** — Pixel coordinates read from the atlas's index page: `page` (name from `pages.json`), `corners` (a dozen or more street intersections with modern street names), and `sheets` (approximate center of each sheet's colored area).
- **`by_hand.json`** — Exceptions and manual tie points (all six sections have to be there, but any can be empty):
  - `insets`: polygon outlines for inset maps drawn on a sheet (e.g., `73b` on sheet `73`). Defining an inset polygon here while omitting it from `key_map.json` and `not_searched` masks it off its parent sheet without placing it.
  - `scales`: scale multipliers for sheets drawn at a different scale (e.g., `2` for half-scale).
  - `newer`: `[newer_sheet, older_sheet]` pairs where the newer sheet takes priority in overlaps.
  - `not_searched`: sheets the search can't place, usually because everything on them has been rebuilt. They are placed only by what you read by hand, and need two or more `points` or `joins`.
  - `points`: places on a sheet that are still there, listed by sheet. Each has its `scan` position in pixels. For the crossing of two streets, add their names today as `streets`. For anything else, such as the corner of a house or lot, add its position today as `ground`, in the atlas's `crs`. A sheet that the search did place can have points too, to bend a part that is off into place.
  - `joins`: places that two sheets both show, such as the corner of a factory. Each has the two `sheets` and the position on each, as `scans`.

### 2. Align, verify, and join

1. Fill in only `insets` and `scales` in `by_hand.json`, and leave the other sections empty. Then run `download` and `find`. Sheets with low confidence are flagged `CHECK THIS ONE`.
2. Run `review` and inspect every sheet.
3. For misplaced sheets, use `scan` to read two or more street corners that haven't moved since. Add them to `by_hand.json` under `points`, list the sheet under `not_searched`, and re-run `find`. Then run the `points` command, and check that every cross is on the same place in both pictures.
4. Run `fit`, `check`, and `draw`. Investigate sheets with high error or few matches and refine `by_hand.json` as needed.
5. Run `join` and inspect the full mosaic in `view`. Where only part of a sheet drifts from modern parcels or buildings, add a few `points` there, then re-run `fit` and `join`.

If you expect to correct a large map more than once, run `join --keep`. It leaves the drawn map in `work/tiles`, and the next `join --keep` only draws the tiles where a seam changed or a sheet moved by more than half a map pixel. A `join` that was stopped halfway also picks up from there. The tiles take several times the space of `map.tif`, and a `join` without `--keep` deletes them when it's done. Delete `work/tiles` yourself after changing the code that evens out or draws the scans, because the tiles don't know about that.

Points that disagree with their surroundings by more than 7 m are taken for mistakes and dropped. Where a sheet really is that far off, give a few points close together, such as the corners of two houses or both sides of a street, so that they support each other.

### An atlas in several volumes

Large cities have an atlas of several volumes, and each one is its own Library of Congress item with its own key map and its own sheet 1. Make a folder like the one above for each volume, and place each one by itself with `find`, `fit` and `check`. Then add one more folder with only an `atlas.json`, which lists the volumes' folders as `volumes`, relative to itself. It also has a `title`, the `crs` that all the volumes share, and `buildings`, `streets` and `parcels` for `view`. See [Boston](../atlases/boston/map/atlas.json).

`download`, `join` and `view` work on that folder. `join` picks the seams within each volume, and then the seams between volumes in the same way. Sheet 5 of the volume in the folder `2` is called `2-5` in `sheets.geojson`.

### Practical Tips

- **Don't trust the printed scale bar.** Scan resolution and paper shrinkage often differ from the nominal scale by 2–4%, which degrades automatic search. If many sheets are flagged `CHECK THIS ONE`, test slightly adjusted `meters_per_scan_pixel` values.
- **Validate parcels before trusting them.** Some municipalities draw tax parcels to the street centerline rather than the lot edge. Run `fit` and `check` and inspect the `"near old houses"` and `"the parcels lean"` diagnostics. If parcels are offset by several meters or show systematic bias, remove `parcels` from `atlas.json` and re-run `fit`.
- **Look for sheets that moved.** Compare `placements.json` with `rough.json` after `fit`. A sheet with only one or two matches can turn or drift, so give it `joins` or `points`.
- **Download gently.** The library refuses requests for an hour or more after too many at once. Download one volume at a time.
- **Verify reproducibility.** Everything outside `atlas.json`, `key_map.json`, and `by_hand.json` is generated. To confirm your config is self-contained, copy only those three files to a fresh folder and re-run the pipeline.
