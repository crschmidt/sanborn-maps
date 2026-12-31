# Buildings: Extract 3D Buildings from a Joined Map

`buildings` turns a 5 cm/pixel georeferenced Sanborn GeoTIFF into vector building polygons with construction material, story count, and estimated height. It exports GeoJSON for GIS use, material area totals in CSV, and compact JSON data for the 3D browser viewer.

## Quick Start

From the repository root:

```sh
python -m buildings build atlases/cambridge/buildings
```

`build` downloads the GeoTIFF if configured with a URL (or reads the local `work/map.tif` produced by `georeference`) and runs steps 1 through 7 in order, skipping any step whose output already exists.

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
| 1 | `plan` | `plan.py` | Scans a downsampled copy for painted areas and partitions the map into processing windows that never split a building. |
| 2 | `trace` | `trace.py` | Traces building parts at full 5 cm resolution using the five geometry modules below (the slowest step). |
| 3 | `measure` | `measure.py` | Computes what fraction of each polygon's perimeter is inked, distinguishing real buildings from water tint and paper stains. |
| 4 | `figures` | `figures.py` | Extracts candidate ink clusters inside each building part that may be story numbers. |
| 5 | `read` | `reader.py` | Runs the shared story-number CNN ([`models/number_reader/`](../models/number_reader/README.md)) on every candidate crop. |
| 6 | `assemble` | `assemble.py` | Filters stains and window duplicates, merges manual corrections from `data/`, fills missing stories, and estimates heights. |
| 7 | `export` | `export.py` | Writes `buildings.geojson`, `totals.csv`, and `web/{meta,parts}.json`. |

### Tracing Sub-Modules

| Module | Role |
| --- | --- |
| `colors.py` | Classifies pixels into ink, paper, and the five Sanborn building colors (`ColorLimits`). |
| `footprints.py` | Builds clean binary building masks from classified pixels. |
| `partitions.py` | Detects interior dividing walls and closes small gaps in broken ink lines. |
| `regions.py` | Splits footprints along interior walls and merges narrow slivers. |
| `walls.py` | Simplifies pixel boundaries into straight wall segments and crisp corners. |

## Review, Correction, and Training Commands

Run `python -m buildings COMMAND atlases/<city>/buildings` (or pass `--help` for options):

| Command | Purpose |
| --- | --- |
| `review` | Generates numbered contact sheets of building parts whose story number is missing or low-confidence (`--min-area`, default 14 m²). |
| `answer CITY SHEET CROP=VAL ...` | Records manual readings from a review sheet into `data/stories_by_eye.json` (e.g., `answer atlases/cambridge/buildings 0 12=2.5B 13=none`). |
| `view CITY X Y WIDTH` | Renders traced outlines over a square patch of the map (meters from top-left corner). |
| `missed` | Lists contiguous areas of building color not covered by any traced polygon. |
| `crop-notes`, `collect-notes` | Optional workflow to locate written heights like `30' TO EAVES` or `SPIRE 120'` on large buildings. Between the two commands, run `swift buildings/ocr.swift <notes_dir> > <notes_dir>/text.tsv` (macOS only; not required for `build`). |
| `train`, `test-training` | Retrain or cross-validate the shared story-number CNN in [`models/number_reader/`](../models/number_reader/README.md) (no city argument needed). |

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
- **`join_unwalled_parts` *(optional)*:** When `true`, merges adjacent colors that have no inked dividing wall between them (useful for brick-veneer buildings drawn as a yellow interior with a pink rim, as in Eau Claire).

See [`atlases/README.md`](../atlases/README.md) for the `buildings.geojson` schema, height assumptions, and `data/` hand-correction file formats.
