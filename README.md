# Sanborn Maps to 3D Buildings

Tools and datasets for turning scanned [Sanborn fire insurance atlases](https://www.loc.gov/collections/sanborn-maps/about-this-collection/) into georeferenced mosaics and 3D building models with construction materials, story counts, and estimated heights.

![3D model of Somerville in 1900, standing on the original Sanborn map](atlases/somerville/website/model.jpg)

Sanborn maps were drawn at street-level detail for fire insurance underwriters: buildings are color-coded by construction material (yellow for wood frame, pink for brick, blue for stone, tan for fireproof, green for special hazards) and labeled in a corner with their story count (such as `2½B` for 2.5 stories with a basement). This repository automates aligning those scanned sheets onto modern coordinates, tracing every building part, reading its story count with a small neural network, and publishing interactive 2D and 3D web viewers.

**Live site:** [sanborn-maps.crschmidt.net](https://sanborn-maps.crschmidt.net/)

**New to Sanborn maps?** [Reading Sanborn Maps](docs/reading-sanborn-maps.md) explains the colors, numbers and symbols, and what is easy to get wrong.

## Published Atlases

| Atlas | Joined Map | 3D Buildings | Parts | Interactive Viewers | Data & Notes |
| --- | --- | --- | ---: | --- | --- |
| **Cambridge, MA (1900)** | Hosted externally | Yes | 35,396 | [Map](https://open-cambridge.crschmidt.net/sanborn-1900/) · [3D](https://open-cambridge.crschmidt.net/sanborn-1900-3d/) | [GeoJSON](atlases/cambridge/buildings/buildings.geojson) · [Notes](atlases/cambridge/README.md) |
| **Somerville, MA (1900)** | Yes (`georeference`) | Yes | 28,828 | [About](https://sanborn-maps.crschmidt.net/somerville-1900/) · [Map](https://sanborn-maps.crschmidt.net/somerville-1900/map/) · [3D](https://sanborn-maps.crschmidt.net/somerville-1900/3d/) | [GeoJSON](atlases/somerville/buildings/buildings.geojson) · [Notes](atlases/somerville/README.md) |
| **Eau Claire, WI (1883)** | Yes (`georeference`) | Yes | 4,494 | [About](https://sanborn-maps.crschmidt.net/eau-claire-1883/) · [Map](https://sanborn-maps.crschmidt.net/eau-claire-1883/map/) · [3D](https://sanborn-maps.crschmidt.net/eau-claire-1883/3d/) | [GeoJSON](atlases/eau-claire/buildings/buildings.geojson) · [Notes](atlases/eau-claire/README.md) |

## How the Pipeline Works

The workflow is split into three independent stages:

1. **Georeference and join (`georeference/`)** — Downloads scanned atlas sheets from the Library of Congress, aligns them against modern building footprints, streets, and parcels, corrects scan vignetting, and stitches them into a single 5 cm/pixel Cloud-Optimized GeoTIFF (`work/map.tif`). See the [georeference guide](georeference/README.md).
2. **Trace buildings and read heights (`buildings/`)** — Splits the joined GeoTIFF into building-safe windows, traces colored footprints and interior walls, reads story numbers with a shared convolutional neural network (`models/number_reader/`), applies manual corrections, and exports GeoJSON and web viewer data. See the [building extraction guide](buildings/README.md).
3. **Publish (`website/` and `viewer/`)** — Packages each atlas's joined map, 2D outline overlay, and 3D model into a static website with zero frontend build step. See the [website guide](website/README.md) and [viewer guide](viewer/README.md).

### More to read from the maps

These separate tools read other things from the same sheets. So far they have only been run on [Boston](atlases/boston/README.md#other-layers).

| Tool | What it finds | Guide |
| --- | --- | --- |
| `alarms/` | Fire alarm boxes and their numbers | [Fire alarm boxes](alarms/README.md) |
| `streets/` | Streets, with their names and widths (first version) | [Streets](streets/README.md) |
| `water/` | Hydrants and water pipes, with their types and sizes | [Hydrants and water pipes](water/README.md) |

### Known limits

Story numbers are read up to 6, or up to 8 where the map's sheet outlines are known. **Taller buildings get no number or a wrong, smaller one until someone corrects them by hand.** Most of those we know of had a low confidence score, but some looked sure. We have only worked on cities with few of them, so a city such as New York would need a better number reader first. See [Limits of Number Reading](buildings/README.md#limits-of-number-reading).

## Repository Layout

```text
sanborn-maps/
├── georeference/          # Stage 1: align and mosaic scanned sheets into a GeoTIFF
├── buildings/             # Stage 2: trace footprints, read story numbers, export GeoJSON
├── alarms/                # Extra: find fire alarm boxes and read their numbers
├── streets/               # Extra: trace streets with their names and widths
├── water/                 # Extra: find hydrants and water pipes
├── website/               # Stage 3: static site generator for sanborn-maps.crschmidt.net
├── viewer/                # Shared browser code (COG reader, 2D map viewer, 3D Three.js viewer)
├── models/
│   ├── feet_reader/       # Network that reads heights in feet, and its labels
│   ├── mansard_reader/    # Network that finds the marks for French roofs, and its labels
│   └── number_reader/     # Shared PyTorch CNN weights and labeled story-number crops
├── docs/                  # Guide to reading Sanborn maps by eye
├── atlases/               # Per-city configs, hand corrections, outputs, and dataset notes
│   ├── cambridge/
│   ├── somerville/
│   ├── eau-claire/
│   └── boston/
└── tests/                 # Unit tests, in one folder for each component
```

Each atlas folder under [`atlases/`](atlases/README.md) keeps small source configs and outputs in Git (`config.json`, `atlas.json`, `data/`, `generated/`, `buildings.geojson`) and writes large intermediate files and GeoTIFFs into gitignored `work/` directories.

## Quickstart

### Prerequisites

- **Python 3.13+**
- **Disk space:** ~2 GB for Cambridge, ~2–3 GB for Somerville, ~500 MB for Eau Claire, ~8 GB for Boston (and ~8 GB more while joining it) (mostly gitignored scans and 5 cm GeoTIFFs in `work/`)
- **Hardware:** Everything runs on CPU; PyTorch automatically uses Apple Silicon MPS when available.
- **Optional:** Node.js (only needed to run JavaScript viewer tests and Prettier formatting); macOS Swift (only needed for optional `ocr.swift` height-note scanning).

### Install

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Rebuild an atlas

To rebuild Cambridge's 3D buildings from its hosted 259 MB GeoTIFF (~20 minutes on a laptop):

```sh
python -m buildings build atlases/cambridge/buildings
```

To view Cambridge's 3D model locally:

```sh
python -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/atlases/cambridge/buildings/web/
```

To join Somerville's or Eau Claire's map from the checked-in sheet placements and inspect it in the 2D viewer:

```sh
python -m georeference download atlases/somerville/map
python -m georeference join atlases/somerville/map
python -m georeference view atlases/somerville/map
```

To build and preview the public website locally for an atlas whose map you have joined (omit the slug to build all atlases once every `map.tif` has been joined):

```sh
python -m website build somerville-1900
python -m website serve
```

See the [atlases guide](atlases/README.md) for how to add a new city end-to-end.

## Development and Testing

```sh
pip install -r requirements-dev.txt
python -m pytest
ruff check . && ruff format --check .
node --test tests/viewer/*.test.mjs
npx prettier --check viewer website/templates website/static tests/viewer
```

## License, Credits, and Transparency

- **Code, labels, and extracted building data:** [MIT License](LICENSE).
- **COG reader:** `viewer/cog.mjs` comes from [Open Cambridge](https://github.com/burhanazeem/open-cambridge) (MIT).
- **Historical atlases:** Public domain in the United States. Please credit the **Harvard Map Collection, Harvard University** for the Cambridge scans and the **Library of Congress** for the Somerville and Eau Claire scans. Modern reference data credits are listed in each atlas's README.
- **AI assistance:** Most of the code, training labels, and "by eye" readings were produced with Claude. Each atlas's README documents accuracy measurements and which parts have been verified by a human.
