# Eau Claire, Wisconsin (1883)

Georeferenced mosaic and 3D building dataset for Eau Claire, Wisconsin, built from the [Library of Congress October 1883 Sanborn atlas](https://www.loc.gov/item/sanborn09538_001/) (17 scanned pages: title page, key map, and sheets 2–16).

- **Interactive viewers:** [Overview](https://sanborn-maps.crschmidt.net/eau-claire-1883/) · [2D map with outlines](https://sanborn-maps.crschmidt.net/eau-claire-1883/map/) · [3D model](https://sanborn-maps.crschmidt.net/eau-claire-1883/3d/)
- **Data:** [`buildings/buildings.geojson`](buildings/buildings.geojson) (4,494 parts) · [`buildings/totals.csv`](buildings/totals.csv) · [`map/generated/sheets.geojson`](map/generated/sheets.geojson)

See [`atlases/README.md`](../README.md) for the shared folder layout, `buildings.geojson` schema, and height assumptions.

## Stage 1: Map Alignment (`map/`)

Twenty-three contiguous sheets and insets are placed and joined (`1b`, `1c`, `2`, `2b`, `3`, `4`, `5`, `5b`, `6`, `7`, `7b`, `8`, `8b`, `9`, `10`, `11`, `12`, `12b`, `13`, `13b`, `14`, `15`, `16`) into a 5 cm/pixel GeoTIFF in `EPSG:26915` (`79,280 × 49,190` px, ~34 MB). Six outlying lumber-mill insets not shown on the key map (`5c`, `6b`, `14b`, `14c`, `15b`, `16b`) are masked out in `map/by_hand.json`.

Five sheets (`2`, `3`, `4`, `9`, `10`) were placed automatically; the remaining 18 use street corners, ground tie points, or cross-sheet joins in `map/by_hand.json`. Because the aged 1883 paper is yellowed and frame washes are pale, `map/atlas.json` lowers `paint_color` from the default `14` to `8`.

### Fit Accuracy

| Validation check | Median error | 90th percentile |
| --- | ---: | ---: |
| Held-out surviving buildings (54 buildings across sheets 2–4, 5b, 6, 9–11) | 1.7 m | 4.7 m |
| Lot lines vs. modern parcels, fitted without parcels (40) | 1.5 m | 5.7 m |
| Lot lines near surviving old houses (3) | 0.9 m | 1.4 m |

- **Untested sheets:** Almost nothing survives on the lumber-mill sheets (`7`, `7b`, `12`, `12b`, `13`, `13b`, `15`, `16`), so those rely on street corners and neighboring sheets.
- **Possible better places:** For eight sheets (`1c`, `2b`, `6`, `7b`, `12`, `12b`, `13`, `13b`), `check` finds another spot nearby that matches modern buildings a little better. None of those matches is good, so the sheets stay where the street corners and neighbors put them.
- **Seam coverage:** Only 129 of 184,820 m² (< 0.1%) of painted buildings differ from the chosen sheet.

## Stage 2: Extracted Buildings (`buildings/`)

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 4,031 | 1,500,000 | 2,251,000 |
| Brick | 316 | 157,000 | 263,000 |
| Special (green) | 86 | 35,000 | 51,000 |
| Stone (blue) | 61 | 34,000 | 40,000 |
| **Total** | **4,494** | **1,725,000** | **2,604,000** |

### Accuracy and 1883-Specific Tuning

Because this atlas is 17 years older than Cambridge and Somerville, it required several adjustments:

- **Story-number reader:** Retrained the shared CNN in [`models/number_reader/`](../../models/number_reader/README.md) with 1,279 labeled crops from this atlas to match the 1883 handwriting.
- **Verification:** Claude reviewed nearly every part > 20 m² (correcting ~210). In a blind random sample of 160 parts ≥ 14 m², 128 had legible numbers and the dataset matched on **119 of 128 (93%)**—**104 of 108 (96%)** over 20 m² and **15 of 20** under 20 m². Eight of the nine discrepancies were corrected. No human has audited the readings.
- **Color & veneer handling:** `buildings/config.json` sets `pale_ink: 32` for faint ink, `min_green_over_blue: 3` to separate bluish-green workshops from stone, and `join_unwalled_parts: true` so brick-veneered wooden shops (yellow interior with a pink rim) stay single building parts.
- **Non-building cleanup:** Rivers, ponds, a flume, wells, bare foundations, and raised lumber tramways are excluded in `buildings/data/fixes.json`.

### Known Limitations

- **Small structures:** About 1 in 4 sampled numbers on parts under 20 m² was inaccurate, and 1,429 parts (almost all < 20 m² porches/sheds) have guessed heights.
- **Written heights and `1=2`:** Notes such as `38' TO EAVES` and `1=2` markers have not been applied, so grain elevators and churches may be too low.
- **Uncolored features & outlying mills:** Uncolored lumber-yard stacks and the 6 excluded outlying mill insets are not included.

## Rebuilding Locally

Eau Claire County's GIS layers are served via ArcGIS REST endpoints rather than static downloads, so run `fetch_reference.py` first to package them into `map/work/reference/`:

```sh
# 1. Fetch modern county reference layers and join the map
python atlases/eau-claire/map/fetch_reference.py
python -m georeference download atlases/eau-claire/map
python -m georeference join atlases/eau-claire/map
python -m georeference view atlases/eau-claire/map

# 2. Trace buildings and export GeoJSON
python -m buildings build atlases/eau-claire/buildings

# 3. Build and preview the 2D/3D site pages
python -m website build eau-claire-1883
python -m website serve
```

If the county has changed a layer since, its checksum no longer matches. `fetch_reference.py` prints the new ones to put in `map/atlas.json`.

## Reference Data Credits

- **Scans:** [Library of Congress](https://www.loc.gov/item/sanborn09538_001/) (public domain)
- **Modern buildings, roads, and parcels:** Eau Claire County GIS (`BaseLayers/Building_Footprints`, `BaseLayers/Road_Centerline`, `EauClaire_Parcels`)
