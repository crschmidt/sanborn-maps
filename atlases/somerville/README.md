# Somerville, Massachusetts (1900)

Georeferenced mosaic and 3D building dataset for Somerville, Massachusetts, built from the [Library of Congress 1900 Sanborn atlas](https://www.loc.gov/item/sanborn03849_001/) (sheets 1–114, 122, and 124, plus 8 insets: `39b`, `69b`, `69c`, `73b`, `84b`, `105b`, `110b`, `122b`).

- **Interactive viewers:** [Overview](https://sanborn-maps.crschmidt.net/somerville-1900/) · [2D map with outlines](https://sanborn-maps.crschmidt.net/somerville-1900/map/) · [3D model](https://sanborn-maps.crschmidt.net/somerville-1900/3d/)
- **Data:** [`buildings/buildings.geojson`](buildings/buildings.geojson) (28,828 parts) · [`buildings/totals.csv`](buildings/totals.csv) · [`map/generated/sheets.geojson`](map/generated/sheets.geojson)

*Date note:* Although cataloged as 1900, the key map is stamped "Corrected" and sheets 122 and 124 were added in December 1923. Where sheet 122 overlaps sheet 4, the joined map shows sheet 122.

See [`atlases/README.md`](../README.md) for the shared folder layout, `buildings.geojson` schema, and height assumptions.

## Stage 1: Map Alignment (`map/`)

Automatic search placed **102 of 124** sheets and insets; the remaining 22 use manual control points in `map/by_hand.json` (mostly in areas extensively redeveloped since 1900). Page vignetting (~40/255 darker at scan edges) is normalized during `join`, and seams are routed automatically along streets.

### Fit Accuracy

| Validation check | Median error | 90th percentile |
| --- | ---: | ---: |
| Held-out groups of surviving buildings | 1.0 m | 2.5 m |
| Lot lines vs. modern parcels (fitted without parcels) | 1.1 m | 2.8 m |
| Shared buildings along the [Cambridge 1900](../cambridge/README.md) border | 2.3 m | 5.8 m |

- **Human verification:** All 8 inset outlines and all 121 key-map sheet centers were checked by a person, and an earlier full mosaic was reviewed end-to-end. A subsequent refit (correcting sheets 8 and 108 after re-reading control points from close-ups) shifted 108 of 124 sheets by < 0.5 m; the updated mosaic and individual street-corner tie points have not yet had a full human pass.
- **Less-certain areas:**
  - **Sheets 111–114:** Rough fit—the elevated McGrath Highway erased nearly all buildings and shifted streets (3–10 m offset where overlapping Cambridge).
  - **Sheet 110 and insets 105b, 110b:** Little survives; anchored by street corners and neighbors (sheet 109 is anchored by 10 hand-matched houses on Mansfield and Medford Streets).
  - **Inset 69b** (Mystic River grease works): Positioned from the key map alone; may be tens of meters off.
  - **Inset 84b:** Lot lines align within ~2 m, though few surviving buildings land ~10 m off.
  - **Sheets 76, 78, 89, 91:** Neighboring sheet edges disagree by > 4 m across parts of their overlap; sheet 89 is ~5 m from Cambridge.
  - **Inset 69c and sheets 20, 22, 35:** Few surviving buildings; modern parcels hold sheets 20, 22, and 35 in place.
- **Seam coverage:** About 1,100 m² of 1,363,000 m² (< 0.1%) of painted buildings differ from the chosen sheet, mostly due to minor multi-meter disagreements between overlapping sheets.

## Stage 2: Extracted Buildings (`buildings/`)

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 27,603 | 12,840,000 | 26,024,000 |
| Brick | 950 | 1,170,000 | 3,247,000 |
| Special (green) | 157 | 100,000 | 149,000 |
| Stone | 112 | 51,000 | 66,000 |
| Fireproof (tan) | 6 | 3,000 | 16,000 |
| **Total** | **28,828** | **14,163,000** | **29,501,000** |

### Accuracy and Atlas-Specific Notes

- **Ordinary buildings:** In a random sample of 200 parts ≥ 14 m², 182 had legible numbers and the CNN matched Claude on **180 of 182 (99%)** (both mismatches were fixed). No human has audited the readings.
- **Large buildings:** Heavy industrial lettering lowered raw CNN agreement (~82% on the largest 160 parts, 91% on the next 300), so nearly every building over ~160 m² was reviewed twice and corrected.
- **Manual readings & guesses:** 1,459 story numbers were read by Claude (mostly where stable `X` marks or text crossed the digit); 7,420 parts (mostly porches and sheds) had no findable number and inherit a neighbor's height or 1 story.
- **Color & wall tuning:** `buildings/config.json` adjusts thresholds for Somerville's paler pink brick and darker green shops. Packing plants with broken interior walls were separated in `buildings/data/extra_walls.json`, and John P. Squire's fireproof smokehouse was tagged in `buildings/data/fixes.json`.

### Known Limitations

- Gray iron-clad buildings are not traced.
- Printed height notes (`40' TO EAVES`), spires/towers, and `1=2` tall-story markers have not yet been applied, so churches and halls are under-estimated.
- Some adjacent stables remain merged into one part, and a few small (< 100 m²) colored areas are missed (`python -m buildings missed atlases/somerville/buildings`).
- Building positions inherit sheet alignment accuracy (sheets 111–114 are approximate).

## Rebuilding Locally

```sh
# 1. Join the 5 cm GeoTIFF using the checked-in sheet placements (~961 MB download, ~6 min join)
python -m georeference download atlases/somerville/map
python -m georeference join atlases/somerville/map
python -m georeference view atlases/somerville/map

# 2. Trace buildings and export GeoJSON (~8 min)
python -m buildings build atlases/somerville/buildings

# 3. Build and preview the 2D/3D site pages
python -m website build somerville-1900
python -m website serve
```

The published data was made with an earlier version of the number reader, so a rebuild changes some story counts. See [the reader's notes](../../models/number_reader/README.md#which-data-used-which-networks).

## Reference Data Credits

- **Scans:** [Library of Congress](https://www.loc.gov/item/sanborn03849_001/) (public domain)
- **Modern buildings:** Cities of [Somerville](https://github.com/crschmidt/open-somerville) and [Cambridge](https://github.com/burhanazeem/open-cambridge)
- **Parcels:** [MassGIS](https://www.mass.gov/info-details/massgis-data-property-tax-parcels) via Open Somerville
- **Streets:** © OpenStreetMap contributors ([ODbL](https://opendatacommons.org/licenses/odbl/1-0/))
