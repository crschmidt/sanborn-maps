# Cambridge, Massachusetts (1900)

3D building footprints and heights traced from *Insurance Maps of Cambridge, Mass.* (Sanborn-Perris Map Company, 1900), comprising **35,396 building parts**.

- **Interactive viewers:** [Joined 2D map](https://open-cambridge.crschmidt.net/sanborn-1900/) · [3D model](https://open-cambridge.crschmidt.net/sanborn-1900-3d/) (hosted on Open Cambridge)
- **Data:** [`buildings/buildings.geojson`](buildings/buildings.geojson) · [`buildings/totals.csv`](buildings/totals.csv)
- **Source scans:** [Harvard Map Collection, Harvard University](https://nrs.lib.harvard.edu/URN-3:FHCL:1076273) (172 sheets pre-joined into a 5 cm/pixel GeoTIFF)

See [`atlases/README.md`](../README.md) for the shared `buildings.geojson` schema, height assumptions, and `data/` correction file formats.

## Construction Summary

| Construction | Parts | Ground (sq ft) | All stories (sq ft) |
| --- | ---: | ---: | ---: |
| Wood frame | 32,337 | 17,727,000 | 35,097,000 |
| Brick | 2,687 | 3,189,000 | 8,421,000 |
| Fireproof (tan) | 76 | 162,000 | 432,000 |
| Stone | 88 | 159,000 | 269,000 |
| Special (green) | 208 | 152,000 | 268,000 |
| **Total** | **35,396** | **21,389,000** | **44,487,000** |

## Accuracy and Verification

- **Story numbers:** In a random sample of 195 parts, 163 had legible numbers and the CNN matched an independent reading by Claude on **157 of 163 (96%)**—and on **131 of 134 (98%)** when model confidence was ≥ 0.8. Errors found in that sample and across the largest buildings were corrected in `buildings/data/`. No new random sample has been taken since, and no human has audited the full set of readings.
- **Guessed heights:** About 6,800 parts (mostly porches and sheds without a printed number) inherit the height of the neighbor sharing the most wall, or default to 1 story.
- **Written heights and towers:** OCR (`buildings/ocr.swift`) plus manual review captured explicit heights such as `30' TO EAVES` and `1=2` on large buildings, and dashed-line towers/spires are defined in `buildings/data/towers.json`.

## Atlas-Specific Notes and Limitations

- **Water and paper stains:** Blue river/pond tint resembles stone, and aged paper stains resemble tan fireproof wash. `assemble` drops polygons with ink on less than 30% of their perimeter, and remaining false positives are removed in `buildings/data/fixes.json`.
- **Pale washes and mottled blue:** A looser secondary pass in `plan.py` captures pale blue/green buildings, and morphological closing fills ink pinholes in mottled stone fills.
- **6 vs. 9 and 3 vs. 5:** Because rotated `6` and `9` are indistinguishable, no building is assigned 9 stories. Largest buildings were re-read by eye to catch `3`/`5` confusions and roof lines misread as `1`.
- **`1=2` on small buildings:** Tall single-story (`1=2`) annotations were only checked on large buildings, so smaller ones may be under-estimated.
- **Spires and City Hall:** Maps usually record only total spire height, so spire base height is estimated at ~45% of total height. City Hall's tower has no printed height and is rendered at the surrounding roof height.

## Rebuilding Locally

Requires Python 3.13+ and ~2 GB of disk space (downloads the 259 MB GeoTIFF; ~20 minutes on a laptop):

```sh
python -m buildings build atlases/cambridge/buildings
```

The published data was made with an earlier version of the number reader, so a rebuild changes some story counts. See [the reader's notes](../../models/number_reader/README.md#which-data-used-which-networks).

To preview Cambridge's 3D viewer locally:

```sh
python -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/atlases/cambridge/buildings/web/
```
