# The joined map of Eau Claire, 1883

The sheets of Eau Claire's October 1883 Sanborn atlas, placed on the ground and joined into one map with the [`georeference`](../../georeference/README.md) tools.

The atlas is the [Sanborn Fire Insurance Map from Eau Claire, Eau Claire County, Wisconsin, 1883](https://www.loc.gov/item/sanborn09538_001/) at the Library of Congress. It has 17 scanned pages: the title/index page (`0000`), the key map (`0001`), and sheets 2 to 16.

Twenty-three contiguous sheets and insets are placed and joined: `1b`, `1c`, `2`, `2b`, `3`, `4`, `5`, `5b`, `6`, `7`, `7b`, `8`, `8b`, `9`, `10`, `11`, `12`, `12b`, `13`, `13b`, `14`, `15`, and `16`. Six outlying lumber-yard/mill insets not shown on the main key map (`5c`, `6b`, `14b`, `14c`, `15b`, `16b`) are masked out of their parent sheets in `by_hand.json`.

## How well the sheets fit

Because the aged 1883 paper is slightly yellow and the frame-building wash is pale, `atlas.json` sets `"paint_color": 8` (in Lab units, vs the default `14`) so yellow dwellings are detected cleanly.

From `python -m georeference check eau-claire/map`:

| Check | Typical error | 9 in 10 are within |
| --- | --- | --- |
| Groups of today's buildings, hidden from the fit | 1.4 m | 5.9 m |
| Lot lines and today's parcels, fitted without the parcels | 1.8 m | 5.7 m |
| Lot lines near old houses (parcel check) | 1.2 m | 1.4 m |

- Five sheets (`2`, `3`, `4`, `9`, `10`) were placed automatically by `find`; the other 18 sheets and insets use street corners, ground positions, or joins in `by_hand.json`.
- **Seams.** `join` writes `work/map.tif` (`79470 × 49300` pixels at 5 cm/pixel in `EPSG:26915`, ~32 MB Cloud-Optimized GeoTIFF) and `generated/sheets.geojson`. Only 578 of 186,189 m² (0.3%) of painted buildings are left out across sheet seams.

## Rebuild or view

```sh
python eau-claire/map/fetch_reference.py
python -m georeference download eau-claire/map
python -m georeference find eau-claire/map
python -m georeference fit eau-claire/map
python -m georeference check eau-claire/map
python -m georeference join eau-claire/map
python -m georeference view eau-claire/map
```

## Reference data

`fetch_reference.py` downloads and packages today's reference layers from Eau Claire County GIS into `work/reference/`:

- **Buildings:** `BaseLayers/Building_Footprints` (`28,474` polygons)
- **Streets:** `BaseLayers/Road_Centerline` (`3,349` drivable segments converted to Open Somerville's `streets.json.gz` format)
- **Parcels:** `EauClaire_Parcels` (`19,543` polygons)
