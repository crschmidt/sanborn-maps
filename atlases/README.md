# Atlases

Each city in `atlases/` is a self-contained data directory. It holds the configuration, hand corrections, generated outputs, and site copy for one historical Sanborn atlas, separate from the shared pipeline code.

## Included Atlases

- [**Cambridge, MA (1900)**](cambridge/README.md) — 35,396 building parts traced from a pre-joined GeoTIFF.
- [**Somerville, MA (1900)**](somerville/README.md) — 124 sheets and insets georeferenced and joined; 28,828 building parts.
- [**Eau Claire, WI (1883)**](eau-claire/README.md) — 23 sheets and insets georeferenced and joined; 4,494 building parts.
- [**Boston, MA (1895–1900)**](boston/README.md) — 862 sheets and insets from eight volumes, georeferenced and joined. Buildings aren't traced yet.

## Standard Folder Layout

Every atlas uses the same three-folder structure (Cambridge omits `map/` because its GeoTIFF was joined externally):

```text
atlases/<city>/
├── README.md              # Source, quality metrics, atlas-specific quirks, rebuild commands
├── map/                   # Stage 1 (georeference)
│   ├── atlas.json         # Library of Congress item, CRS, scale, modern reference layers
│   ├── key_map.json       # Sheet centers and street corners on the atlas index page
│   ├── by_hand.json       # Insets, manual control points, scale overrides, newer-sheet priority
│   ├── generated/         # Checked-in placement outputs (pages.json, rough.json, placements.json, matches.csv, sheets.geojson)
│   └── work/              # Gitignored: downloaded scans, reference data, joined map.tif
├── buildings/             # Stage 2 (buildings)
│   ├── config.json        # Map location, CRS/origin, color thresholds, map shortcuts
│   ├── data/              # Hand corrections tied to map pixel coordinates
│   ├── buildings.geojson  # Exported building parts in WGS 84 (longitude/latitude)
│   ├── totals.csv         # Floor area summary by construction material
│   ├── web/               # Packed meta.json and parts.json for the 3D viewer (Cambridge also has a standalone index.html)
│   └── work/              # Gitignored: intermediate tracing, crops, and network readings
└── website/               # Stage 3 (website)
    ├── about.json         # Site metadata, slug, closeup/example coordinates
    ├── fit.html           # Alignment notes for the overview page
    ├── source.html        # Scan and reference data credits
    ├── model.html         # 3D model notes (optional)
    └── model.jpg          # 3D model preview image (optional)
```

## Shared Output Schema

### `buildings.geojson`

Each feature is one building part (a polygon in WGS 84 longitude/latitude) with these properties:

| Field | Meaning |
| --- | --- |
| `id` | 0-based integer index of the building part in the export. |
| `group` | Integer ID shared by touching building parts (a single house or an entire attached row). |
| `material` | Construction type from map color: `wood` (yellow), `brick` (pink), `stone` (blue), `special` (green), `fireproof` (tan), or `iron` (gray). Only Boston is traced for `iron`. |
| `stories` | Number of stories (e.g. `2.5` for `2½`). |
| `basement` | `true` if marked with `B` (e.g. `2½B`). |
| `height_m` | Estimated height in meters (to the tip for spires). |
| `spire` | `true` if the part is rendered as a tapered spire. |
| `mansard` | `wood` or `iron` if the map marks a French (mansard) roof of that kind, otherwise `null`. Only Boston is read for these. |
| `mansard_stories` | Stories inside the French roof: `1` or `2`, or `0` without one. `stories` already includes them. |
| `ground_sq_ft` | Ground footprint area in square feet, measured to the outside of the walls. |
| `stories_source` | How the story count was determined: `read` (CNN), `eye` (manual/Claude review), `noted` (written height on map), or `guess` (inherited from neighbor or defaulted to 1). |
| `confidence` | Model confidence score (`0` to `1`). Always `1` for `eye`/`noted` and `0` for `guess`. |

### Height Assumptions

Sanborn maps record story counts rather than measured heights (except for occasional notes like `30' TO EAVES`). Where no written height is used, `buildings` converts stories to meters using:

| Component | Wood, special | Brick, stone, fireproof, iron |
| --- | ---: | ---: |
| Ground to first floor | 0.6 m (1.2 m with basement) | 0.6 m (1.2 m with basement) |
| First story | 3.2 m | 4.0 m |
| Each additional story | 3.0 m | 3.3 m |
| Half story | 1.7 m | 1.7 m |
| Large building, Boston only | | 0.75 m more for each doubling of the ground area above 75 m², up to 2.6 m at 800 m² |

The last line is the `size_bonus` setting. It doesn't apply to one-story buildings. A label such as `1=3` counts as 3 stories here.

We measured it on 357 brick, stone and fireproof buildings in Boston with both a story number and a height in feet, read by eye by Claude. They are in [boston/printed-heights.json](boston/printed-heights.json), in pixels of the joined map. Testing on parts of town left out of the fit, the average error fell from 5.8 to 5.0 feet, and the heights are no longer too low on average. Without the size, the best we could do was 5.4. Buildings with the same number differ a lot: the middle 80% of those marked `4` or `4B` are 43 to 57 feet tall.

**Trust it less for row houses.** The map seldom prints their heights. Nine brick houses and flats marked `3` or `3B` are 30 to 37 feet, where this table gives about 39 for `3B`. We found only four wooden buildings with a height, too few to change the figures for wood.

Roofs are flat except for spires and French roofs. A French roof has steep sides in the 3D viewer, drawn inside `height_m`, so it makes no building taller. Total floor area in `totals.csv` multiplies `ground_sq_ft` by `stories` (counting half stories as 0.5 and excluding basements).

### `buildings/data/` Corrections

Hand corrections are stored as map pixel coordinates (from the top-left corner of the GeoTIFF) rather than polygon IDs, so they remain valid if tracing parameters change:

| File | Purpose |
| --- | --- |
| `stories_by_eye.json` | Manual story readings (override CNN predictions; `null` means no number is present). |
| `mansards_by_eye.json` | French roofs read by eye, such as `{"x": 1, "y": 2, "mansard": "iron 2"}`. Use `wood`, `iron`, `wood 2`, `iron 2`, or `null` if there isn't one. |
| `height_notes.json` | Explicit heights from map text (`wall_ft`, `spire_ft`, or `"stories": "1", "as_tall_as": "2"` for `1=2`). |
| `checks.json` | Answers from the `check` page: what was shown for a building, and whether its shape, type, stories, height and French roof are right. Only a record. Nothing reads it back into the model. |
| `towers.json` | Polygon corners and wall/tip heights in feet for dashed-line towers and spires. |
| `fixes.json` | Targeted edits to remove false positives (water, stains), trim, recolor, or force 1 story. |
| `extra_walls.json` | Interior walls missed by automatic tracing. |

## Adding a New City

1. **Georeference and join the atlas (`map/`):** Create `atlases/<city>/map/` with `atlas.json`, `key_map.json`, and `by_hand.json`, then run the `georeference` pipeline to produce `map/work/map.tif`. See [`georeference/README.md`](../georeference/README.md#adding-a-new-atlas).
2. **Configure building extraction (`buildings/`):** Create `atlases/<city>/buildings/config.json` pointing to `../map/work/map.tif` (see [Somerville's](somerville/buildings/config.json) or [Eau Claire's](eau-claire/buildings/config.json) for examples). Set `origin_x` and `origin_y` to the top-left corner of `map.tif` in its CRS.
3. **Trace and tune colors:** Run `python -m buildings build atlases/<city>/buildings`, then inspect sample areas with `view` and `missed`. If colors are paler or darker than Cambridge's, tune `colors` (and optionally `join_unwalled_parts`) in `config.json`, clear `buildings/work/`, and rebuild. See [`buildings/README.md`](../buildings/README.md).
4. **Check story numbers:** Compare network predictions against the map. If the atlas's lettering style differs significantly, add labeled examples to `models/number_reader/labels/` and retrain. Use `review` and `answer` to fill in missed or uncertain parts, then re-run `assemble` and `export`. If the city has buildings of more than 6 stories, look for those by eye too: some come out with a wrong, smaller number and a high confidence score. See [Limits of Number Reading](../buildings/README.md#limits-of-number-reading).
5. **Add to the public site (`website/`):** Create `atlases/<city>/website/` with `about.json` and the HTML summary fragments, then run `python -m website build`. See [`website/README.md`](../website/README.md).
