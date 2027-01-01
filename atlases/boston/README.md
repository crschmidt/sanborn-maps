# Boston, Massachusetts (1895–1900)

One georeferenced map of Boston, joined from the eight volumes of the Sanborn atlas that the Library of Congress holds from 1895 to 1900. They also cover northern Brookline and a little of Milton. The map has 862 sheets and insets at 5 cm per pixel (`309,220 × 315,340` px, 1.3 GB) in `EPSG:26986`. Buildings have only been traced downtown and in South Boston. The map isn't on the public site.

See [`atlases/README.md`](../README.md) for the shared folder layout, and [`georeference/README.md`](../../georeference/README.md#an-atlas-in-several-volumes) for how an atlas in several volumes works.

```text
atlases/boston/
├── fetch_reference.py   # Downloads today's buildings, parcels and streets
├── score_sample.py      # Scores the 3D model against downtown-sample.json
├── buildings/           # 3D model of downtown and South Boston
├── alarms/              # Fire alarm boxes
├── streets/             # Streets of volume 4
├── water/               # Hydrants and water pipes
├── volumes/1 … 8/       # One map folder for each volume, placed by itself
└── map/                 # atlas.json lists the volumes. The joined map is map/work/map.tif.
```

## Volumes

Distances are from `check`, after bending: the median, and the distance that 9 in 10 are within. Buildings were hidden from the fit, and lot lines were measured with a fit that didn't use the parcels.

| Volume | Area | Year | Pieces | Buildings | Lot lines |
| --- | --- | ---: | ---: | --- | --- |
| [1](https://www.loc.gov/item/sanborn03693_008/) | Downtown, North End, West End, Beacon Hill | 1895 | 58 | 0.7 m, 2.0 m (772) | only 2 to measure |
| [2](https://www.loc.gov/item/sanborn03693_009/) | Back Bay, South End | 1897 | 86 | 0.9 m, 2.1 m (1,069) | 1.3 m, 3.1 m (456) |
| [3](https://www.loc.gov/item/sanborn03693_010/) | Roxbury, Mission Hill, Longwood | 1897 | 121 | 1.0 m, 2.6 m (2,756) | 1.4 m, 3.7 m (783) |
| [4](https://www.loc.gov/item/sanborn03693_011/) | South Boston, northern Dorchester | 1899 | 104 | 1.0 m, 2.5 m (2,440) | 1.3 m, 3.1 m (776) |
| [5](https://www.loc.gov/item/sanborn03693_012/) | East Boston, Charlestown | 1900 | 119 | 0.8 m, 1.9 m (2,637) | 1.4 m, 4.0 m (578) |
| [6](https://www.loc.gov/item/sanborn03693_013/) | Brighton, Allston, northern Brookline | 1898 | 134 | 1.4 m, 3.6 m (2,344) | 2.1 m, 5.3 m (1,972) |
| [7](https://www.loc.gov/item/sanborn03693_014/) | Jamaica Plain, Roslindale, West Roxbury | 1898 | 119 | 1.5 m, 4.3 m (2,973) | 1.8 m, 4.4 m (1,861) |
| [8](https://www.loc.gov/item/sanborn03693_015/) | Dorchester, Mattapan | 1899 | 121 | 1.2 m, 3.5 m (3,368) | 1.5 m, 3.0 m (814) |

These numbers come from places where old buildings or lots survive. Where the city has been cleared, there is little to measure, and the map can be further off than they suggest.

Two places on each sheet were also compared by eye with today's buildings and lots, 1,710 in all. 1,162 matched, 434 had nothing old left to compare, and 114 looked off. The sheets that were clearly off, mostly by 2 to 6 m, got points by hand in `by_hand.json`. Most of what was left alone is off by less than 2 m, or unclear.

## Known problems

- **Cleared areas:** expect errors of 5 to 10 m, and sometimes more, in the West End and around South Bay, lower Roxbury and Jackson Square.
- **Loosest pieces:** these may be tens of meters off: `7-40b` (Caledonian Grove), `8-100b` (a hardware factory), `8-38b` (Commercial Point), and `5-110` and `5-111` (Mystic Wharf). `3-84b` is about 10 to 15 m off.
- **Drawn loosely:** the Jamaicaway on `3-100` doesn't match the real road, though the houses around it do. On `8-82` and `8-94`, some rows of houses are about half a lot from today's, and it isn't clear which way they should go.
- **Gaps:** Volume 4's scans 76 and 77 are really sheets of San Francisco, which leaves a hole south of East Sixth Street in South Boston. Sheet 108 of Volume 7 isn't in the Library's scans, around Spring and Temple Streets in West Roxbury. Boston Common and the Fens were never drawn.
- **Pieces that stand apart:** The Country Club in Brookline (`6-115`, `6-115b`), the sewage pumping station (`4-67b`) and a coal wharf (`4-9b`) really were away from the other sheets.
- **Different years:** neighboring volumes can be up to five years apart, so a building at the edge of one may be missing from the next.
- **Searching again:** after a `find` from nothing, compare `rough.json` with the one here. Some sheets look right at the wrong block, and these were checked by their street names.

Pale brick needs a lower `paint_color` in volumes 1, 2, 3, 7 and 8. Some pages of volumes 1, 2 and 5 are mostly paint, so those set a `paper_color`.

## Buildings

`buildings/` has a 3D model of downtown and South Boston, with 61,816 building parts. [tracing-plan.md](tracing-plan.md) says how well it works, what is still wrong, and what is planned for the rest of the city.

To score the model, run `python atlases/boston/score_sample.py`. Add `-v` to list the mistakes. It uses [downtown-sample.json](downtown-sample.json), which has:

- **Places:** 300 building parts, read from the map by eye by Claude before seeing what the program had read. Half were drawn evenly from all the parts, and half by ground area. Each has its material, its stories as the map writes them, whether it has a French roof, and how good its outline was. Where the map gives no number, `stories` is empty. A part that covers several buildings lists them all.
- **Squares:** 40 random squares of 60 m, with the buildings in them that weren't traced.

Places are in pixels of the joined map, so this works after the buildings are traced again. The marks for outlines are only true for the trace of January 2027, and need another look after a new one. Don't train on these places, or choose settings with them.

## Other layers

| Layer | File | What is in it |
| --- | --- | --- |
| Fire alarm boxes | [alarm-boxes.geojson](alarms/alarm-boxes.geojson) | 561 boxes with their numbers: 520 in Boston, 39 in Brookline and 2 in Milton |
| Streets | [streets-4.geojson](streets/streets-4.geojson) | 1,150 stretches of street in South Boston and northern Dorchester, with names and widths. A first version |
| Hydrants | [hydrants.geojson](water/hydrants.geojson) | 6,790 hydrants with their types |
| Water pipes | [pipes.geojson](water/pipes.geojson) | 14,706 stretches of pipe that the sheets draw, 373 km in all. 8,634 have a size |
| Links between pipes | [links.geojson](water/links.geojson) | 2,807 guesses at how the drawn pipes connect, 177 km in all. These are not on the maps |

The guides say how each was made, how good it is, and how to make it again: [fire alarm boxes](../../alarms/README.md), [streets](../../streets/README.md), and [hydrants and water pipes](../../water/README.md). The streets and the links between pipes were partly made with data from OpenStreetMap, so its [license](https://www.openstreetmap.org/copyright) applies to those files.

## Rebuilding Locally

```sh
python atlases/boston/fetch_reference.py
python -m georeference download atlases/boston/map   # 837 scans, 6.6 GB
python -m georeference join --keep atlases/boston/map   # 46 minutes on 10 cores, with about 20 GB of free disk space
python -m georeference view atlases/boston/map
```

About 20 of the 46 minutes go to drawing the sheets, and 21 to writing the finished file. `--keep` leaves 5.3 GB of drawn tiles in `map/work/tiles`, so that the next `join --keep` only draws what changed. When nothing has changed, that takes 7 minutes before the 21 of writing the file. The plan for tracing the buildings is in [`tracing-plan.md`](tracing-plan.md).

## Reference Data Credits

- **Scans:** Library of Congress (public domain)
- **Modern buildings and parcels:** MassGIS
- **Modern streets:** © OpenStreetMap contributors, ODbL
