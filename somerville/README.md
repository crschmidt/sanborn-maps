# Somerville, Massachusetts, 1900

Every sheet of Somerville's atlas, placed on the ground and joined into one map with the [`georeference`](../georeference/README.md) tools.

The atlas is the [Sanborn Fire Insurance Map from Somerville](https://www.loc.gov/item/sanborn03849_001/) at the Library of Congress. It has sheets 1 to 114, 122 and 124. Eight insets show other ground than the rest of their sheet, so they are placed on their own: 39b, 69b, 69c, 73b, 84b, 105b, 110b and 122b.

The catalog dates the atlas 1900, but the key map is stamped “Corrected” and sheets 122 and 124 were added in December 1923. Not everything on it is from 1900.

## How well the sheets fit

A person looked over the whole joined map on 2026-12-31 and found no major problems in the fit. The files in `generated/` are from that map. These are the measurements:

| Check | Typical error | 9 in 10 are within |
| --- | --- | --- |
| Groups of today's buildings, hidden from the fit | 0.9 m | 2.6 m |
| Lot lines and today's parcels, fitted without the parcels | 1.1 m | 2.8 m |
| The same buildings on the [Cambridge map](../cambridge/README.md) of 1900 | 2.1 m | 5.0 m |

The search placed 102 of the 124 sheets and insets by itself. The other 22 use street corners and other places read by eye, mostly because little on them still stands.

These are less certain than the numbers above:

- **Sheets 110 to 114, and insets 105b and 110b.** Almost everything on them is gone. Street corners and their neighbors hold them. Sheet 109 beside them is held by ten houses on Mansfield and Medford Streets, matched by hand. Where they overlap the Cambridge map, 113 is about 4 m from it and 114 about 6 m.
- **Inset 69b**, a grease works on the Mystic River. Its street, its shore and its buildings are all gone, so it is only where the key map shows it. It could be tens of meters off.
- **Inset 84b.** Its few hidden buildings land about 11 m off, though its lot lines are within about 2 m.
- **Sheets 76, 89 and 91.** More than half of what 76 and 91 share with their neighbors is over 4 m apart (76 with 75, and 91 with 78 and 92). Sheet 89 is about 4 m from the Cambridge map.
- **Inset 69c** and sheets **20, 22 and 35** have few or no buildings to check. Today's parcels hold 20, 22 and 35 in place. Fitted without the parcels, they are typically 2.5 to 5.5 m off.

## The joined map

`python -m georeference join somerville` writes it to `work/map.tif`, with 5 cm pixels. It is too large to keep here.

- **Paper.** The scans are about 40 levels (of 255) darker at their edges than in the middle. That is taken out, and all the paper has one color. The original scans aren't changed.
- **Seams.** They run along streets, and were found without any lines drawn by hand. Some street names appear twice or are cut, because both sheets draw them.
- **Left out.** About 1,300 m² of 1,363,000 m² of painted buildings differ from every sheet that is shown. Most of that is buildings that two sheets draw a few meters apart, so they aren't really missing.
- **Two dates.** Sheet 122 was drawn over 20 years later than sheet 4. Where they overlap, the map shows 122.

## Files

These were written by hand:

| File | What it has |
| --- | --- |
| `atlas.json` | Which atlas this is, and where today's buildings, streets and parcels come from |
| `key_map.json` | Where the index page shows each sheet, and 26 street corners on it |
| `by_hand.json` | Points on the 22 sheets that the search can't place, and the outlines of the insets |

Claude read the positions in the last two from the scans. `python -m georeference points somerville` makes a page for checking them.

| Positions | Checked by a person |
| --- | --- |
| Outlines of the 8 insets | Yes, all of them, on 2026-12-31 |
| Middles of the 121 sheets on the key map | Yes, all of them, on 2026-12-31 |
| Street corners on the key map | Not yet |
| Street corners on sheets | Not yet. A person looked at some and found several that were off, so all of them are being read again. |
| Houses, and places that two sheets share | Not yet |

**These files can't make everything again yet.** From a clean start, `find` stops at sheet 113. One point in `by_hand.json`, a corner on Somerville Avenue that sheets 109 and 111 share, throws it off, because the two sheets draw that corner differently. Without that point, `find` puts 121 of the 124 sheets in exactly the same places as `rough.json`. After `fit`, sheets 108 to 114 end up as much as 9 m from where they are here, and it isn't clear which is right. On the map here, sheets 109 and 111 are about 10 m apart where they meet.

The commands made these, in `generated/`. They are kept here because making them takes a while.

| File | Made by | What it has |
| --- | --- | --- |
| `pages.json` | `download` | The scans, from the library's catalog |
| `rough.json` | `find` | About where each sheet goes |
| `placements.json` | `fit` | Each sheet's straight placement: `[east, north] = matrix × [x, y, 1]`, from scan pixels to meters in EPSG:26986 |
| `matches.csv` | `fit` | The matched points that the bend is worked out from. The bend makes the straight placement more exact. |
| `sheets.geojson` | `join` | The outline of each sheet's part of the joined map |

Today's buildings come from the cities of [Somerville](https://github.com/crschmidt/open-somerville) and [Cambridge](https://github.com/burhanazeem/open-cambridge). The parcels are from [MassGIS](https://www.mass.gov/info-details/massgis-data-property-tax-parcels), through Open Somerville. The streets are © OpenStreetMap contributors, under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/).
