# Streets

This traces the streets of one Sanborn volume: a middle line for each stretch of street between two intersections, with its name, its width and whether the street still exists.

**This is a first version.** It has only been run on volume 4 of [Boston](../atlases/boston/README.md), South Boston and northern Dorchester: [streets-4.geojson](../atlases/boston/streets/streets-4.geojson) has 1,150 stretches, 103 km in all.

## Running it

You need the joined map's `generated/sheets.geojson`, the volume's scans, and today's streets from `fetch_reference.py`. Reading also needs macOS with Swift.

```sh
python -m streets read atlases/boston 4    # read the lettering, about half a minute a sheet
python -m streets trace atlases/boston 4   # trace the streets
```

Both keep what is finished, so they can be stopped and started again. After you change how streets are traced, delete `streets/work/tiles/4` in the atlas's folder.

| In `atlases/<city>/streets/` | What it is |
| --- | --- |
| `index/<volume>.txt` | The streets in the volume's printed index, one on each line |
| `index/unchecked/` | Rough lists that were read by machine |
| `streets-<volume>.geojson` | The result |
| `work/` | Progress. Not in Git |

### Adding a volume

Names are matched to the volume's printed index, so a wrong index gives wrong names. Lists for Boston's other seven volumes are in `index/unchecked/`, with many mistakes. Compare one with the index on the volume's scans (`ind1.jp2` and so on), correct it, and move it up to `index/`. `trace` stops if the list isn't there.

The printed index isn't complete. It leaves out most side streets that are cut off at the edge of the volume, and now and then another one. So `trace` also takes names from the sheets, and prints each with its page so that you can check it. Such a name has to:

- end in a shortened kind, such as `St.` or `Av.`. A note like "Bowling Alley" spells it out.
- be read clearly at three or more angles, or once if another volume's list has it too.
- not be a misreading or a part of a name in the index, such as "Fourth St." in "Fourth St. Baptist Church".
- not be an index name spelled differently on the next sheet. Howes Avenue is "Hawes St." on the sheet beside it.

In volume 4 this leaves five: Maple Street, Hamlet Street, Holden Street, Everett Avenue and Thatcher Road. All but Maple Street are only corners that lie in another volume's part of the map, so they aren't in the result.

## How it works

1. [edges.py](edges.py) finds what bounds a street: lot lines, curbs, walls and painted buildings. Lot lines are often broken, so strokes that lie on one line are joined across gaps of up to 2.2 meters. This is what keeps the streets from leaking into the lots.
2. [laid.py](laid.py) lays the edges of every whole page on the ground. The joined map shows only one sheet in each place, and its cuts can hide the edge of a street.
3. [space.py](space.py) takes the open ground that modern streets or lettered names fall in, thins it to lines, and cleans up the junctions.
4. [centerlines.py](centerlines.py) moves each line halfway between the two edges and measures the width. A line has to earn its place: by a name, a modern street beside it, or two edges that stay the same distance apart.
5. [pages.py](pages.py), [lettering.py](lettering.py) and [labels.py](labels.py) read the pages and match names to the index.
6. [volume.py](volume.py) traces the map in tiles of 400 meters and joins them. [sections.py](sections.py) names the stretches and writes them.

## What each stretch has

| Property | Meaning |
| --- | --- |
| `name` | The street's name, as the index prints it if it is there, or null |
| `in_index` | Whether the volume's printed index has that name. `false` means that it was only found on a sheet |
| `name_from` | `read here`, `read poorly`, `carried on` from the next stretch of the same street, or `modern name in the index` |
| `width_ft` | The measured width between the edges, in feet |
| `printed_width_ft` | The width printed on the map, if it was read and agrees with the measured one |
| `sheets` | The sheets that it lies on |
| `confidence` | `high`, `medium` or `low`, from how many kinds of evidence agree |
| `modern` | `same`, `renamed`, `gone`, or `unknown` where no old name was found |
| `modern_name` | Today's street in the same place, if there is one |
| `length_m`, `steady` | Its length, and the share of it where the width holds |

## How well it works

Claude checked 12 random windows of volume 4 by eye, before some names were corrected: 57 streets were right, 7 were off the middle or broken, 5 were missed, and 6 lines weren't streets.

- **Names:** 1,071 stretches have one and 79 don't. About half of them come from the modern street in the same place, where the index has that name too.
- **Widths:** 422 stretches have a printed width, and 91% measure within 2 feet of it. That flatters the result. Printed numbers are only kept when they are close to the measured ones, which were also adjusted with their help.

## Known limits

- **Don't rely on `renamed` or `gone` yet.** Nobody has checked them. `gone` only means that no modern street runs within 9 meters in the same direction, so a street that shifted also counts.
- Shore roads, rail tracks and the edge of the volume cause most of the wrong lines. Tracks along a street can pass for its edge, or double the street.
- Squares and very wide crossings have no single middle line, so their lines are rough.
- Empty lots can look like streets.
- Part of L Street has its modern name, Summer Street Extension. Thornley Street is missing.
