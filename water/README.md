# Hydrants and Water Pipes

Sanborn maps draw the fire hydrants and water mains in the streets. This finds them on an atlas's scans, reads hydrant types and pipe sizes, and writes them as GeoJSON.

A solid dot is a hydrant, and the letter next to it is its type: `L.` for Lowry, `B.` for Boston and `P.` for Post. Lowry hydrants are mostly drawn on the main itself, often in the middle of a crossing. Two dashed lines side by side are a water pipe, with a label such as `6" W. PIPE`. `(F.S.)` marks the separate fire service.

So far it has only been run on [Boston](../atlases/boston/README.md):

| File | What it has |
| --- | --- |
| [hydrants.geojson](../atlases/boston/water/hydrants.geojson) | 6,790 hydrants: 2,949 Post, 2,760 Lowry, 918 Boston and 163 of unknown type |
| [pipes.geojson](../atlases/boston/water/pipes.geojson) | 14,706 drawn stretches of pipe, 373 km in all. 8,634 have a size |
| [links.geojson](../atlases/boston/water/links.geojson) | 2,807 guessed stretches between drawn pipes, 177 km in all |

**A street without pipes here may well have had one.** Most mains are only drawn near corners, some streets have none drawn, and some that are drawn were missed.

**Links are guesses.** Nothing in `links.geojson` is on the maps. Every feature has an `evidence` property, `drawn` or `inferred`, so that the two can't be mixed up.

## Running it

You need an atlas that is [joined from several volumes](../georeference/README.md#an-atlas-in-several-volumes), with its scans and today's streets downloaded. `read` also needs macOS with Swift.

```sh
python -m water search atlases/boston   # find dots and pipes on every scan
python -m water read atlases/boston     # read the lettering along the pipes
python -m water save atlases/boston     # join the sheets and write the results
```

For Boston's 862 sheets, `search` and `read` took roughly an hour each, and `save` a few minutes. `search` and `read` skip sheets that are done, so they can be stopped and started again. After you change how things are found or read, raise `VERSION` in [sheets.py](sheets.py), and both start over.

| In `atlases/<city>/water/` | What it is |
| --- | --- |
| `hydrants.geojson`, `pipes.geojson`, `links.geojson` | The results |
| `by_hand.json` | Dots that were judged by eye, if there are any |
| `work/` | Progress. Not in Git |

## How it works

1. **Find the dots** ([hydrants.py](hydrants.py)) and **the pipes** ([pipes.py](pipes.py)) among the ink on each scan ([ink.py](ink.py)). On the scans, symbols have the same size on every sheet, whatever its scale. Pairs of dashes are joined where each is the other's best continuation, which keeps neighboring mains apart.
2. **Sort the dots** ([letters.py](letters.py)). Two small neural networks drop boilers, compass needles and the like, and read the letter.
3. **Read the labels** ([labels.py](labels.py)). The strip along each pipe is straightened, and macOS reads it both ways up.
4. **Join the sheets** ([merge.py](merge.py), [city.py](city.py)). Neighboring sheets draw the same streets along their edges. Hydrants up to 12 m apart and pipes up to 6 m apart become one.
5. **Guess the links** ([links.py](links.py)). Two drawn ends are linked if they face each other, their printed sizes don't disagree, and nothing stands in between, over at most 200 m.

## Correcting and training

To overrule the networks, list dots in `by_hand.json` and run `save` again:

```json
{ "1-35-4854-5313": "L", "2-19-4899-766": "not" }
```

The name is the volume, the sheet, and the place on the scan. Hydrants have it as `dot`. For other dots, it comes from `work/marks/<sheet>.json`, and `<sheet>.npy` has their pictures in the same order. The kinds are `L`, `B`, `P`, `unknown` for a hydrant without such a letter, and `not` for anything else. Pipes and sizes can't be corrected this way yet.

The networks are in [model/](model/), with the 1,151 labeled pictures that they were trained on: 364 Post, 292 Lowry, 153 Boston, 112 unknown, and 230 that aren't hydrants. Claude labeled them by eye, some at random and some because an earlier network was unsure. To add what is in `by_hand.json` to them and train again:

```sh
python -m water train atlases/boston
```

For an atlas with other letters, change `CLASSES` and `TYPES` in [letters.py](letters.py) and label a few hundred dots first.

## What each feature has

| Property | Meaning |
| --- | --- |
| `type` | `Lowry`, `Boston`, `Post` or null. Some hydrants, mostly on private ground, say `HYD.` or `D.H.` instead |
| `type_on_other_sheets` | Other types that neighboring sheets print. `type` is from the sheet that the joined map shows |
| `size_inches` | The printed size, or null if none was read. Often none is printed |
| `service` | `ordinary`, `high service` (`H.S.`), `fire service`, or null if no label was read |
| `label` | The label as the machine read it |
| `sheet`, `also_on` | The sheet that the position comes from, and others that draw the same thing |
| `confidence`, `type_confidence`, `size_confidence` | From 0 to 1, for sorting. They are not measured chances of being right |
| `far_from_street` | True if it is more than 16 m from any street of today. Only a warning: many streets are gone |
| `connects`, `follows`, `sizes_printed` | For links: the two pipes, whether it runs straight or along today's street, and how many of the two have a printed size |

## How well it works

Claude compared the results with the map by eye, in random windows of 90 by 90 m that hadn't been used for tuning. Counts are approximate. The last 40 windows, 5 from each volume, were checked after the final change:

| Volume | Hydrants found | Missed | Pipes found | Missed | Sizes read | Wrong |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0 | 47 | 6 | 26 | 0 |
| 2 | 7 | 0 | 23 | 0 | 14 | 0 |
| 3 | 3 | 0 | 23 | 1 | 20 | 0 |
| 4 | 5 | 0 | 15 | 1 | 11 | 0 |
| 5 | 6 | 0 | 17 | 1 | 9 | 0 |
| 6 | 6 | 0 | 25 | 2 | 18 | 0 |
| 7 | 3 | 0 | 5 | 0 | 3 | 0 |
| 8 | 4 | 0 | 14 | 1 | 8 | 0 |
| **All** | **44** | **0** | **169** | **12** | **109** | **0** |

Nothing was found that isn't drawn, but 2 hydrants were there twice. One hydrant's letter wasn't read.

The 48 windows before that had 49 hydrants with none missed, and about 10 missed pipes next to 182 found. Of 124 sizes, 3 were wrong. Two of those came from a rule for misread numbers, which was then fixed.

Of the links, 24 random ones were checked just before the last changes. All of them stayed in their street and joined equal sizes. Whether a main really ran there can't be told from the maps.

## Known limits

- **Missed pipes** are mostly short: stubs to hydrants, pieces with fewer than three pairs of dashes, and pipes inside painted buildings. Dashes that run together into bars are missed too, as on sheet 18 of volume 6.
- **Some sizes are still wrong.** A label that the machine reads as `A"` counts as 4, but 2 of about 20 were really 8. About 85 pipes have such a label.
- **Some things are there twice,** where neighboring sheets are placed too far apart on the joined map.
- **Sheets can disagree.** Where two print different sizes for one main, both are kept side by side.
- A fire service pipe whose label wasn't read has null as its `service`, not `fire service`.
- The limits for sizes and distances were set on Boston's sheets. For another city, check a random sample first.
