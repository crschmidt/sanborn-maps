# Reading Sanborn Maps: What to Know Before Transcribing

Sanborn maps were drawn to help insurance companies judge how likely a building was to burn. They show almost every building in a town: what it was made of, how many stories it had, how it was used, and where the nearest water was. This guide explains how to read them, for anyone who wants to transcribe one by hand, check a computer's readings, or write code for them.

It is based on the four atlases in this repository: [Boston](../atlases/boston/README.md) (eight volumes, 1895–1900), [Somerville](../atlases/somerville/README.md) (1900, with two sheets from 1923), [Cambridge](../atlases/cambridge/README.md) (1900) and [Eau Claire](../atlases/eau-claire/README.md) (1883). Other cities and years can differ, so read your own atlas's key first.

**How we know.** Most atlases have a printed key on their index map. We read ten of them: all eight Boston volumes, Somerville and Eau Claire. Cambridge's wasn't at hand. Each section says what comes from a key. _Our reading_ marks what we worked out from the maps, which could be wrong.

## Five things to know first

1. **Color is the building material.** Yellow is wood and pink is brick.
2. **The plain number in a corner is the number of stories.** `3B` is three stories and a basement.
3. **A number with a foot mark is in feet.** `47'` inside a building is its height, not 47 of anything else.
4. **A small `x`, `○` or `●` in a building is its roof covering.** It isn't a letter or a zero.
5. **Most other numbers aren't stories.** They are street numbers, wall thicknesses, pipe sizes and more. See [Traps](#traps).

## How an atlas is put together

![A whole sheet with a large 33 in two corners, rows of pink houses, a blue church, a compass star and a scale bar](images/whole-sheet.jpg)

_Sheet 33 of Boston's volume 2._

- **Sheets.** An atlas is a set of numbered pages, each showing a few blocks. The sheet's own number is large and bold in a corner. The thinner large numbers around the edge, such as `34` and `13` here, name the sheet that continues there. The key calls them "Reference to adjoining sheet."
- **Volumes.** Large cities fill several volumes. Each has its own sheet 1, and its own year: Boston's were published between 1895 and 1900. So neighboring parts of the city can be up to five years apart.
- **The index map.** It shows which part of town each sheet covers. Its colors only tell the sheets apart. They say nothing about materials. The printed key is here too.
- **The street index.** A separate page lists streets and house numbers with their sheets, then "specials": named factories, hotels, churches and so on. An asterisk means that the sheet shows only one side of the street. The list isn't complete: some side streets that are cut off at the edge of a volume, and now and then another street, are only named on the sheets. Be careful with names on side streets that are cut off at the edge of a sheet, as they can be spelled wrong: "Hawes St." is Howes Avenue, "Burrell Pl." is Burrill Place, and "Sydney St." is Sidney Street in the index. (_Our reading_, from Boston's volume 4.)
- **Insets.** A piece that didn't fit can be drawn in a box with a heavy black border, on a sheet where it doesn't belong geographically. Check its street names, and its own north arrow if it has one.

### North is rarely up

Sheets are turned to fit the streets on the page. Only 99 of Boston's 862 sheets and insets have north within 10° of straight up. Look for the compass star, whose long arrow points north.

Small lettering follows the buildings. We checked 39 height labels downtown, as drawn on their original sheets: 22 read upright, 14 read up the page, 3 read down it, and none was upside down. On a joined map, where sheets have been turned to put north up, a label can point any way.

### Scale

The title pages give 50 feet to an inch. Some sheets of less crowded areas use 100 feet to an inch, and say so under the title, as sheet 73 of Boston's volume 7 does. That is 121 of Boston's 862 sheets and insets, covering about 40% of the mapped area.

![Two wooden houses at the same ground scale. The right one is smaller, with thicker lines and larger lettering](images/two-scales.jpg)

_The same amount of ground from a 50-foot sheet (left) and a 100-foot sheet (right). On a joined map, the lettering and lines of a 100-foot sheet look twice as large._

## The key

These are the two parts of the key from Boston's volume 8. The other seven Boston keys and Somerville's give the same rules, with small differences in wording.

![The upper part of a printed key: colors, story numbers, roofs, fire walls, skylights, doors and partitions](images/key-top.jpg)

![The lower part of a printed key: stables, boilers, chimneys, windows, hydrants, the fire alarm and water pipes](images/key-bottom.jpg)

Eau Claire's key is shorter. It agrees on the marks that it shares with the others, and adds a few that are noted below.

## Colors

| Color | Meaning in the Boston and Somerville keys |
| --- | --- |
| Yellow | Frame (wood) |
| Pink | Brick |
| Blue | Stone |
| Gray | Iron |
| Tan | Fireproof construction |
| Green all over | "Frame special" |
| Green with a pink edge | "Brick special" |
| Pink with a blue edge | Brick with a stone front |
| Yellow with a pink line through it | Frame, with a brick wall dividing it |

Eau Claire's key has only yellow, red, blue and green. It says "red" for the color that looks pink on the scans.

**Specials.** The keys don't define the word. In the examples that we looked at, green marks uses such as paint shops, oil storage, blacksmiths and printers, so _our reading_ is an extra fire risk. Green doesn't replace the wall material: look at the edge.

The green is not one color. Most sheets have a bluish green, but Boston's sheet 1-25 has an olive that can pass for the yellow of wood.

![A downtown block of pink buildings with green rooms inside, yellow sheds behind, and ticks where the walls meet the street](images/colors.jpg)

_Broad Street, Boston. The green rooms marked `Oils` and `Paint Shop` are inside brick buildings._

**Strips along an edge.** The key shows a blue strip for a stone front. _Our reading_ is that other strips work the same way: a pink strip on a yellow building is a brick wall, a yellow strip on a pink one is a wooden wall, and a gray strip is iron, often labeled `IRON CLAD`. None of them is a narrow building of its own.

**Gray is easy to miss.** It can be nearly as pale as shaded paper, but paper in the shade stays a little yellow. Whole gray buildings are often labeled `IRON BLD'G`, and are mostly sheds, tanks and storehouses. We saw about 40 in all of Boston, against many more gray edges. The library's date stamps are gray too.

**Brick veneer.** Eau Claire has many buildings that are yellow with a pink rim, labeled `BRICK VENEERED`. Those are wooden buildings with a brick skin.

![Yellow stores with a pink rim labeled Brick Veneered, beside solid pink brick stores. A circled 15 is in the street](images/veneer.jpg)

_Kelsey Street, Eau Claire. The yellow stores with a pink rim are wood, and the solid pink ones are brick._

**Blue around land** is water. It is a band along the shore, not a building.

## Stories and heights

| Written | Meaning | Source |
| --- | --- | --- |
| `3` | 3 stories | Key |
| `3B` or `3&B` | 3 stories and a basement | Key for `3B` |
| `2½` | 2½ stories, probably with rooms under the roof | Our reading |
| `∧` | French (mansard) roof of wood | Key |
| `△` | French roof of iron | Key |
| `∧` or `△` with a `2` inside | A French roof two stories high | Key |
| `47'` | Height in feet, "at highest point of lowest front" | Key |
| `30' TO EAVES` | Height to the bottom edge of the roof | The words |
| `1=3` | 1 story, as tall as 3 | Our reading |
| `RAISED 6'` | Part of the roof stands 6 feet higher | Our reading |

**French roofs.** The number includes the story inside the roof, so a row house marked `3∧` has two regular stories and a third inside its French roof. The key doesn't say this, but the project's owner confirmed it, and the maps agree:

- Three Boston buildings marked `4∧` or `4B∧` have a yellow strip along one side labeled `SLATED 4TH` or `FR. 4TH`. So their 4th story is the wooden one with slates, which is the roof.
- Marked buildings are no taller than unmarked ones with the same number. Among downtown buildings with a printed height, `5` and `5B` have a middle height of 56 feet with the mark (42 buildings) and 65 without (23 nearby ones). For `4` and `4B` it is 47 feet (10) and 50 (43).

Write down both marks.

**`△` is rare.** We found only 34 on all of Boston's sheets, mostly on large downtown buildings such as the Post Office and the Equitable Building, and on the Hotel Vendome in Back Bay. A `∧` standing right on top of a `D` looks like one, but the line that closes it belongs to the letter.

![Yellow and pink row houses labeled Flats, some marked 3 with a small peak beside the number. Pink lines divide some of the yellow ones](images/flats.jpg)

_South Boston. Some of these are `3∧`, and the pink lines are brick walls between wooden houses._

**Tall single stories.** No key that we read explains `1=3`. We take it to mean one story that is as tall as three, because it turns up on car houses, sheds and workshops, and the second number was larger in every label that we read. Keep both numbers.

![A tan building with a round end, labeled Boston Chamber of Commerce, 5½B=7½B and 105 feet](images/taller-than-stories.jpg)

_The Boston Chamber of Commerce: `5½B=7½B` and 105 feet at the round end, and `6½&B` and 95 feet at the other._

**More than one number.** A building can have `4B` at one end and `3B` at the other. _Our reading_ is that the ground slopes or the building steps down. Record both, and where each one is.

## Lines and walls

| On the map | Meaning | Source |
| --- | --- | --- |
| Solid line around color | Outside wall | Our reading |
| Dashed line inside a building | Frame (wooden) partition | Key |
| Thick black line | "Probable fire stop" | Key |
| Two lines close together | Independent walls: each building has its own | Key |
| Ticks across the end of a wall | Fire wall rising above the roof, 6 inches for each tick | Key |
| Gap in a wall with a number | Opening on that story | Key |
| Curve over a gap, with a number or `ALL` | Iron doors on that story, or on all. Two curves are double doors | Key |
| Solid line just outside a brick building | Brick or metal cornice | Key |
| Dashed line just outside a brick building | Wooden cornice | Key |
| `12" 16" 16" 20"` beside a wall | Thickness of the wall at each story | Key |
| `S.` in a box with thick sides | Sheathed building. The thick sides are sheathed | Key |
| Thin line on bare paper | Edge of a lot or block | Our reading |

**Windows** are short strokes across an outside wall. Stand outside, look toward the building, and count strokes from the left: the first is the 1st story, the second the 2nd, and so on. A dot marks the stories that have an opening. A curve around them means iron shutters. This is in all the keys.

![Yellow and pink buildings beside a brick church, with groups of short strokes and dots along the walls](images/openings.jpg)

_The North End, Boston. The strokes with dots are windows. The pink strips are brick walls of wooden houses._

**Porches.** A yellow shape with a dashed outline against a house is usually a porch, and seldom has a number. Open sheds have a dashed side too. _Our reading_ is that a dashed outline means an open side. The key gives dashes only as partitions.

![Two wooden houses in large lots, with dashed porches facing the street](images/porches.jpg)

_Two houses in Roxbury. The porches are dashed, and the thin lines are lots._

## Marks inside buildings

| On the map | Meaning | Source |
| --- | --- | --- |
| `x` | Shingle roof | Key |
| `○` | Slate or tin roof | Key |
| `●` | Composition roof | Key |
| Large cross from corner to corner | Stable | Key |
| Small box with `E` or `ELV.` | Elevator | Key for `E` |
| Small box with `H` | Hatch | Key |
| Empty small box | Skylight that lights the top story | Key |
| Small box with a number | Skylight that lights that many stories | Key |
| Black bar | Boiler, lying flat. With a pink edge, it is set in brick | Key |
| Black dot with `U.B.` | Upright boiler | Key |
| Small pink box with a cross | Brick chimney | Key |
| Circle on a building | Iron chimney in the key, but many circles are labeled as something else, such as a tank | Key and labels |
| `A.F.A.` | Automatic fire alarm | Key |
| `A.S.` in a circle | Automatic sprinklers | Key |
| `F` in a circle | "Fibre permit" | Key |
| `I.E.P.` | Independent electric light plant | Key |
| `C.L.` in a circle | Cloth lined (Eau Claire) | Key |
| A ladder of short lines | Stairs | Our reading |

![Yellow sheds and two buildings with a large cross from corner to corner](images/stables.jpg)

_Two stables in South Boston, one with 2 stories and one with 1. The story number often sits under a line of the cross._

![A tall pink factory with rooms named by use, iron doors, a boiler and a chimney](images/factory.jpg)

_A grease and oil works in South Boston. `COOPER SHOP & SHIPPING 1st`, `PRESS RM 2d` and `STORAGE 3d` say what each floor is for. The black bar is a boiler, with a brick chimney above it._

### Names and uses

- **In a key:** `D` is a dwelling and `S` is a store.
- **Plain words:** `Flats`, `Boarding`, `Stairs`, `Shed`, `Lockers`, and the names of firms, churches and schools.
- **Our reading:** `Dwg` is a dwelling, `Off.` an office, `Whol.` wholesale, `W. Ho.` a warehouse, `Gro.` a grocery, `Sal.` a saloon, `Vac.` vacant and `Bl. Sm.` a blacksmith.

Floors are written as `1st`, `2d` and `3d`, often with a tiny raised letter that is easy to miss. Notes beside a factory list its watchmen, heat, lights and fire equipment.

## In the street

| On the map | Meaning | Source |
| --- | --- | --- |
| `97`, `99`, `101` along a block | Street numbers | Our reading |
| `50'` across a street | Width of the street in feet | Our reading |
| Double dashed line, `6" W. PIPE` | Water pipe, 6 inches across | Key for the line |
| Large black dot with a letter | Hydrant: `L` Lowry, `B` Boston, `P` post | Key |
| Red or pink circle with a number | Fire alarm "signal" in Boston, "box" in Somerville | Key |
| White circle with a number and foot mark | Height of the ground | See below |

- **Pipes.** Where two pipes cross, the key tells connected ones from ones that only pass. It also says that 12-inch pipes marked `FIRE SERVICE` are high-pressure pipes that supply only private fire equipment.
- **White circles.** Eau Claire's key says that circled numbers such as `19'` "indicate relative heights." The Boston and Somerville keys don't explain them. _Our reading_ is that they are heights of the ground there too. On one Somerville sheet they fall from `105'` to `57'` to `46'` along School Street, away from Highland Avenue.
- **Made-up street numbers.** Eau Claire's key says "Alternate street nos. are actual, consecutive arbitrary." So `103, 105, 107` along one side are real addresses. `6501, 6502, 6503` were invented so that each building had a number.

## Changes made later

- **New sheets.** Somerville's sheets 122 and 124 are dated December 1923, in an atlas cataloged as 1900. Check each sheet for its own date.
- **"Corrected to."** The index maps of Boston and Somerville have this heading above a list of blank lines. It is a printed form for recording updates, and all nine are empty. The heading alone doesn't mean that the atlas was corrected.
- **Paste-overs.** Sanborn atlases were often updated by gluing slips of paper over the old drawing. That is general knowledge, not something from these keys, and we haven't identified a slip on the scans that we looked at closely. If you find a patch with a hard edge, a different paper color or lines that don't meet, note it: it may be newer than the sheet.
- **Library stamps.** Date stamps such as `31 JUL 1955` are the library's. They don't date the map.

**Colors change too.** On Somerville's 1923 sheets, small blue buildings are marked `A. (C.B.)`, some with `CONC. RF.` _Our reading_ is an automobile garage of concrete block with a concrete roof. The key in that atlas is older, and only says that blue is stone.

![Yellow houses with small blue buildings behind them, marked A, C.B. and Conc. Rf.](images/concrete-garages.jpg)

_Somerville, 1923. Blue here isn't stone._

## Traps

| Looks like | Often really is |
| --- | --- |
| `7` for 7 stories | `1`. The handwritten 1 has a long flag. Compare it with a 7 in a street number nearby |
| `6` or `9` stories | The other one, if the label is turned. Read it the way the nearby words run |
| 8 stories | `8'`, a height in feet. The foot mark is tiny |
| 12 or 16 stories | The thickness of a wall. The inch marks are sometimes left out |
| 3 stories | `3d`, a floor name, or the number of an opening in a wall |
| 6, 7 or 8 stories on a shed | The building's own number in a yard or factory |
| A 2-story building marked `1=2` | One tall story |
| `D`, `S` and a stray `^` | The `^` is a French roof |
| `S.` for a store | Usually right, but it can mean sheathed if the walls are thick |
| `x` for a stable | A shingle roof. The stable's cross reaches the corners |
| Four triangular buildings | One stable, cut up by its cross |
| A black dot in a street | A hydrant, not a roof mark |
| Tiny buildings inside a building | Elevators, hatches, skylights, boilers or chimneys |
| A narrow pink, blue, gray or yellow building | The front or side wall of the building behind it |
| A small round brick building | A fire alarm box |
| A stone building at the water's edge | The blue band of the shore |
| A tan building without walls | A stain on old paper |
| Two alarm boxes with the same number | One box, drawn on two sheets that meet there |
| A dashed line splitting a building | A partition inside one building, unless each side has its own number |
| A solid line across an empty yard | The edge of a lot, not a wall |

![Pink and yellow buildings with the labels 2-3, 1=2, 1=2½, and lockers numbered 6, 7 and 8](images/numbers.jpg)

_A yard in South Boston. The lockers are 1 story each: `6`, `7` and `8` are the buildings' own numbers. The boat building is number `9`, marked `1=2½`. The stacked `16 16 20 20` is a wall's thickness._

![Two red circles, both with the number 153, next to a street crossing](images/alarm-twice.jpg)

_Alarm box 153 appears twice on our joined map because two sheets both show it. The cut-off `50'` is another sign of the seam._

**Seams on a joined map** can cut a word in half, repeat a mark, or shift a line. When something looks odd near a seam, open the original scan. [georeference/README.md](../georeference/README.md) explains how the sheets are joined.

## How to write it down

1. Read the key, and check the sheet's date and scale.
2. Find the outside walls first. Then decide which lines inside are only partitions.
3. For each building, record the material, the stories exactly as written (`3B`, `3∧`, `1=3`), any height in feet, and the use.
4. Look for a foot mark, an inch mark or a raised letter before you call a number stories.
5. Check numbers against each other. In the downtown blocks that we looked at, buildings marked `4B` were about 46 to 64 feet tall. Buildings marked `6B` were about 68 to 86, so a `6B` of 24 feet is probably a misread `84'`.
6. If there is no number, say so. Don't fill in a guess as if you had read it.
7. Keep what you read apart from what you worked out, and note the sheet, so that someone else can check.

For how our code handles this, see [buildings/README.md](../buildings/README.md) for tracing, and [models/number_reader/README.md](../models/number_reader/README.md) for reading the story numbers.

## Credits

The maps are from the Library of Congress (public domain). The pictures here are cut from its scans, and from our maps joined from them.
