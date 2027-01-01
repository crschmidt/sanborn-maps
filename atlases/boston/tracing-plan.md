# Plan for tracing Boston

This plan comes from tracing eight ordinary blocks, one in each volume, and four downtown blocks. [How far we are](#how-far-we-are) says what is built.

## What we learned

Ordinary streets already trace well, with these limits: `min_saturation` 0.11, `min_pink` 20, `min_cool` 9, `max_stone_red` 205, `green_lift` 25. Downtown doesn't. In the four downtown blocks, 235 of 621 parts are smaller than 14 m², and 279 have only a guessed number of stories.

| On the map | What happens now | What should happen |
| --- | --- | --- |
| `12B`, `7B` | The reader stops at 6 | Read any number of stories |
| `135'`, `84'` inside a building | Ignored | Use as the height, ahead of the number of stories |
| `3=4` | Now read by machine | 3 stories, as tall as 4 |
| Two numbers on one building, such as `4B` at one end and `3B` at the other | One wins | Keep both. The ground slopes, or the building steps down |
| `3º`, `1st`, `16" 16" 20"` | Can pass for stories | Floor names and wall thicknesses, never stories |
| Elevators, skylights, vaults, boilers | Become small buildings | Leave out, but keep the walls around them |
| Blue, gray or yellow strip along a street front | Small stone buildings, or left out | The front of the building behind it: stone, iron or wood |
| Green room inside pink walls (`Oils`) | A separate green building | One brick building, with a special hazard inside |
| Thick black walls | Mostly fine | Fire walls: always separate buildings |
| Thin wall with openings, such as 106-118 Beach St. | `4B` `64'` and `6B` `84'` become one building | Two buildings |
| Dashed line | Often splits a building | One building, unless each side has its own number |
| Fire alarm boxes (red circles) | Now left out | Leave out |
| River, ponds and shoreline | Left out, by how little of their outline is inked | Leave out |

## How far we are

[test-blocks.json](test-blocks.json) has 485 buildings in 20 blocks, marked by eye by Claude. No training labels came from those blocks, but the settings were chosen with their help, so expect slightly lower scores elsewhere.

| | Somerville's settings | Boston's colors | Now |
| --- | --- | --- | --- |
| Buildings traced | 473 | 485 | 485 |
| Material right | | 479 | 483 |
| Stories right, of 481 | 334 of 469 | 371 | 437 |

Built: elevators, skylights and vaults join their building. Blue and yellow fronts and green rooms usually do too. Tan is told from yellow. The reader knows numbers up to `8B` and turns each one to match its sheet. The settings are in [buildings/config.json](buildings/config.json), and [buildings/README.md](../../buildings/README.md) explains them.

Downtown and South Boston are traced, with 61,816 building parts. The reader found a number for 51,730 of them, and another 9,933 have a guessed one. 80% of those are under 30 m², and together all the guesses cover 6% of the built ground. It also read 122 labels such as `1=3`. Claude read more than 100 of the largest doubtful buildings by eye, and entered 36 heights in feet. Those are in [buildings/data](buildings/data). 297 guessed parts over 120 m² remain.

6,201 parts are marked with a French roof, and have a steep one in the 3D model.

**Compared with the run before it,** which didn't know about pale ink, stables, porches or alarm boxes, 3,373 guesses became readings. Claude looked at a random 32 of them, and about 23 were right. But 1,070 numbers changed from one reading to another, and in a random 40 of those about 16 got better, 12 got worse and 12 were unclear. Some got worse because a `4` beside a green room or a wall is no longer read. No random sample of all of downtown has been scored.

The rest of the city is not traced. 121 of its 862 sheets, which cover 40% of the map, are drawn at half the usual scale. Hardly any are downtown, so this only showed up when we traced random spots in every volume. Nearly every number on them was misread until they were shrunk to the usual size first.

Some buildings still take a height such as `6'` for a number of stories. The small foot mark is lost when the number is cut out. Claude fixed the largest ones by hand.

Not built: reading `9`, `12B` and heights in feet; telling a front number from a rear one; iron French roofs (`△`); iron buildings; tying corrections to the scans.

**Heights in feet by machine didn't work.** macOS's text recognition, on tiles turned with their sheets and tilted five ways, got 8 of 40 right, and 12 wrong. It reads `4B` as 48 and drops the foot mark that would tell them apart.

## What the legend says

Each volume's index page (scan `0000`) has a printed key. All eight give the same rules. None of them explains `3=4`:

| Mark | Meaning | What it means for tracing |
| --- | --- | --- |
| `47'` along a wall | Height of the building in feet, "at highest point of lowest front" | The building's height |
| `3B` | 3 stories and a basement | Stories |
| `∧` or `△`, sometimes with a `2` inside | French (mansard) roof, of wood or iron, 1 or 2 stories | A steep top story in the 3D model. The building's number already includes it. The `2` counts only the stories in the roof |
| Pink with a green middle | Brick special | One brick building with a special hazard |
| Green all over | Frame special | A wooden building with a special hazard |
| Pink with a blue edge | Brick with a stone front | One brick building |
| Gray | Iron building | Needs a material of its own. A gray edge is an iron front |
| Tan | Fireproof construction | |
| Yellow with a pink line across it | Frame building with a brick division wall | A wall between two wooden buildings, not a brick part |
| Dashed line | Frame partition | Inside one building |
| Dashed line just outside a brick building | Wooden cornice | Ignore |
| Thick line | Probable fire stop | Separates buildings |
| Two thin lines side by side | Independent walls | Separates buildings |
| Ticks across the end of a wall | Fire wall, 6 inches above the roof for each tick | Separates buildings |
| Gap in a wall with a number in it | Opening on that story | Still a wall. The number is not a number of stories |
| Curve on a wall with a number or `ALL` | Iron doors on that story | The same |
| Small box, empty or with a number | Skylight, and how many stories it lights | Ignore |
| Small box with `E`, `ELV` or `H` | Elevator or hatch | Ignore |
| Black bar or dot with `U.B.` | Boiler | Ignore |
| Small box with a cross | Brick chimney | Ignore |
| Cross from corner to corner | Stable | Use, not walls |
| Stack of `12" 16" 20"` | Thickness of the wall at each story, which also counts the stories | Ignore, or use as a check |
| `○`, `●`, `×` in a corner | Slate or tin, composition, or shingle roof | Could color the roofs |
| Red circle with a number | Fire alarm | Ignore |

## Steps

1. **Read the legend.** Done. All eight volumes agree.
2. **Make a test set.** Mark every building in about 20 blocks with a point on its scan, its material, stories and height: downtown, wharves, rowhouses, triple-deckers, factories, hospitals, and each volume's colors. Score outlines, materials, stories and heights separately. Keep a few blocks aside that no change is tuned on.
3. **Keep traces tied to the scans.** Save each outline and hand correction with its sheet and its place on that scan. Then a later change to the alignment moves them along, and nothing needs tracing or correcting again.
4. **Tell buildings from what is inside them.** First find whole buildings from outer walls, fire walls and labels. Then decide which inner lines matter. Strips become fronts, and small boxes become notes.
5. **Read labels as labels.** Find each piece of lettering, turn it upright, and sort it: stories, height in feet, `3=4`, floor, wall thickness, street number, or words. Train the reader on Boston examples, above all `4B`, `3B` and `7` and up.
6. **Check labels against each other.** A `6B` building marked 24 feet tall is a misread `84'`. Where both are clear, work out feet per story for each kind of building, and use that where no height is printed.
7. **Share labels within a building,** but never across a fire wall or between rowhouses that have their own numbers.
8. **Look at what is left by eye.** Largest and tallest first, then anything where the labels disagree, then a random sample from each volume for an honest score.
9. **Trace one volume at a time.** Start with a plain one (4, South Boston), then downtown (1). Run the rest once both score well.

## Heights

Claude read 361 printed heights by eye, in [printed-heights.json](printed-heights.json). The median is 53 feet for `4B`, 64 for `5B` and 76 for `6B`, where the rule by stories alone says 50, 60 and 71. An earlier, smaller look had suggested 58 and 84, which was too high. Large buildings are taller than small ones with the same number, so the rule now adds a little for size (`size_bonus`). That cut the average error from 5.8 to 5.0 feet. Buildings still vary a lot, and a printed height should win where there is one.

**An idea for later:** once the program reads printed heights, adjust the estimates near them. In the sample, using printed heights within 50 m cut the error from 4.9 to 3.9 feet where there were any.

In the four downtown blocks, the text recognition built into macOS found about half of the printed heights, and read about three in four of those right. Its mistakes are like `84'` as 24, `54'` as 57 and `48'` as 78. That is a good start for finding them, but not enough by itself.

Reading the same blocks at 24 angles, 15° apart, and letting the readings vote works much better. It found 103 numbers inside buildings instead of 63, and `84'` and `54'` came out right. Nearly all of the numbers that several angles agreed on were right. What remains: `68'` and `66'`, `48'` and `40'`, and wall thicknesses such as `20"` that pass for feet. Some labels crossed by other lettering are still missed.

**Which way up is the lettering?** In 39 downtown height labels, none was upside down on its original sheet. 22 read upright and 14 read upward along the page. Only 3 read downward. 21 were within 10° of straight on the page, and of the 34 inside a traced building, 25 were within 10° of the nearest wall and 33 within 20°. So turn each label to its nearest wall, and choose the direction that is the right way up on the sheet. That leaves one or two angles to try instead of 24, and should tell `6` from `9` and `68` from `89`. This needs each building's place on its original scan (step 3).
