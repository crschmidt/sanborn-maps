# Fire Alarm Boxes

Sanborn maps mark fire alarm boxes with a red circle that has the box's number in it. The printed key calls it "Fire Alarm Signal". This finds the circles on an atlas's scans, reads their numbers, and writes one point for each box.

So far it has only been run on [Boston](../atlases/boston/README.md): [alarm-boxes.geojson](../atlases/boston/alarms/alarm-boxes.geojson) has 561 boxes, from 1,044 circles.

## Running it

You need an atlas that is [joined from several volumes](../georeference/README.md#an-atlas-in-several-volumes), with its scans downloaded. `read` also needs macOS with Swift.

```sh
python -m alarms search atlases/boston   # look for circles on every scan
python -m alarms read atlases/boston     # read their numbers
python -m alarms save atlases/boston     # join copies and write the results
```

`search` skips pages that are done, so it can be stopped and started again. To search again after changing its limits, delete `alarms/work/pages` in the atlas's folder.

Between `read` and `save`, check the numbers by eye, as described below.

| In `atlases/<city>/alarms/` | What it is |
| --- | --- |
| `by_hand.json` | Numbers and corrections made by eye |
| `alarm-boxes.geojson` | The result |
| `work/` | Progress and a small picture of every circle. Not in Git |

## How it works

1. **Find the circles** ([circles.py](circles.py), [search.py](search.py)). A box has a thick, whole, round outline and is redder inside than outside. The scans are searched, not the joined map. There the circles aren't cut by sheet edges, and they are about 90 px across on every sheet, whatever its scale.
2. **Read the numbers** ([numbers.py](numbers.py)). Each number is lifted out of its red filling and read 20 times by macOS, at several tilts.
3. **Correct by eye.** Corrections are kept by the name of the circle, such as `4-0034-2212-817`: volume 4, page 0034, and its place on the scan. So they stay right when the sheets are placed differently on the map.
4. **Join copies** ([boxes.py](boxes.py)). Where sheets meet, each may draw the same box. Copies on different sheets with the same number, up to 60 m apart, become one box. Its point comes from the copy that is deepest inside its own sheet's part of the map.

## Correcting by eye

Look at the pictures in `alarms/work/pictures`, which are named after their circles, and compare them with `alarms/work/numbers.json`. It gives the machine's number and the share of its 20 readings that agree. Then write `by_hand.json`:

```json
{
  "town": "Boston",
  "numbers": { "4-0034-2212-817": 153 },
  "not_boxes": [],
  "towns": { "6-0036-740-6898": "Brookline" }
}
```

- `town` is the city itself, and `towns` lists the boxes that belong to another one.
- `numbers` has what you read. Use `null` where a number can't be read. A circle that `search` kept but didn't count as a box becomes one if you list it here.
- `not_boxes` lists circles that turned out to be something else.

In Boston, every number was read by eye, and the machine agreed on 1,002 of 1,048. It can read a number upside down, such as 612 as 219, and doesn't always know that it is unsure.

## What each box has

| Property | Meaning |
| --- | --- |
| `number` | The box's number, or null |
| `town` | Whose fire department it belongs to |
| `confidence` | 1 where eye and machine agree, 0.9 where it was read by eye only, or else the share of the machine's readings that agree |
| `read_by` | `machine`, `eye`, or `eye and machine` |
| `sheets` | The sheets that show it |
| `conflict` | Why it may be wrong, or null |
| `copies` | Each circle that was joined into it, with its place on the scan |

## How well it works

On 88 random pages of Boston, 11 from each volume, Claude counted 123 boxes by eye. All were found, and nothing else was. The outer strip of each page wasn't counted, and the final limits were set after looking at results from the whole city. A second reading of 120 boxes gave the same number each time, but Claude did both readings.

## Known limits

- **The true total is probably nearer 540.** In 22 places, neighboring sheets give different numbers within 25 m, such as 536 and 563. Each pair is probably one box. They are kept apart and noted in `conflict`.
- Some numbers are drawn in two places far apart, such as a second 253 that is 1.6 km from the first. These are noted too.
- Brookline's and Milton's boxes were told apart by their low numbers, not by the town line.
- The limits for color and size were set on Boston's sheets. For another city, check a random sample of pages first.
- Only atlases in several volumes work so far.
