# Sanborn maps to 3D buildings

Tools that turn a scanned Sanborn fire insurance atlas into building outlines with a material, a number of stories and an estimated height. So far they have been used on [Cambridge](cambridge/README.md) and [Somerville](somerville/README.md), Massachusetts, in 1900, and [Eau Claire](eau-claire/README.md), Wisconsin, in 1883.

- **See it:** [all the finished maps](https://sanborn-maps.crschmidt.net/), including [Cambridge](https://open-cambridge.crschmidt.net/sanborn-1900-3d/), [Somerville](https://sanborn-maps.crschmidt.net/somerville-1900/3d/) and [Eau Claire](https://sanborn-maps.crschmidt.net/eau-claire-1883/3d/) in 3D
- **Use the data:** about 35,000 building parts in [Cambridge](cambridge/buildings.geojson), 29,000 in [Somerville](somerville/buildings/buildings.geojson) and 4,500 in [Eau Claire](eau-claire/buildings/buildings.geojson)

## How it works

Sanborn maps color each building by material and write the number of stories in a corner. The tools below need the sheets already joined into one georeferenced GeoTIFF. The [`georeference`](georeference/README.md) tools make one from the scans, and its README says how to do that for another atlas. [Somerville’s map](somerville/map/README.md) was made with them.

The code is in [`sanborn/`](sanborn). Each step is one module, and `python -m sanborn build` runs them in order.

| Step | Module | What it does |
| --- | --- | --- |
| 1. `plan` | `plan.py` | Finds colored areas on a coarse copy and splits the map into windows that never cut a building. |
| 2. `trace` | `trace.py` | Outlines every building part at full resolution. It uses the five modules below. |
| 3. `measure` | `measure.py` | Measures how much of each outline is inked. Water tint and paper stains have little. |
| 4. `figures` | `figures.py` | Cuts out every cluster of ink inside a building that might be a number. |
| 5. `read` | `reader.py` | A small neural network (CNN) trained on the Cambridge and Eau Claire atlases says which number each cluster is, or that it isn’t one. |
| 6. `assemble` | `assemble.py` | Removes stains and duplicates, applies readings and corrections made by eye, and works out heights. |
| 7. `export` | `export.py` | Writes the GeoJSON, the totals by material and the data for the web page. |

Tracing works from color to walls:

| Module | What it does |
| --- | --- |
| `colors.py` | Sorts pixels into ink, bare paper and the five building colors |
| `footprints.py` | Decides which pixels belong to buildings |
| `partitions.py` | Finds the walls inside buildings and closes gaps in broken wall lines |
| `regions.py` | Splits the buildings along those walls and merges slivers |
| `walls.py` | Turns pixel edges into straight walls and sharp corners |

The numbers that control a step are named at the top of its module. Most are in pixels of 5 cm.

## Rebuild Cambridge

This needs Python 3.13 and about 2 GB of disk space. It took about 20 minutes on a busy Mac laptop. It downloads the 259 MB map.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m sanborn build cambridge
```

`build` skips steps that are done. To redo one, run it by name, such as `python -m sanborn assemble cambridge`, and then the steps after it. To trace again after changing the tracing, delete `cambridge/work` except for `map.tif`.

To look at the page, run `python -m http.server 8000 --bind 127.0.0.1 --directory cambridge/web` and open http://127.0.0.1:8000/.

## Check and correct

Run `python -m sanborn COMMAND cambridge`, or add `--help` to see the options.

| Command | What it does |
| --- | --- |
| `review` | Draws numbered sheets of parts whose number is missing or doubtful |
| `answer` | Saves what you read on a sheet. `answer cambridge 0 12=2.5B 13=none` is for crops 12 and 13 of sheet 0. |
| `view` | Draws the outlines over part of the map |
| `missed` | Lists areas of building color that nothing covers |
| `crop-notes`, `collect-notes` | Find lettering such as “SPIRE 120'” or “30' TO EAVES”. Between the two, run [`ocr.swift`](sanborn/ocr.swift), which needs a Mac. |

## The number reader

The networks that read story numbers are shared by every city, in [`number_reader/`](number_reader/README.md) with the labels they learned from. `python -m sanborn train` trains them again, and `python -m sanborn test-training` measures how well training works.

## Another city

1. Make a folder with a `config.json`. [Cambridge’s](cambridge/config.json) downloads its map. [Somerville’s](somerville/buildings/config.json) uses one that the `georeference` tools made on this computer: `map` is then a path that starts from the folder, and `sha256` is left out.
2. Run `build`, then look at a few blocks with `view`, and at what `missed` lists. Check brick, stone and green buildings as well as wood.
3. If buildings are missing or in pieces, the atlas’s colors are probably paler or darker than Cambridge’s. Set `colors` in `config.json`. `ColorLimits` in [`colors.py`](sanborn/colors.py) says what each limit means. If shops with a brick veneer come out as a thin brick frame around a wooden building, set `join_unwalled_parts` too, as [Eau Claire’s](eau-claire/buildings/config.json) does. Then delete `work/` and run `build` again.
4. Read some numbers by eye, and compare them with the network’s. If the mapmaker’s handwriting is too different, train the [number reader](number_reader/README.md) on labels from the new atlas too. Somerville didn’t need that, but Eau Claire did.
5. Read what the network missed with `review` and `answer`. Then run `assemble` and `export`.
6. Add the city to the public site, as the [`website` README](website/README.md) says.

If the map itself changes, for example after `python -m georeference join`, delete the buildings’ `work/` folder and run `build` again. The corrections in `data/` are tied to places on the map, so they still work if the map’s corner hasn’t moved.

## Change the code

```sh
pip install -r requirements-dev.txt
python -m pytest
ruff check . && ruff format .
node --test tests/web/*.test.mjs
npx prettier --write cambridge/web georeference/web website/templates website/static tests/web
```

The scripts of the web pages have no build step. `cambridge/web/js/app.js` starts the 3D page and connects the other modules. `georeference/web/viewer.js` starts the map with outlines.

## License

The code, labels and building data are under the [MIT license](LICENSE). The atlases are in the public domain in the United States. Please credit the Harvard Map Collection, Harvard University, for the scans of Cambridge, and the Library of Congress for the others.

`cambridge/web/cog.mjs` comes from [Open Cambridge](https://github.com/burhanazeem/open-cambridge), copyright 2026 Cambridge parcel atlas contributors, also MIT.

Most of the code and the readings by eye were made with Claude.
