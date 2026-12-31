# Sanborn maps to 3D buildings

Tools that turn a scanned Sanborn fire insurance atlas into building outlines with a material, a number of stories and an estimated height. The first city is [Cambridge, Massachusetts, in 1900](cambridge/README.md).

- **See it:** [Cambridge 1900 in 3D](https://open-cambridge.crschmidt.net/sanborn-1900-3d/)
- **Use the data:** [buildings.geojson](cambridge/buildings.geojson), about 35,000 building parts

## How it works

Sanborn maps color each building by material and write the number of stories in a corner. The tools need the sheets already joined into one georeferenced GeoTIFF.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `plan.py` | Finds colored areas on a coarse copy and splits the map into work windows that never cut a building. |
| 2 | `run_trace.py` (`trace.py`, `walls.py`) | Traces each colored shape at full resolution with OpenCV, splits it along inked walls, closes gaps in broken wall lines, then fits straight walls. |
| 3 | `inkedge.py` | Measures how much of each outline is inked. Water tint and paper stains have little. |
| 4 | `clusters.py` (`glyphs.py`) | Cuts out every cluster of ink inside a building that might be a number. |
| 5 | `predict.py` (`reader.py`, `train.py`) | A small neural network (CNN) trained on this atlas says which number each cluster is, or that it isn’t one. |
| 6 | `assemble.py` | Removes stains and duplicates, applies readings and corrections made by eye, and works out heights. |
| 7 | `export.py` | Writes the GeoJSON, the totals by material and the data for the web page. |

`build.sh` runs them all. These help with checking:

- `review.py` draws sheets of doubtful parts and saves what you read on them.
- `notes_crop.py`, `ocr.swift` and `notes.py` find lettering such as “SPIRE 120'” or “30' TO EAVES”. `ocr.swift` uses the text recognition built into macOS.
- `look.py` draws outlines over the map. `missed.py` lists colored areas nothing covers.

## Rebuild Cambridge

This needs Python 3.13 and about 2 GB of disk space, and took about 20 minutes on a busy Mac laptop. It downloads the 259 MB map.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd cambridge
PYTHON=../.venv/bin/python ../tools/build.sh
```

To look at the page, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` and open http://127.0.0.1:8000/.

## Another city

Make a folder beside `cambridge` with a `config.json` like [Cambridge’s](cambridge/config.json), and copy `reader1.pt` and `reader2.pt` into its `data` folder. Then run `build.sh`, and correct what it gets wrong with `review.py`.

This has only been tried on Cambridge. Colors, lettering and scan resolution vary, so expect to adjust the color limits in `trace.py` and to train the reader on labels from the new atlas. Sizes in pixels assume about 5 cm per pixel.

## License

The code, labels and building data are under the [MIT license](LICENSE). The 1900 atlas is in the public domain in the United States. Please credit the Harvard Map Collection, Harvard University, for the scans.

`cambridge/web/cog.mjs` comes from [Open Cambridge](https://github.com/burhanazeem/open-cambridge), copyright 2026 Cambridge parcel atlas contributors, also MIT.

Most of the code and the readings by eye were made with Claude.
