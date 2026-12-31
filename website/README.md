# Website: Public Static Site Generator

`website` builds the static site published at [sanborn-maps.crschmidt.net](https://sanborn-maps.crschmidt.net/). It generates an atlas index page and up to three pages per atlas:

| Route | Purpose |
| --- | --- |
| `/` | Index of all published atlases (including externally hosted ones like Cambridge). |
| `/<slug>/` | Atlas overview: fit accuracy, source credits, overview/closeup previews, and GeoTIFF download / GDAL examples. |
| `/<slug>/map/` | Interactive 2D map with sheet seams, modern buildings, and parcels (reuses [`viewer/map/`](../viewer/map/)). |
| `/<slug>/3d/` | Interactive 3D model beside the original map (reuses [`viewer/3d/`](../viewer/3d/)). |

## Build and Preview Locally

From the repository root (requires the atlas's `map/work/map.tif` to have been built via `georeference join`):

```sh
python -m website build                   # build all atlases
python -m website build somerville-1900   # build a single atlas (keeps existing pages for others)
python -m website serve                   # preview at http://127.0.0.1:8030/
```

Building takes only a few seconds per atlas.

## Output Layout and Deployment

`build` writes two gitignored directories under `website/work/` so pages and large GeoTIFFs can be deployed independently:

| Directory | Contents | Public path |
| --- | --- | --- |
| `website/work/site/` | HTML pages, packed vector overlays, and shared scripts from `viewer/` (~5 MB per atlas). | `/` |
| `website/work/files/` | Joined Cloud-Optimized GeoTIFFs (~35–200 MB each, hard-linked from `map/work/map.tif` when possible). | `/files/` |

The URL of each GeoTIFF stays stable across rebuilds so external links keep working, while viewer pages append a short SHA-256 cache-buster (`?v=<hash8>`).

To host the site on another server, upload both directories and ensure the server supports HTTP byte-range requests (`Accept-Ranges: bytes` / `206 Partial Content`) for `/files/`. Update `ADDRESS` in [`build.py`](build.py) if deploying to a different domain.

## Adding an Atlas to the Site

Any directory under `atlases/<city>/` containing a `website/about.json` is automatically discovered by [`atlases.py`](atlases.py).

Create `atlases/<city>/website/` with:

| File | Required | Contents |
| --- | --- | --- |
| `about.json` | Yes | Site metadata and coordinates (fields below). |
| `fit.html` | Unless `elsewhere` | HTML fragment summarizing map alignment quality. |
| `source.html` | Unless `elsewhere` | HTML fragment crediting scans and reference layers. |
| `model.html` | If `buildings` is set | HTML fragment summarizing 3D model accuracy and caveats. |
| `model.jpg` | If `buildings` is set | Screenshot of the 3D model for previews and Open Graph cards. |
| `overview.jpg` | Only if `elsewhere` | Static overview image for externally hosted atlases. |

### `about.json` Fields

| Field | Description |
| --- | --- |
| `slug` | URL folder name (e.g. `somerville-1900`). Keep stable once published. |
| `city`, `state`, `year` | Display title components. |
| `summary` | One-sentence description for the home page card and overview header. |
| `map` | Relative path from `atlases/<city>/` to the `georeference` folder (typically `"map"`). |
| `buildings` | Relative path to the `buildings` folder (typically `"buildings"`). Omit if no 3D model exists. |
| `closeup` | `{"longitude", "latitude", "alt"}` for the full-resolution preview crop on the overview page. |
| `example` | `{"name", "longitude", "latitude"}` used to generate the sample `gdal_translate` command. |
| `start` | *(Optional)* `{"longitude", "latitude"}` where `/<slug>/map/` opens (recommended for atlases with blank gaps in the middle). |
| `elsewhere` | *(Optional)* External URLs (`overview`, `model`, `size`) for atlases hosted on another site. |

File sizes, coordinate bounds, projections, and construction totals are derived automatically from `map.tif` and `buildings/web/`. Shared page layouts live in [`templates/`](templates/).
