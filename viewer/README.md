# Browser Viewers

`viewer/` contains the shared frontend code for both the 2D georeferencing viewer and the side-by-side 3D building viewer. There is no bundler or build step—everything is plain ES modules loaded directly by the browser (with Three.js imported from jsDelivr via an import map on 3D pages).

## Layout

```text
viewer/
├── cog.mjs       # Cloud-Optimized GeoTIFF index parser (from Open Cambridge, MIT)
├── map/          # 2D map viewer with sheet seams, modern buildings, and parcels
│   ├── google.js    # Google's road map and satellite tiles, for the local viewer only
│   ├── index.html
│   ├── points.html  # Template used by `python -m georeference points`
│   ├── style.css
│   └── viewer.js
└── 3d/           # Side-by-side 2D map + 3D Three.js building viewer
    ├── style.css
    └── js/
        ├── app.js         # Entry point; wires UI, panes, URL hash, and totals table
        ├── map-pane.js    # 2D canvas renderer for map tiles and vector overlays
        ├── model-pane.js  # Three.js 3D scene and camera controls
        ├── tiles.js       # HTTP Range-request COG tile loader and LRU cache
        ├── parts.js       # Delta-encoded polygon unpacker and spatial index
        ├── buildings.js   # Extruded 3D building and spire mesh builder
        ├── mansard.js     # Shapes the steep sides of French roofs
        ├── geometry.js    # Polygon triangulation / geometry helpers
        ├── view.js        # Shared pan/zoom state synced between 2D and 3D panes
        ├── address.js     # URL hash serialization for shareable views
        ├── layout.js      # Side-by-side / 3D-only / Map-only pane layout
        ├── palette.js     # Material, story-count, and confidence color ramps
        ├── facts.js       # Populates summary statistics and totals table
        ├── ground.js      # Draws the map on the ground of the 3D view
        └── redraw.js      # Debounced redraw helper
```

## How Maps Are Loaded

Both viewers stream imagery directly from a single Cloud-Optimized GeoTIFF (`.tif`) using HTTP `Range` requests (`206 Partial Content`), fetching only the tiles currently visible on screen. Any web server hosting these pages must support byte-range requests (the built-in servers in `georeference view` and `website serve` do).

## Local Preview and Testing

- **2D atlas viewer:** `python -m georeference view atlases/somerville/map`. It can also show Google's road map or satellite pictures in place of the old map. Those come straight from Google's tile servers without an API key, which Google doesn't support, so the public site leaves them out.
- **Full multi-atlas site (2D + 3D):** `python -m website build && python -m website serve`
- **Cambridge standalone 3D page:** `python -m http.server 8000 --bind 127.0.0.1` and open `http://127.0.0.1:8000/atlases/cambridge/buildings/web/` (this works without range-request support locally because Cambridge's `meta.json` streams its GeoTIFF from `open-cambridge.crschmidt.net`; Somerville and Eau Claire do not have standalone `index.html` files and are served via `python -m website serve`).

JavaScript unit tests (requires Node.js):

```sh
node --test tests/viewer/*.test.mjs
npx prettier --check viewer tests/viewer
```
