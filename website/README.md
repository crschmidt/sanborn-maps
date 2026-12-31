# The public site

This builds https://sanborn-maps.crschmidt.net/. It has a list of the finished atlases, and up to three pages for each one:

| Page | What it is for |
| --- | --- |
| `/somerville-1900/` | About the map: how good it is, where it comes from, and how to download it or open it in mapping software |
| `/somerville-1900/map/` | The map with the edges of its sheets and today's buildings and parcels drawn on top. It is the same viewer as `python -m georeference view`. |
| `/somerville-1900/3d/` | The 3D model beside the map |

Cambridge is on the list too, but its pages are on [the Open Cambridge site](https://open-cambridge.crschmidt.net/).

```sh
python -m website build
python -m website serve
```

`build` takes a few seconds for each atlas. To build only some, name them: `build somerville-1900`. The others keep the pages they had, so their maps don't have to be on this computer.

## Pages and maps are uploaded separately

`build` fills two folders. Neither is kept in git.

| Folder | What it has | On the site |
| --- | --- | --- |
| `work/site/` | The pages and the outlines they draw, about 5 MB for Somerville | `/` |
| `work/files/` | The joined maps, about 200 MB each | `/files/` |

The site is served from Christopher Schmidt's own server. In that server's repository, `./push-files` uploads the maps and `./deploy` uploads the pages. Upload a new map first: `./deploy` stops if one hasn't been uploaded. To use another server, copy both folders to it. It has to be able to send part of a file (range requests), and `ADDRESS` in `build.py` has to change.

A map keeps its address when it is made again, so that links to it keep working. The pages add the start of its checksum, as in `somerville-1900.tif?v=1c7ca566`, so browsers don't mix the old and new files.

## Add an atlas

Join its map first, as the [`georeference` README](../georeference/README.md) says. Then make a `website/` folder in the city's folder, like [Somerville's](../somerville/website):

| File | What to put in it |
| --- | --- |
| `about.json` | The settings below |
| `fit.html` | How well the map lines up, and where it is worse |
| `source.html` | Where the scans and today's outlines come from, and who to credit |
| `model.html` | How the 3D model was made, and how far to trust it. Only if there is one. |
| `model.jpg` | A picture of the 3D model. Only if there is one. |

| Setting | What it is |
| --- | --- |
| `slug` | The atlas's folder on the site. It becomes part of public links, so don't change it later. |
| `city`, `state`, `year` | For titles |
| `summary` | One sentence for the list and the top of the page |
| `map` | The `georeference` folder, starting from the city's folder |
| `buildings` | The `sanborn` folder. Leave it out if there is no 3D model, and the site leaves out that page. |
| `closeup` | The middle of a small part to show at full size, and `alt`, which describes it |
| `example` | A well-known place for the GDAL example |
| `start` | Where the page with the map opens: `longitude` and `latitude`. Leave it out to open in the middle. An atlas with gaps between its sheets needs it, because the middle may be blank. |
| `elsewhere` | Only for an atlas whose pages are on another site: their addresses. It also needs `overview.jpg`. |

Everything else, such as the file's size, its coordinates and the totals by material, is read from the map and the buildings. The text that every atlas shares is in [`templates/`](templates).
