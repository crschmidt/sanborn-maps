// Google's road map and satellite pictures, to show in place of the old map.
//
// The pictures come straight from Google's tile servers, without an API key. Google doesn't promise
// that this keeps working and its terms don't allow it on a public page, so only
// `python -m georeference view` turns it on, by writing `world` into meta.json.

const TILE_PIXELS = 256; // at the size the lettering is meant to be read
const SHARPEST_ZOOM = 20;
const SERVERS = 4;
const TILES_TO_KEEP = 300;
const OVERLAP = 0.75; // canvas pixels, so that no gap shows between tilted tiles

// Works out a polynomial of two numbers, as `fit_polynomial` in georeference/view.py writes it.
// Places in the world run from 0 to 1, from west to east and from north to south, as on web maps.
export function evaluate({ middle, half, powers, factors }, x, y) {
  const across = (x - middle[0]) / half[0];
  const down = (y - middle[1]) / half[1];
  const terms = powers.map(([i, j]) => across ** i * down ** j);
  return factors.map((row) => row.reduce((sum, factor, n) => sum + factor * terms[n], 0));
}

// The zoom whose tiles are nearest to their own size on the screen.
export function zoomFor(world, { left, top, right, bottom }, pixelsPerMeter) {
  const middle = (top + bottom) / 2;
  const [west] = evaluate(world.fromMap, left, middle);
  const [east] = evaluate(world.fromMap, right, middle);
  const pixelsAround = ((right - left) * pixelsPerMeter) / (east - west);
  return Math.min(SHARPEST_ZOOM, Math.max(0, Math.round(Math.log2(pixelsAround / TILE_PIXELS))));
}

// The columns and rows of tiles that cover an area of the map.
export function* tilesOver(world, { left, top, right, bottom }, zoom) {
  const corners = [left, right].flatMap((x) =>
    [top, bottom].map((y) => evaluate(world.fromMap, x, y)),
  );
  const range = (axis) => {
    const places = corners.map((corner) => corner[axis] * 2 ** zoom);
    return [Math.floor(Math.min(...places)), Math.floor(Math.max(...places))];
  };
  const [firstColumn, lastColumn] = range(0);
  const [firstRow, lastRow] = range(1);
  for (let row = firstRow; row <= lastRow; row++) {
    for (let column = firstColumn; column <= lastColumn; column++) yield { zoom, column, row };
  }
}

export class GoogleTiles {
  #world;
  #layer;
  #onChange;
  #images = new Map(); // the ones drawn longest ago come first

  // `layer` is Google's letter for it: "m" for the road map and "s" for satellite pictures.
  constructor(world, layer, onChange) {
    this.#world = world;
    this.#layer = layer;
    this.#onChange = onChange;
  }

  // `scale` is canvas pixels per meter.
  draw(context, area, scale) {
    const zoom = zoomFor(this.#world, area, scale / devicePixelRatio);
    // Coarser tiles stand in while sharper ones load, or where Google has none.
    for (const level of [zoom - 4, zoom - 2, zoom].filter((level) => level >= 0)) {
      for (const tile of tilesOver(this.#world, area, level)) {
        const image = this.#image(tile);
        if (image.complete && image.naturalWidth) this.#drawTile(context, image, tile, area, scale);
      }
    }
    context.setTransform(1, 0, 0, 1, 0, 0);
    for (const [key, image] of this.#images) {
      if (this.#images.size <= TILES_TO_KEEP) break;
      image.onload = null;
      this.#images.delete(key);
    }
  }

  // North on Google's map leans a little from north on ours, so each tile is drawn turned.
  #drawTile(context, image, { zoom, column, row }, area, scale) {
    const corner = (right, down) => {
      const place = [(column + right) / 2 ** zoom, (row + down) / 2 ** zoom];
      const [x, y] = evaluate(this.#world.toMap, ...place);
      return [(x - area.left) * scale, (y - area.top) * scale];
    };
    const [start, right, down] = [corner(0, 0), corner(1, 0), corner(0, 1)];
    const size = image.naturalWidth;
    const across = [(right[0] - start[0]) / size, (right[1] - start[1]) / size];
    const along = [(down[0] - start[0]) / size, (down[1] - start[1]) / size];
    context.setTransform(...across, ...along, ...start);
    const drawn = size + OVERLAP / Math.hypot(...across);
    context.drawImage(image, 0, 0, drawn, drawn);
  }

  #image({ zoom, column, row }) {
    const key = `${zoom}/${column}/${row}`;
    let image = this.#images.get(key);
    if (image) {
      this.#images.delete(key); // to put it last
    } else {
      image = new Image();
      image.onload = this.#onChange;
      image.referrerPolicy = "no-referrer";
      const server = (column + row) % SERVERS;
      const place = `x=${column}&y=${row}&z=${zoom}`;
      image.src = `https://mt${server}.google.com/vt?lyrs=${this.#layer}&${place}&scale=2`;
    }
    this.#images.set(key, image);
    return image;
  }
}
