// What part of the map both panes show. Moving one pane moves the other.

const MIN_WIDTH_M = 18;
const MAX_WIDTH_SHARE = 1.15; // of the whole map

const clamp = (value, min, max) => Math.min(Math.max(value, min), max);

export class View {
  #map;
  #listeners = [];

  // `map` is the size of the whole map in meters.
  constructor(map, { x, y, width }) {
    this.#map = map;
    this.x = x; // the middle, in meters from the map's top left corner
    this.y = y;
    this.width = width; // of the ground across the 2D pane, in meters
  }

  // `source` is whoever makes the move, so that it can ignore the call this leads to.
  move({ x = this.x, y = this.y, width = this.width }, source = null) {
    this.x = clamp(x, 0, this.#map.width);
    this.y = clamp(y, 0, this.#map.height);
    this.width = this.#limitWidth(width);
    for (const listener of this.#listeners) listener(source);
  }

  // Zoom while keeping one point of the map in place on the screen.
  zoomAround(x, y, factor) {
    const width = this.#limitWidth(this.width * factor);
    const change = width / this.width;
    this.move({ x: x - (x - this.x) * change, y: y - (y - this.y) * change, width });
  }

  onMove(listener) {
    this.#listeners.push(listener);
  }

  #limitWidth(width) {
    return clamp(width, MIN_WIDTH_M, this.#map.width * MAX_WIDTH_SHARE);
  }
}
