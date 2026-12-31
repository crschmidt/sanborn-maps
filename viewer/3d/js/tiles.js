// The scanned map, read straight from one 259 MB file.
//
// The file is a Cloud Optimized GeoTIFF: it holds the map at several sizes, each cut into square
// WebP images, with an index at the start. The page reads the index, then only the tiles it needs.
//
// Level 0 is the full size. Higher levels are smaller copies.

import { levelFor, readIndex } from "../../cog.mjs";

const FIRST_READ_BYTES = 65536;
const DOWNLOADS_AT_ONCE = 8;
const TILES_TO_KEEP = 90; // each takes about 4 MB of memory
const TRIM_AT = TILES_TO_KEEP + 20;
const RECENT_MS = 1500; // tiles wanted this recently are still on screen
const RETRY_MS = 4000;
const LEVELS_ALWAYS_KEPT = 3; // the smallest copies stand in while sharper tiles load

const PARTIAL_CONTENT = 206;

export class MapTiles {
  #url;
  #mapWidth;
  #onChange;
  #levels = null;
  #tiles = new Map();
  #downloads = 0;

  // `mapWidth` is in meters. `onChange` runs whenever there is something new to draw.
  constructor(url, mapWidth, onChange) {
    this.#url = url;
    this.#mapWidth = mapWidth;
    this.#onChange = onChange;
  }

  async open() {
    // The length of the index isn't known in advance, so read more until all of it is there.
    for (let length = FIRST_READ_BYTES; !this.#levels; length *= 4) {
      const start = await this.#readBytes(0, length);
      try {
        this.#levels = readIndex(start);
      } catch (error) {
        const isCutShort = error instanceof RangeError && start.byteLength === length;
        if (!isCutShort) throw error;
      }
    }
    this.#onChange();
  }

  get isOpen() {
    return this.#levels !== null;
  }

  get smallestLevel() {
    return this.#levels.length - 1;
  }

  // The smallest level that looks sharp at this many screen pixels per meter.
  levelFor(pixelsPerMeter) {
    return levelFor(this.#levels, pixelsPerMeter * this.#mapWidth);
  }

  // The largest level that is less than this many pixels wide, or else the smallest one.
  levelBelow(pixelWidth) {
    const level = this.#levels.findIndex(({ width }) => width < pixelWidth);
    return level < 0 ? this.smallestLevel : level;
  }

  // The side of one tile on the ground, in meters.
  tileSize(level) {
    const { size, width } = this.#levels[level];
    return (size * this.#mapWidth) / width;
  }

  // The tiles of a level that touch an area, whether or not they are loaded. An area is
  // {left, top, right, bottom} in meters.
  *tilesIn(level, { left, top, right, bottom }) {
    const { across, down } = this.#levels[level];
    const size = this.tileSize(level);
    const lastRow = Math.min(Math.ceil(bottom / size), down);
    const lastColumn = Math.min(Math.ceil(right / size), across);
    for (let row = Math.max(0, Math.floor(top / size)); row < lastRow; row++) {
      for (let column = Math.max(0, Math.floor(left / size)); column < lastColumn; column++) {
        yield this.#tile(level, column, row);
      }
    }
  }

  // Say that a tile is on screen. It downloads soon if it hasn't yet.
  want(tile) {
    tile.wantedAt = performance.now();
    if (tile.state === "failed" && tile.wantedAt > tile.retryAt) tile.state = "new";
    if (tile.state === "new") queueMicrotask(() => this.#startDownloads());
  }

  // Free the memory of tiles that haven't been on screen for the longest time.
  trim() {
    if (this.#tiles.size < TRIM_AT) return;
    const now = performance.now();
    const removable = [...this.#tiles.values()].filter(
      (tile) =>
        tile.state !== "loading" &&
        now - tile.wantedAt > RECENT_MS &&
        tile.level < this.#levels.length - LEVELS_ALWAYS_KEPT,
    );
    removable.sort((a, b) => a.wantedAt - b.wantedAt);
    for (const tile of removable.slice(0, this.#tiles.size - TILES_TO_KEEP)) {
      tile.texture?.dispose();
      tile.image?.close();
      this.#tiles.delete(tile.key);
    }
  }

  #tile(level, column, row) {
    const key = `${level}/${column}/${row}`;
    if (!this.#tiles.has(key)) {
      const { width, height, size, across, counts } = this.#levels[level];
      const index = row * across + column;
      const isEmpty = counts[index] === 0;
      const ground = this.tileSize(level);
      // Tiles at the right and bottom edges are only partly map. The rest is padding.
      const usedWidth = Math.min(1, width / size - column);
      const usedHeight = Math.min(1, height / size - row);
      this.#tiles.set(key, {
        key,
        level,
        index,
        usedWidth,
        usedHeight,
        // Where it lies on the map, in meters.
        left: column * ground,
        top: row * ground,
        right: (column + usedWidth) * ground,
        bottom: (row + usedHeight) * ground,
        state: isEmpty ? "loaded" : "new", // then "loading", and "loaded" or "failed"
        image: null,
        texture: null, // the 3D pane keeps its copy here
        wantedAt: -Infinity,
        retryAt: 0,
      });
    }
    return this.#tiles.get(key);
  }

  #startDownloads() {
    while (this.#downloads < DOWNLOADS_AT_ONCE) {
      const tile = this.#nextToDownload();
      if (!tile) return;
      this.#download(tile);
    }
  }

  // Coarse tiles come first, since they fill the screen soonest. Then the most recently wanted.
  #nextToDownload() {
    const now = performance.now();
    let best = null;
    for (const tile of this.#tiles.values()) {
      if (tile.state !== "new" || now - tile.wantedAt >= RECENT_MS) continue;
      const isBetter =
        !best ||
        tile.level > best.level ||
        (tile.level === best.level && tile.wantedAt > best.wantedAt);
      if (isBetter) best = tile;
    }
    return best;
  }

  async #download(tile) {
    const { offsets, counts } = this.#levels[tile.level];
    tile.state = "loading";
    this.#downloads++;
    try {
      const bytes = await this.#readBytes(offsets[tile.index], counts[tile.index]);
      tile.image = await createImageBitmap(new Blob([bytes], { type: "image/webp" }));
      tile.state = "loaded";
    } catch {
      tile.state = "failed";
      tile.retryAt = performance.now() + RETRY_MS;
      setTimeout(this.#onChange, RETRY_MS + 100); // drawing again asks for the tile again
    }
    this.#downloads--;
    this.#onChange();
    this.#startDownloads();
  }

  async #readBytes(start, length) {
    const headers = { Range: `bytes=${start}-${start + length - 1}` };
    const response = await fetch(this.#url, { headers });
    if (response.status !== PARTIAL_CONTENT) {
      throw new Error(
        `This map needs a server that can send part of a file (HTTP ${response.status})`,
      );
    }
    return response.arrayBuffer();
  }
}
