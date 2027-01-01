// The 2D pane: the scanned map with the traced outlines drawn over it.

import { GUESSED } from "./palette.js";
import { boundsOf, overlaps, thinRing } from "./parts.js";
import { oncePerFrame } from "./redraw.js";

const PAPER = "#ece8dd";
const OUTLINE = "#1236c9";
const SELECTED_FILL = "#1236c94d";
const OUTLINES_UP_TO_M = 900; // farther out, the traced outlines would hide the map
const SHEET_LINE = "#0b7a3b";
const SHEET_NAME_FONT = "700 15px system-ui, sans-serif";
const SMALLEST_SHEET_NAME = 0.6; // of its usual size, when most of the map is showing
const SHEET_NAMES_SHRINK_FROM_M = 2500;
const SHEET_LINES_SHRINK_FROM_M = 6000; // in a large city, they would hide the map
const GUESSED_DASHES = [0.6, 0.5]; // meters
const STROKED_AT_ONCE = 50; // outlines
const ZOOM_PER_SCROLL = 0.0018;
const MAX_CLICK_MOVE = 6; // pixels a pointer may move and still count as a click

export class MapPane {
  #canvas;
  #context;
  #view;
  #tiles;
  #base = null;
  #onPick;
  #index = null;
  #background = null;
  #sheets = null;
  #selected = null;
  #showsOutlines = true;
  #outlinesUpTo;

  // `onPick` gets the part that was clicked, or null. `outlinesUpTo` is how many meters of ground
  // may be on screen before the outlines disappear.
  constructor(canvas, view, tiles, onPick, outlinesUpTo = OUTLINES_UP_TO_M) {
    this.#canvas = canvas;
    this.#context = canvas.getContext("2d");
    this.#view = view;
    this.#tiles = tiles;
    this.#onPick = onPick;
    this.#outlinesUpTo = outlinesUpTo;
    this.requestDraw = oncePerFrame(() => this.#draw());
    view.onMove(this.requestDraw);
    new ResizeObserver(() => this.#resize()).observe(canvas);
    this.#listenToPointer();
  }

  set index(index) {
    this.#index = index;
    this.requestDraw();
  }

  // What to show in place of the scanned map, as { draw(context, area, scale) }, or null.
  set base(base) {
    this.#base = base;
    this.requestDraw();
  }

  // Other outlines to draw under the main ones, as { index, color }, or null.
  set background(background) {
    this.#background = background;
    this.requestDraw();
  }

  // The areas that came from each sheet, as a list of { name, middle, rings }, or null.
  set sheets(sheets) {
    this.#sheets = sheets?.map((sheet) => ({ ...sheet, bounds: boundsOf(sheet) })) ?? null;
    this.requestDraw();
  }

  set selected(part) {
    this.#selected = part;
    this.requestDraw();
  }

  get showsOutlines() {
    return this.#showsOutlines;
  }

  set showsOutlines(shows) {
    this.#showsOutlines = shows;
    this.requestDraw();
  }

  get aspect() {
    return this.#canvas.clientWidth / this.#canvas.clientHeight;
  }

  #resize() {
    if (!this.#canvas.clientWidth) return; // hidden
    this.#canvas.width = this.#canvas.clientWidth * devicePixelRatio;
    this.#canvas.height = this.#canvas.clientHeight * devicePixelRatio;
    this.#draw();
  }

  // ---- Drawing ----

  #draw() {
    if (!this.#canvas.clientWidth) return;
    const context = this.#context;
    const { width, height } = this.#canvas;
    const scale = width / this.#view.width; // canvas pixels per meter
    const left = this.#view.x - this.#view.width / 2;
    const top = this.#view.y - height / scale / 2;
    const area = { left, top, right: left + width / scale, bottom: top + height / scale };

    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = PAPER;
    context.fillRect(0, 0, width, height);
    if (this.#base) this.#base.draw(context, area, scale);
    else if (this.#tiles.isOpen) this.#drawTiles(area, scale);

    context.setTransform(scale, 0, 0, scale, -left * scale, -top * scale); // now in meters
    const linePixel = devicePixelRatio / scale;
    if (this.#view.width < this.#outlinesUpTo) {
      if (this.#background) this.#drawBackground(area, linePixel);
      if (this.#showsOutlines) this.#drawOutlines(area, 1.3 * linePixel);
    }
    if (this.#selected) this.#drawSelected(3 * linePixel);
    if (this.#sheets) this.#drawSheets(area, linePixel);
  }

  // Draw from coarse to sharp, so that coarse tiles show where sharp ones haven't arrived.
  #drawTiles(area, scale) {
    const smallest = this.#tiles.smallestLevel;
    const sharpest = this.#tiles.levelFor(scale);
    for (let level = smallest; level >= sharpest; level--) {
      for (const tile of this.#tiles.tilesIn(level, area)) {
        if (level === sharpest || level === smallest) this.#tiles.want(tile);
        if (tile.image) this.#drawTile(tile, area, scale);
      }
    }
    this.#tiles.trim();
  }

  #drawTile({ image, usedWidth, usedHeight, ...tile }, area, scale) {
    // Whole pixels, so that tiles meet without a gap.
    const left = Math.round((tile.left - area.left) * scale);
    const top = Math.round((tile.top - area.top) * scale);
    const right = Math.round((tile.right - area.left) * scale);
    const bottom = Math.round((tile.bottom - area.top) * scale);
    const [width, height] = [usedWidth * image.width, usedHeight * image.height];
    this.#context.drawImage(image, 0, 0, width, height, left, top, right - left, bottom - top);
  }

  #drawBackground(area, lineWidth) {
    this.#context.lineWidth = lineWidth;
    this.#context.strokeStyle = this.#background.color;
    this.#strokeParts([...this.#background.index.near(area)]);
  }

  // Solid lines where the number of stories was read, dashed ones where it is a guess.
  #drawOutlines(area, lineWidth) {
    if (!this.#index) return;
    const parts = [...this.#index.near(area)];
    this.#context.lineWidth = lineWidth;
    this.#context.strokeStyle = OUTLINE;
    this.#strokeParts(parts.filter((part) => part.certainty !== GUESSED));
    this.#context.setLineDash(GUESSED_DASHES);
    this.#strokeParts(parts.filter((part) => part.certainty === GUESSED));
    this.#context.setLineDash([]);
  }

  #drawSelected(lineWidth) {
    this.#tracePath([this.#selected]);
    this.#context.fillStyle = SELECTED_FILL;
    this.#context.fill("evenodd"); // leaves courtyards empty
    this.#context.lineWidth = lineWidth;
    this.#context.strokeStyle = OUTLINE;
    this.#context.stroke();
  }

  // These show at every zoom. A white edge keeps them apart from the ink on the map.
  #drawSheets(area, linePixel) {
    const context = this.#context;
    const sheets = this.#sheets.filter(({ bounds }) => overlaps(bounds, area));
    // Far out, most points of an outline fall on the same pixel.
    const outlines = sheets.map(({ rings }) => ({
      rings: rings.map((ring) => thinRing(ring, linePixel)),
    }));
    const lineScale = linePixel * Math.min(1, SHEET_LINES_SHRINK_FROM_M / this.#view.width);
    const outline = (width) => {
      context.lineWidth = width * lineScale;
      this.#strokeParts(outlines);
    };
    const shrink = SHEET_NAMES_SHRINK_FROM_M / this.#view.width;
    const nameScale = linePixel * Math.min(1, Math.max(SMALLEST_SHEET_NAME, shrink));
    context.lineJoin = "round";
    context.strokeStyle = "#fff";
    outline(5);
    context.strokeStyle = SHEET_LINE;
    outline(2.5);

    context.textAlign = "center";
    context.textBaseline = "middle";
    context.font = SHEET_NAME_FONT;
    for (const { name, middle, bounds } of sheets) {
      if (!middle) continue; // too small a piece for a name
      const width = context.measureText(name).width + 12;
      if (bounds.right - bounds.left < width * nameScale) continue; // too far out to fit it
      context.save();
      context.translate(...middle);
      context.scale(nameScale, nameScale);
      context.fillStyle = SHEET_LINE;
      context.fillRect(-width / 2, -12, width, 24);
      context.fillStyle = "#fff";
      context.fillText(name, 0, 1);
      context.restore();
    }
    context.lineJoin = "miter";
  }

  // A few at a time, since browsers take far longer to draw one path with thousands of outlines.
  #strokeParts(parts) {
    for (let i = 0; i < parts.length; i += STROKED_AT_ONCE) {
      this.#tracePath(parts.slice(i, i + STROKED_AT_ONCE));
      this.#context.stroke();
    }
  }

  #tracePath(parts) {
    this.#context.beginPath();
    for (const ring of parts.flatMap((part) => part.rings)) {
      this.#context.moveTo(ring[0], ring[1]);
      for (let i = 2; i < ring.length; i += 2) this.#context.lineTo(ring[i], ring[i + 1]);
      this.#context.closePath();
    }
  }

  // ---- Mouse and touch ----

  get #metersPerPixel() {
    return this.#view.width / this.#canvas.clientWidth;
  }

  // The place on the map under a point of the window.
  #placeAt(clientX, clientY) {
    const box = this.#canvas.getBoundingClientRect();
    return [
      this.#view.x + (clientX - box.left - box.width / 2) * this.#metersPerPixel,
      this.#view.y + (clientY - box.top - box.height / 2) * this.#metersPerPixel,
    ];
  }

  #listenToPointer() {
    const pointers = new Map(); // the last event of each finger or button that is down
    let distance = 0; // how far they have moved since the last press

    this.#canvas.addEventListener("pointerdown", (event) => {
      pointers.set(event.pointerId, event);
      distance = 0;
    });
    // These listen on the window, since a drag can leave the pane.
    addEventListener("pointermove", (event) => {
      const before = pointers.get(event.pointerId);
      if (!before) return;
      pointers.set(event.pointerId, event);
      if (pointers.size === 2) {
        const other = [...pointers.values()].find((e) => e.pointerId !== event.pointerId);
        this.#pinch(before, event, other);
        distance = Infinity;
      } else {
        const moveX = event.clientX - before.clientX;
        const moveY = event.clientY - before.clientY;
        distance += Math.abs(moveX) + Math.abs(moveY);
        this.#view.move({
          x: this.#view.x - moveX * this.#metersPerPixel,
          y: this.#view.y - moveY * this.#metersPerPixel,
        });
      }
    });
    addEventListener("pointerup", (event) => pointers.delete(event.pointerId));
    addEventListener("pointercancel", (event) => pointers.delete(event.pointerId));

    this.#canvas.addEventListener("click", (event) => {
      if (distance >= MAX_CLICK_MOVE) return;
      const place = this.#placeAt(event.clientX, event.clientY);
      this.#onPick(this.#index?.at(...place) ?? null);
    });
    this.#canvas.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        const place = this.#placeAt(event.clientX, event.clientY);
        this.#view.zoomAround(...place, Math.exp(event.deltaY * ZOOM_PER_SCROLL));
      },
      { passive: false },
    );
  }

  // One finger moved from `before` to `after` while the other stayed in place.
  #pinch(before, after, other) {
    const distanceTo = (event) =>
      Math.hypot(event.clientX - other.clientX, event.clientY - other.clientY);
    const middleX = (after.clientX + other.clientX) / 2;
    const middleY = (after.clientY + other.clientY) / 2;
    const factor = distanceTo(before) / Math.max(distanceTo(after), 1);
    this.#view.zoomAround(...this.#placeAt(middleX, middleY), factor);
  }
}
