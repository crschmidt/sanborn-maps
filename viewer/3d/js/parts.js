// The building parts: loading them, finding them by place, and describing them.
//
// Positions are in meters from the map's top left corner: x to the east, y to the south.
// A ring is a flat list of coordinates, [x, y, x, y, ...], without repeating the first point.
// A part's first ring is its outer wall. Any others are courtyards.

import { CERTAINTIES, MATERIALS } from "./palette.js";

const METERS_PER_FOOT = 0.3048;
const CELL_M = 50;

// Turn one row of parts.json into a part. `export.py` describes the format.
export function unpackPart(row) {
  const [material, certainty, stories, height, spireHeight, ...rings] = row;
  const roof = typeof rings[0] === "string" ? rings.shift() : null;
  return {
    material,
    certainty,
    stories, // as on the map, such as "2.5B" or "1=3"
    height: height / 10, // of the walls, in meters
    spireHeight: spireHeight / 10, // 0 if there is no spire
    mansard: roof && unpackMansard(roof), // null if the roof is flat
    rings: rings.map(unpackRing),
  };
}

// "wood" is a wooden French roof, and "iron 2" is an iron one that is two stories high.
function unpackMansard(roof) {
  const [frame, stories = "1"] = roof.split(" ");
  return { frame, stories: Number(stories) };
}

// The file has the first point and then the step to each next one, in tenths of a meter.
export function unpackRing(steps) {
  const ring = new Array(steps.length);
  let x = 0;
  let y = 0;
  for (let i = 0; i < steps.length; i += 2) {
    x += steps[i];
    y += steps[i + 1];
    ring[i] = x / 10;
    ring[i + 1] = y / 10;
  }
  return ring;
}

// Load every part. `onProgress` gets the number of megabytes loaded so far.
export async function loadParts(url, onProgress) {
  const response = await fetch(url);
  const pieces = [];
  let loaded = 0;
  for await (const piece of readPieces(response.body)) {
    pieces.push(piece);
    loaded += piece.length;
    onProgress(loaded / 1e6);
  }
  const rows = JSON.parse(await new Blob(pieces).text());
  return rows.map(unpackPart);
}

// Safari can't loop over a stream directly.
async function* readPieces(stream) {
  const reader = stream.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    yield value;
  }
}

// The smallest upright rectangle around a part.
export function boundsOf(part) {
  const ring = part.rings[0];
  const bounds = { left: Infinity, top: Infinity, right: 0, bottom: 0 };
  for (let i = 0; i < ring.length; i += 2) {
    bounds.left = Math.min(bounds.left, ring[i]);
    bounds.right = Math.max(bounds.right, ring[i]);
    bounds.top = Math.min(bounds.top, ring[i + 1]);
    bounds.bottom = Math.max(bounds.bottom, ring[i + 1]);
  }
  return bounds;
}

export function overlaps(a, b) {
  return a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top;
}

// Leave out the points of a ring that are closer than `spacing` to the last one that was kept.
export function thinRing(ring, spacing) {
  const kept = [ring[0], ring[1]];
  for (let i = 2; i < ring.length; i += 2) {
    const x = ring[i] - kept[kept.length - 2];
    const y = ring[i + 1] - kept[kept.length - 1];
    if (x * x + y * y >= spacing * spacing) kept.push(ring[i], ring[i + 1]);
  }
  return kept;
}

// Count how many walls lie to the right of the point. Inside a part, that number is odd.
export function contains(part, x, y) {
  let isInside = false;
  for (const ring of part.rings) {
    let previous = ring.length - 2;
    for (let i = 0; i < ring.length; i += 2) {
      const [x1, y1, x2, y2] = [ring[i], ring[i + 1], ring[previous], ring[previous + 1]];
      const crosses = y1 > y !== y2 > y;
      if (crosses && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) isInside = !isInside;
      previous = i;
    }
  }
  return isInside;
}

// Finds parts by position without looking at all 35,000 of them. It lists the parts that touch
// each cell of a square grid.
export class PartIndex {
  #parts;
  #cells = new Map();

  constructor(parts) {
    this.#parts = parts;
    for (const part of parts) {
      for (const key of cellsIn(boundsOf(part))) {
        if (!this.#cells.has(key)) this.#cells.set(key, []);
        this.#cells.get(key).push(part);
      }
    }
  }

  // The part at a point, or null.
  at(x, y) {
    const [key] = cellsIn({ left: x, top: y, right: x, bottom: y });
    return this.#cells.get(key)?.find((part) => contains(part, x, y)) ?? null;
  }

  // Every part in or near a rectangle.
  near(bounds) {
    const found = new Set();
    for (const key of cellsIn(bounds)) {
      for (const part of this.#cells.get(key) ?? []) found.add(part);
    }
    return found;
  }
}

function* cellsIn({ left, top, right, bottom }) {
  for (let row = Math.floor(top / CELL_M); row <= bottom / CELL_M; row++) {
    for (let column = Math.floor(left / CELL_M); column <= right / CELL_M; column++) {
      yield `${column},${row}`;
    }
  }
}

// "2.5B" becomes "2½ stories and basement", and "1=3" becomes "1 story, as tall as 3".
export function describeStories(label) {
  const [stories, asTallAs] = label.split("=");
  if (asTallAs) return `${describeStories(stories)}, as tall as ${asTallAs.replace(".5", "½")}`;
  const count = stories.replace("B", "").replace(".5", "½");
  const unit = count === "1" ? "story" : "stories";
  const basement = stories.endsWith("B") ? " and basement" : "";
  return `${count} ${unit}${basement}`;
}

function describeMansard({ frame, stories }) {
  const size = stories === 2 ? ", two stories high" : "";
  return `French (mansard) roof of ${frame}${size}.`;
}

export function describePart(part) {
  const height = part.spireHeight || part.height;
  const feet = Math.round(height / METERS_PER_FOOT);
  return {
    title: part.spireHeight ? "Spire" : describeStories(part.stories),
    details:
      `${MATERIALS[part.material].name}, drawn ${height.toFixed(1)} m (${feet} ft) tall. ` +
      (part.mansard ? `${describeMansard(part.mansard)} ` : "") +
      CERTAINTIES[part.certainty].description,
  };
}
