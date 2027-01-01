// The shape of French (mansard) roofs: a flat top with steep sides.
//
// The map marks these roofs but doesn't give their size, so the sizes here are typical ones. The
// steep part is drawn inside the building's height, not on top of it.

const STORY_M = 3; // height of the steep part for each story inside it
const INSET_M = 1; // how far the top is set back for each of those stories
const MAX_SHARE = 0.6; // of the building's height that may be steep
const WALL_GAP_M = 0.4; // how far outside a wall to look for the next building
// Where the roof would fold over itself, leave out more small corners, then set it back less.
const DETAILS_M = [0.3, 0.9];
const SHARES = [1, 0.6, 0.35];
const LONGEST_MOVE = 2.5; // how far a sharp corner may move, in insets

// Work out the roof of each marked part. `index` finds the parts next to it. This adds
// `mansard.base`, the height where the steep part starts, and `mansard.top`, the ring around the
// flat top with one point for each point of the part's outer ring. Where no such ring fits, `top`
// is null and the roof stays flat.
export function shapeMansards(parts, index) {
  for (const part of parts) {
    if (!part.mansard) continue;
    const { stories } = part.mansard;
    part.mansard.base = part.height - Math.min(STORY_M * stories, MAX_SHARE * part.height);
    part.mansard.top = findTop(part, index);
  }
}

function findTop(part, index) {
  const [outer, ...courtyards] = part.rings;
  for (const detail of DETAILS_M) {
    const corners = mainCorners(outer, detail);
    const ring = corners.flatMap((i) => [outer[2 * i], outer[2 * i + 1]]);
    const isShared = findSharedWalls(part, ring, index);
    for (const share of SHARES) {
      const inset = INSET_M * part.mansard.stories * share;
      const distances = isShared.map((shared) => (shared ? 0 : inset));
      const top = insetRing(ring, distances);
      if (top && courtyards.every((courtyard) => surrounds(top, courtyard))) {
        return addSmallCorners(outer, corners, top);
      }
    }
  }
  return null;
}

// The places in a ring of the points to keep when corners smaller than `detail` are left out.
function mainCorners(ring, detail) {
  const kept = Array.from({ length: ring.length / 2 }, (_, i) => i);
  while (kept.length > 3) {
    let smallest = 0;
    let least = Infinity;
    kept.forEach((corner, i) => {
      const before = kept[(i + kept.length - 1) % kept.length];
      const after = kept[(i + 1) % kept.length];
      const size = distanceToLine(ring, corner, before, after);
      if (size < least) [smallest, least] = [i, size];
    });
    if (least >= detail) break;
    kept.splice(smallest, 1);
  }
  return kept;
}

function distanceToLine(ring, corner, start, end) {
  const share = shareAlong(ring, corner, start, end);
  const x = ring[2 * start] + share * (ring[2 * end] - ring[2 * start]);
  const y = ring[2 * start + 1] + share * (ring[2 * end + 1] - ring[2 * start + 1]);
  return Math.hypot(ring[2 * corner] - x, ring[2 * corner + 1] - y);
}

// How far along the line from one point of a ring to another a third one is, from 0 to 1.
function shareAlong(ring, corner, start, end) {
  const [dx, dy] = [ring[2 * end] - ring[2 * start], ring[2 * end + 1] - ring[2 * start + 1]];
  const along =
    (ring[2 * corner] - ring[2 * start]) * dx + (ring[2 * corner + 1] - ring[2 * start + 1]) * dy;
  return Math.min(Math.max(along / (dx * dx + dy * dy || 1), 0), 1);
}

// Give the corners that were left out a place along the top's edges.
function addSmallCorners(ring, corners, top) {
  const count = ring.length / 2;
  const full = new Array(ring.length);
  corners.forEach((start, i) => {
    const next = (i + 1) % corners.length;
    const end = corners[next];
    for (let corner = start; corner !== end; corner = (corner + 1) % count) {
      const share = corner === start ? 0 : shareAlong(ring, corner, start, end);
      full[2 * corner] = top[2 * i] + share * (top[2 * next] - top[2 * i]);
      full[2 * corner + 1] = top[2 * i + 1] + share * (top[2 * next + 1] - top[2 * i + 1]);
    }
  });
  return full;
}

// Which edges of a part's ring stand against a building that reaches past the start of the roof.
// Those stay upright, as between row houses.
function findSharedWalls(part, ring, index) {
  const outward = signedArea(ring) > 0 ? WALL_GAP_M : -WALL_GAP_M;
  return edgesOf(ring).map(([x1, y1, x2, y2]) => {
    const length = Math.hypot(x2 - x1, y2 - y1) || 1;
    const asideX = (outward * (y2 - y1)) / length;
    const asideY = (-outward * (x2 - x1)) / length;
    const covered = [0.2, 0.5, 0.8].filter((share) => {
      const x = x1 + share * (x2 - x1) + asideX;
      const y = y1 + share * (y2 - y1) + asideY;
      const other = index.at(x, y);
      return other && other !== part && other.height > part.mansard.base + 0.5;
    });
    return covered.length >= 2;
  });
}

// Move each edge of a ring inward by its own distance. Returns a ring with the same number of
// points, or null if it would fold over itself.
export function insetRing(ring, distances) {
  const count = ring.length / 2;
  const inward = signedArea(ring) > 0 ? 1 : -1;
  const edges = edgesOf(ring);
  const normals = edges.map(([x1, y1, x2, y2]) => {
    const length = Math.hypot(x2 - x1, y2 - y1) || 1;
    return [(-inward * (y2 - y1)) / length, (inward * (x2 - x1)) / length];
  });
  const top = [];
  for (let i = 0; i < count; i++) {
    const before = (i + count - 1) % count;
    const [dx, dy] = cornerMove(normals[before], distances[before], normals[i], distances[i]);
    top.push(ring[2 * i] + dx, ring[2 * i + 1] + dy);
  }
  const keepsDirection = edgesOf(top).every(([x1, y1, x2, y2], i) => {
    const [a1, b1, a2, b2] = edges[i];
    return (x2 - x1) * (a2 - a1) + (y2 - y1) * (b2 - b1) >= 0;
  });
  return keepsDirection && !crossesItself(top) ? top : null;
}

// How a corner moves when the two edges that meet there move inward.
function cornerMove([ax, ay], a, [bx, by], b) {
  const turn = ax * by - ay * bx;
  if (Math.abs(turn) < 0.1) {
    // Almost straight on, so there is no corner to speak of.
    const distance = Math.min(a, b);
    return [((ax + bx) / 2) * distance, ((ay + by) / 2) * distance];
  }
  const dx = (a * by - b * ay) / turn;
  const dy = (b * ax - a * bx) / turn;
  const shrink = Math.min(1, (LONGEST_MOVE * Math.max(a, b)) / (Math.hypot(dx, dy) || 1));
  return [dx * shrink, dy * shrink];
}

// Twice the area inside a ring. Its sign says which way the ring runs.
function signedArea(ring) {
  return edgesOf(ring).reduce((sum, [x1, y1, x2, y2]) => sum + x1 * y2 - x2 * y1, 0);
}

function edgesOf(ring) {
  const edges = [];
  for (let i = 0; i < ring.length; i += 2) {
    const next = (i + 2) % ring.length;
    edges.push([ring[i], ring[i + 1], ring[next], ring[next + 1]]);
  }
  return edges;
}

function crossesItself(ring) {
  const edges = edgesOf(ring);
  return edges.some((edge, i) =>
    edges
      .slice(i + 2)
      .some((other, j) => !(i === 0 && i + 2 + j === edges.length - 1) && cross(edge, other)),
  );
}

function cross([ax, ay, bx, by], [cx, cy, dx, dy]) {
  const side = (px, py, qx, qy, rx, ry) => Math.sign((qx - px) * (ry - py) - (qy - py) * (rx - px));
  return (
    side(ax, ay, bx, by, cx, cy) * side(ax, ay, bx, by, dx, dy) < 0 &&
    side(cx, cy, dx, dy, ax, ay) * side(cx, cy, dx, dy, bx, by) < 0
  );
}

// Whether a courtyard lies well inside a ring.
function surrounds(ring, courtyard) {
  const edges = edgesOf(ring);
  if (edgesOf(courtyard).some((edge) => edges.some((other) => cross(edge, other)))) return false;
  const [x, y] = courtyard;
  const crossed = edges.filter(
    ([x1, y1, x2, y2]) => y1 > y !== y2 > y && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1,
  );
  return crossed.length % 2 === 1;
}
