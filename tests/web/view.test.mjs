import assert from "node:assert/strict";
import { test } from "node:test";
import { View } from "../../cambridge/web/js/view.js";

const map = { width: 1000, height: 800 };

test("stays on the map and within the zoom limits", () => {
  const view = new View(map, { x: 500, y: 400, width: 100 });
  view.move({ x: -50, y: 900, width: 5000 });
  assert.deepEqual([view.x, view.y, view.width], [0, 800, 1150]);
  view.move({ width: 1 });
  assert.equal(view.width, 18);
});

test("zooming keeps the point under the pointer in place", () => {
  const view = new View(map, { x: 500, y: 400, width: 200 });
  const shareAcross = () => (550 - view.x) / view.width;
  const before = shareAcross();
  view.zoomAround(550, 400, 0.5);
  assert.equal(view.width, 100);
  assert.equal(shareAcross(), before);
});

test("tells listeners who moved it", () => {
  const view = new View(map, { x: 500, y: 400, width: 200 });
  const sources = [];
  view.onMove((source) => sources.push(source));
  view.move({ x: 510 }, "model");
  view.move({ x: 520 });
  assert.deepEqual(sources, ["model", null]);
});
