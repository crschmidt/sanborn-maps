import assert from "node:assert/strict";
import { test } from "node:test";
import { evaluate, tilesOver, zoomFor } from "../../viewer/map/google.js";

// A map 1,000 m wide that covers a thousandth of the world, from its middle to the south-east.
const line = (middle, half, scale, start) => ({
  middle: [middle, middle],
  half: [half, half],
  powers: [
    [0, 0],
    [1, 0],
    [0, 1],
  ],
  factors: [
    [start + middle * scale, half * scale, 0],
    [start + middle * scale, 0, half * scale],
  ],
});
const world = { fromMap: line(500, 500, 1e-6, 0.5), toMap: line(0.5005, 0.0005, 1e6, -5e5) };
const area = { left: 10, top: 10, right: 990, bottom: 990 };

test("finds a place in the world and back", () => {
  const [x, y] = evaluate(world.fromMap, 250, 750);
  assert.ok(Math.abs(x - 0.50025) < 1e-12 && Math.abs(y - 0.50075) < 1e-12);
  const back = evaluate(world.toMap, x, y);
  assert.ok(Math.hypot(back[0] - 250, back[1] - 750) < 1e-6);
});

test("picks tiles near their own size that cover the screen", () => {
  const zoom = zoomFor(world, area, 1); // the whole world would be a million pixels wide
  assert.equal(zoom, 12);
  const tiles = [...tilesOver(world, area, zoom)];
  assert.equal(tiles.length, 25);
  assert.deepEqual(tiles[0], { zoom: 12, column: 2048, row: 2048 });
  assert.equal(zoomFor(world, area, 1e9), 20);
});
