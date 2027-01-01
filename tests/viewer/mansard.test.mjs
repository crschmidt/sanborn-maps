import assert from "node:assert/strict";
import { test } from "node:test";
import { insetRing, shapeMansards } from "../../viewer/3d/js/mansard.js";
import { describePart, PartIndex, unpackPart } from "../../viewer/3d/js/parts.js";

// Three row houses, 6 by 12 m and 12 m high. Rings are in steps of a tenth of a meter.
const house = (left, roof) =>
  unpackPart([1, 0, "3B", 120, 0, ...(roof ? [roof] : []), [left, 1000, 60, 0, 0, 120, -60, 0]]);

test("reads the roof, and a row without one has a flat roof", () => {
  assert.equal(house(1000).mansard, null);
  assert.deepEqual(house(1000, "wood").mansard, { frame: "wood", stories: 1 });
  assert.deepEqual(house(1000, "iron 2").mansard, { frame: "iron", stories: 2 });
  assert.match(describePart(house(1000, "iron 2")).details, /roof of iron, two stories high\./);
  assert.equal(house(1000, "wood").rings.length, 1);
});

test("slopes all sides of a house by itself, inside its height", () => {
  const part = house(1000, "wood");
  shapeMansards([part], new PartIndex([part]));
  assert.equal(part.mansard.base, 9);
  assert.deepEqual(part.mansard.top, [101, 101, 105, 101, 105, 111, 101, 111]);
});

test("keeps the wall between two row houses upright", () => {
  const parts = [house(1000, "wood"), house(1060, "wood"), house(1120)];
  shapeMansards(parts, new PartIndex(parts));
  assert.deepEqual(parts[0].mansard.top, [101, 101, 106, 101, 106, 111, 101, 111]);
  assert.deepEqual(parts[1].mansard.top, [106, 101, 112, 101, 112, 111, 106, 111]);
});

test("insets a ring that runs the other way", () => {
  assert.deepEqual(insetRing([0, 0, 0, 10, 10, 10, 10, 0], [1, 1, 1, 1]), [1, 1, 1, 9, 9, 9, 9, 1]);
});

test("a ring too narrow for the inset gives nothing", () => {
  assert.equal(insetRing([0, 0, 1, 0, 1, 10, 0, 10], [1, 1, 1, 1]), null);
});

test("leaves a very narrow part flat", () => {
  const part = unpackPart([0, 0, "1", 36, 0, "wood", [0, 0, 5, 0, 0, 100, -5, 0]]);
  shapeMansards([part], new PartIndex([part]));
  assert.equal(part.mansard.top, null);
});

test("small corners along a wall don't stop the roof", () => {
  const outline = [0, 0, 60, 0, 0, 50, 2, 1, -2, 1, 0, 68, -60, 0];
  const part = unpackPart([1, 0, "3B", 120, 0, "wood", outline]);
  shapeMansards([part], new PartIndex([part]));
  const { top } = part.mansard;
  assert.equal(top.length, part.rings[0].length);
  assert.deepEqual(top.slice(0, 4), [1, 1, 5, 1]);
  assert.ok(top.every((value) => value > 0.9 && value < 11.1));
});
