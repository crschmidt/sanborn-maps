import assert from "node:assert/strict";
import { test } from "node:test";
import {
  contains,
  describePart,
  describeStories,
  overlaps,
  PartIndex,
  thinRing,
  unpackPart,
} from "../../viewer/3d/js/parts.js";

// A 10 by 10 m brick building at (100, 100), with a 2 by 2 m courtyard in its middle.
const row = [1, 0, "2.5B", 121, 0, [1000, 1000, 100, 0, 0, 100, -100, 0]];
const courtyard = [1040, 1040, 20, 0, 0, 20, -20, 0];
const building = unpackPart([...row, courtyard]);

test("unpacks positions and heights into meters", () => {
  assert.equal(building.height, 12.1);
  assert.deepEqual(building.rings[0], [100, 100, 110, 100, 110, 110, 100, 110]);
  assert.deepEqual(building.rings[1], [104, 104, 106, 104, 106, 106, 104, 106]);
});

test("a courtyard is not inside the building", () => {
  assert.ok(contains(building, 102, 102));
  assert.ok(!contains(building, 105, 105));
  assert.ok(!contains(building, 95, 105));
});

test("finds the part at a point, and the parts near an area", () => {
  const index = new PartIndex([building]);
  assert.equal(index.at(102, 102), building);
  assert.equal(index.at(105, 105), null);
  assert.equal(index.at(4000, 4000), null);
  assert.equal(index.near({ left: 90, top: 90, right: 300, bottom: 300 }).size, 1);
  assert.equal(index.near({ left: 600, top: 600, right: 700, bottom: 700 }).size, 0);
});

test("describes stories in words", () => {
  assert.equal(describeStories("1"), "1 story");
  assert.equal(describeStories("1.5"), "1½ stories");
  assert.equal(describeStories("2.5B"), "2½ stories and basement");
  assert.equal(describeStories("1=3"), "1 story, as tall as 3");
});

test("describes a part and a spire", () => {
  const { title, details } = describePart(building);
  assert.equal(title, "2½ stories and basement");
  assert.equal(details, "Brick, drawn 12.1 m (40 ft) tall. Number read from the map.");
  assert.equal(describePart({ ...building, spireHeight: 30.48 }).title, "Spire");
});

test("tells whether two rectangles touch", () => {
  const box = { left: 10, top: 10, right: 20, bottom: 20 };
  assert.ok(overlaps(box, { left: 0, top: 0, right: 100, bottom: 100 }));
  assert.ok(overlaps(box, { left: 15, top: 15, right: 30, bottom: 30 }));
  assert.ok(!overlaps(box, { left: 21, top: 10, right: 30, bottom: 20 }));
  assert.ok(!overlaps(box, { left: 10, top: 0, right: 20, bottom: 9 }));
});

test("leaves out points too close together to see", () => {
  const ring = [0, 0, 1, 0, 2, 0, 10, 0, 10, 10, 10, 11, 0, 10];
  assert.deepEqual(thinRing(ring, 5), [0, 0, 10, 0, 10, 10, 0, 10]);
  assert.deepEqual(thinRing(ring, 0.1), ring);
});
