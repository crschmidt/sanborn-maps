import assert from "node:assert/strict";
import { test } from "node:test";
import { formatAddress, parseAddress } from "../../cambridge/web/js/address.js";

const place = { x: 3631.52, y: 2874.2, width: 260 };
const angle = { tilt: 0.95, turn: -0.25 };

test("an address leads back to the same view", () => {
  for (const layout of ["both", "model", "map"]) {
    const parsed = parseAddress(formatAddress({ layout, place, angle }));
    assert.equal(parsed.layout, layout);
    assert.deepEqual(parsed.place, { x: 3631.5, y: 2874.2, width: 260 });
    assert.ok(Math.abs(parsed.angle.tilt - angle.tilt) < 0.001);
    assert.ok(Math.abs(parsed.angle.turn - angle.turn) < 0.001);
  }
});

test("addresses are short and readable", () => {
  const address = formatAddress({ layout: "model", place, angle });
  assert.equal(address, "#3d&x=3631.5&y=2874.2&width=260&tilt=54.4&turn=-14.3");
});

test("older addresses with only a layout still work", () => {
  assert.deepEqual(parseAddress("#3d"), { layout: "model", place: null, angle: null });
  assert.deepEqual(parseAddress("#map"), { layout: "map", place: null, angle: null });
  assert.deepEqual(parseAddress(""), { layout: "both", place: null, angle: null });
});

test("ignores a place or an angle that is damaged", () => {
  const { place, angle } = parseAddress("#x=100&y=oops&width=50&tilt=10");
  assert.equal(place, null);
  assert.equal(angle, null);
});
