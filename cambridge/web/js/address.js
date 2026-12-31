// The page's address remembers what is on screen, so that copying it shares the same view.
//
// It looks like #3d&x=3631.5&y=2874.2&width=260&tilt=54.4&turn=-14.3. The first word is the
// layout: "3d", "map", or nothing for both panes. Place is in meters from the map's top left
// corner, and angles are in degrees. Any part may be missing.

const LAYOUT_WORDS = { model: "3d", map: "map" };

const toDegrees = (radians) => (radians * 180) / Math.PI;
const toRadians = (degrees) => (degrees * Math.PI) / 180;
const round = (value) => Number(value.toFixed(1));

// `place` is {x, y, width}. `angle` is {tilt, turn} in radians.
export function formatAddress({ layout, place, angle }) {
  const numbers = {
    x: place.x,
    y: place.y,
    width: place.width,
    tilt: toDegrees(angle.tilt),
    turn: toDegrees(angle.turn),
  };
  const fields = Object.entries(numbers).map(([name, value]) => `${name}=${round(value)}`);
  const word = LAYOUT_WORDS[layout];
  return `#${(word ? [word, ...fields] : fields).join("&")}`;
}

// `place` or `angle` is null if the address doesn't have all of it.
export function parseAddress(hash) {
  const fields = new URLSearchParams(hash.replace(/^#/, ""));
  const layouts = Object.keys(LAYOUT_WORDS);
  const layout = layouts.find((name) => fields.has(LAYOUT_WORDS[name])) ?? "both";
  const place = readNumbers(fields, ["x", "y", "width"]);
  const degrees = readNumbers(fields, ["tilt", "turn"]);
  const angle = degrees && { tilt: toRadians(degrees.tilt), turn: toRadians(degrees.turn) };
  return { layout, place, angle };
}

function readNumbers(fields, names) {
  const numbers = {};
  for (const name of names) {
    numbers[name] = parseFloat(fields.get(name));
    if (!Number.isFinite(numbers[name])) return null;
  }
  return numbers;
}
