// Shows a joined atlas with the outlines of its sheets and of today's buildings and parcels over it.
//
// `python -m georeference view atlases/somerville/map` writes the data and opens this page with
// ?atlas=atlases/somerville/map. On the public site, the data is in the page's own folder instead.
// The map pane and its parts are shared with the 3D viewer in viewer/3d/js/.

import { MapPane } from "../3d/js/map-pane.js";
import { PartIndex, unpackRing } from "../3d/js/parts.js";
import { onceSettled } from "../3d/js/redraw.js";
import { MapTiles } from "../3d/js/tiles.js";
import { View } from "../3d/js/view.js";
import { GoogleTiles } from "./google.js";

const OUTLINES_UP_TO_M = 2500; // farther out, the outlines would hide the map
const PARCEL_COLOR = "#b3126f";
const FIRST_WIDTH_M = 700;
const ADDRESS_DELAY_MS = 300; // browsers limit how often a page may change its address

const byId = (id) => document.getElementById(id);
const atlas = new URLSearchParams(location.search).get("atlas");
const folder = atlas ? `../../${atlas}/work/view/` : "";

async function loadJson(name) {
  const response = await fetch(folder + name);
  if (!response.ok) throw new Error(`${name} did not load (HTTP ${response.status})`);
  return response.json();
}

// The address looks like #x=2500&y=2300&width=700, in meters from the map's top left corner.
function readAddress() {
  const fields = new URLSearchParams(location.hash.slice(1));
  const [x, y, width] = ["x", "y", "width"].map((name) => parseFloat(fields.get(name)));
  return [x, y, width].every(Number.isFinite) ? { x, y, width } : null;
}

// Turns the shapes in a file into an index that the map pane can draw. Each ring is a part of its
// own, since one parcel can be all the streets of a city, with a ring around every block. This way
// the pane draws only the rings that are in view.
const indexOf = (shapes) =>
  new PartIndex(shapes.flat().map((ring) => ({ rings: [unpackRing(ring)] })));

const isOn = (button) => button.getAttribute("aria-pressed") === "true";

// Makes a button switch between on and off. `onChange` gets the new state.
function listenToSwitch(button, onChange) {
  button.addEventListener("click", () => {
    button.setAttribute("aria-pressed", !isOn(button));
    onChange(isOn(button));
  });
}

// Adds buttons that swap the old map for Google's road map or satellite pictures.
function addGoogle(pane, world) {
  const bases = {
    "Old map": null,
    "Road map": new GoogleTiles(world, "m", pane.requestDraw),
    Satellite: new GoogleTiles(world, "s", pane.requestDraw),
  };
  const group = document.createElement("span");
  group.id = "bases";
  group.role = "group";
  group.ariaLabel = "Background";
  const buttons = Object.entries(bases).map(([name, base]) => {
    const button = document.createElement("button");
    button.textContent = name;
    button.setAttribute("aria-pressed", base === null);
    button.addEventListener("click", () => {
      for (const other of buttons) other.setAttribute("aria-pressed", other === button);
      pane.base = base;
    });
    return button;
  });
  group.append(...buttons);
  byId("buttons").append(group);
}

async function start() {
  const meta = await loadJson("meta.json");
  document.title = meta.title;
  const middle = { x: meta.width / 2, y: meta.height / 2 };
  const view = new View(meta, { ...(meta.start ?? middle), width: FIRST_WIDTH_M });
  const tiles = new MapTiles(folder + meta.map, meta.width, () => pane.requestDraw());
  const pane = new MapPane(byId("map"), view, tiles, () => {}, OUTLINES_UP_TO_M);

  const showNote = () => {
    const wanted = [
      isOn(byId("outlines")) && "buildings",
      !byId("parcels").hidden && isOn(byId("parcels")) && "parcels",
    ].filter(Boolean);
    const tooFar = wanted.length && view.width >= OUTLINES_UP_TO_M;
    byId("note").textContent = tooFar ? `Zoom in to see today’s ${wanted.join(" and ")}.` : "";
  };
  listenToSwitch(byId("outlines"), (shows) => {
    pane.showsOutlines = shows;
    showNote();
  });
  if (meta.world) addGoogle(pane, meta.world);
  byId("whole-map").addEventListener("click", () => {
    view.move({ ...middle, width: Math.max(meta.width, meta.height * pane.aspect) * 1.02 });
  });

  const goToAddress = () => view.move(readAddress() ?? {});
  goToAddress();
  addEventListener("hashchange", goToAddress);
  const updateAddress = () => {
    const place = ["x", "y", "width"].map((name) => `${name}=${view[name].toFixed(1)}`);
    history.replaceState(null, "", `#${place.join("&")}`);
  };
  view.onMove(onceSettled(updateAddress, ADDRESS_DELAY_MS));

  const [buildings, parcels, sheets] = await Promise.all([
    loadJson("buildings.json"),
    loadJson("parcels.json"),
    loadJson("sheets.json"),
    tiles.open(),
  ]);
  pane.index = indexOf(buildings);
  if (parcels.length) {
    const background = { index: indexOf(parcels), color: PARCEL_COLOR };
    const showParcels = (shows) => {
      pane.background = shows ? background : null;
      showNote();
    };
    byId("parcels").hidden = false;
    listenToSwitch(byId("parcels"), showParcels);
    showParcels(true);
  }
  const areas = sheets.map((sheet) => ({ ...sheet, rings: sheet.rings.map(unpackRing) }));
  pane.sheets = areas;
  listenToSwitch(byId("sheets"), (shows) => {
    pane.sheets = shows ? areas : null;
  });
  view.onMove(showNote);
  showNote();
}

start().catch((error) => {
  byId("note").textContent = `The map did not load. ${error.message}`;
});
