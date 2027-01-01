// Starts the page and connects its pieces.
//
// Both panes show the same place, which `view` keeps. The app loads the small meta.json first,
// so that the map appears while the building parts are still loading.

import { formatAddress, parseAddress } from "./address.js";
import { colorSwatch, fillInFacts, fillInTotals } from "./facts.js";
import { currentLayout, setUpLayoutButtons, showLayout } from "./layout.js";
import { MapPane } from "./map-pane.js";
import { shapeMansards } from "./mansard.js";
import { ModelPane } from "./model-pane.js";
import { COLOR_SCHEMES } from "./palette.js";
import { describePart, loadParts, PartIndex } from "./parts.js";
import { onceSettled } from "./redraw.js";
import { MapTiles } from "./tiles.js";
import { View } from "./view.js";

const HELP =
  "Click a building part in either pane. Drag to move, scroll to zoom, right-drag to turn the model. " +
  "Copy the page address to share this view.";
const ADDRESS_DELAY_MS = 300; // browsers limit how often a page may change its address

const byId = (id) => document.getElementById(id);

const meta = await (await fetch("meta.json")).json();
const view = new View(meta, meta.places[0]);
const tiles = new MapTiles(meta.map, meta.width, requestDraw);
const mapPane = new MapPane(byId("map"), view, tiles, select);
const modelPane = new ModelPane(byId("model-pane"), view, tiles, select);
let selected = null;

function requestDraw() {
  mapPane.requestDraw();
  modelPane.requestDraw();
}

// Clicking the selected part again clears the selection.
function select(part) {
  selected = part === selected ? null : part;
  mapPane.selected = selected;
  modelPane.selected = selected;
  if (selected) {
    const { title, details } = describePart(selected);
    const heading = document.createElement("b");
    heading.textContent = title;
    byId("description").replaceChildren(heading, ` ${details}`);
  } else {
    byId("description").textContent = HELP;
  }
}

function colorBy(schemeName) {
  for (const button of document.querySelectorAll("[data-color-by]")) {
    button.setAttribute("aria-pressed", button.dataset.colorBy === schemeName);
  }
  // Only some atlases have a color for iron, so leave out materials that this one doesn't list.
  const isUsed = ({ id }) => !id || meta.totals.some((total) => total.material === id);
  const classes = COLOR_SCHEMES[schemeName].classes.filter(isUsed);
  const entries = classes.map(({ shortName, color }) => {
    const entry = document.createElement("span");
    entry.append(colorSwatch(color), shortName);
    return entry;
  });
  byId("key").replaceChildren(...entries);
  modelPane.colorBy(schemeName);
}

function setUpButtons() {
  for (const place of meta.places) {
    const button = document.createElement("button");
    button.textContent = place.name;
    button.addEventListener("click", () => view.move(place));
    byId("places").append(button);
  }
  byId("whole-city").addEventListener("click", () => {
    const width = Math.max(meta.width, meta.height * mapPane.aspect) * 1.02;
    view.move({ x: meta.width / 2, y: meta.height / 2, width });
  });
  byId("outlines").addEventListener("click", (event) => {
    mapPane.showsOutlines = !mapPane.showsOutlines;
    event.target.setAttribute("aria-pressed", mapPane.showsOutlines);
  });
  for (const button of document.querySelectorAll("[data-color-by]")) {
    button.addEventListener("click", () => colorBy(button.dataset.colorBy));
  }
  byId("from-above").addEventListener("click", () => modelPane.lookFromAbove());
  byId("reset-tilt").addEventListener("click", () => modelPane.resetAngle());
}

function showAddress() {
  const { layout, place, angle } = parseAddress(location.hash);
  showLayout(layout);
  if (place) view.move(place);
  if (angle) modelPane.angle = angle;
  requestDraw();
}

function updateAddress() {
  const address = formatAddress({
    layout: currentLayout(),
    place: view,
    angle: modelPane.angle,
  });
  history.replaceState(null, "", address);
}

async function loadBuildings() {
  const progress = byId("progress");
  const parts = await loadParts("parts.json", (megabytes) => {
    const total = meta.partsMegabytes;
    progress.textContent = `Loading buildings… ${megabytes.toFixed(1)} of ${total} MB`;
  });
  const index = new PartIndex(parts);
  mapPane.index = index;
  shapeMansards(parts, index);
  await modelPane.build(parts, (share) => {
    progress.textContent = `Building the city… ${Math.round(share * 100)}%`;
  });
  progress.remove();
}

setUpButtons();
setUpLayoutButtons(() => {
  updateAddress();
  requestDraw();
});
showAddress();
addEventListener("hashchange", showAddress); // someone edited the address or pasted a link
view.onMove(onceSettled(updateAddress, ADDRESS_DELAY_MS)); // turning the model counts as a move
colorBy("material");
fillInFacts(meta);
fillInTotals(meta.totals);
tiles.open().catch((error) => {
  byId("description").textContent = `The map image did not load. ${error.message}`;
});
await loadBuildings();
