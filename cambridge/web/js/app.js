// Starts the page and connects its pieces.
//
// Both panes show the same place, which `view` keeps. The app loads the small meta.json first,
// so that the map appears while the building parts are still loading.

import { colorSwatch, fillInFacts, fillInTotals } from "./facts.js";
import { setUpLayout } from "./layout.js";
import { MapPane } from "./map-pane.js";
import { ModelPane } from "./model-pane.js";
import { COLOR_SCHEMES } from "./palette.js";
import { describePart, loadParts, PartIndex } from "./parts.js";
import { MapTiles } from "./tiles.js";
import { View } from "./view.js";

const HELP =
  "Click a building part in either pane. Drag to move, scroll to zoom, right-drag to turn the model.";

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
  const entries = COLOR_SCHEMES[schemeName].classes.map(({ shortName, color }) => {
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

async function loadBuildings() {
  const progress = byId("progress");
  const parts = await loadParts("parts.json", (megabytes) => {
    const total = meta.partsMegabytes;
    progress.textContent = `Loading buildings… ${megabytes.toFixed(1)} of ${total} MB`;
  });
  mapPane.index = new PartIndex(parts);
  await modelPane.build(parts, (share) => {
    progress.textContent = `Building the city… ${Math.round(share * 100)}%`;
  });
  progress.remove();
}

setUpButtons();
setUpLayout(requestDraw);
colorBy("material");
fillInFacts(meta);
fillInTotals(meta.totals);
tiles.open().catch((error) => {
  byId("description").textContent = `The map image did not load. ${error.message}`;
});
await loadBuildings();
