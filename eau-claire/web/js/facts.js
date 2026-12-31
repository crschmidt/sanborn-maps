// The numbers in the text below the panes.

import { MATERIALS } from "./palette.js";

const format = (number) => number.toLocaleString("en-US");
const toThousands = (number) => format(Math.round(number / 1000) * 1000);

export function colorSwatch(color) {
  const swatch = document.createElement("i");
  swatch.className = "swatch";
  swatch.style.background = color;
  return swatch;
}

// Fill in elements such as <span data-fact="parts"> from meta.json.
export function fillInFacts(meta) {
  for (const element of document.querySelectorAll("[data-fact]")) {
    element.textContent = format(meta[element.dataset.fact]);
  }
}

export function fillInTotals(totals) {
  const body = document.querySelector("#totals tbody");
  const everything = totals.at(-1);
  for (const total of totals) {
    const row = body.insertRow();
    const material = MATERIALS.find(({ id }) => id === total.material);
    const name = row.insertCell();
    if (material) name.append(colorSwatch(material.color));
    name.append(total.name);

    const share = total.floor / everything.floor;
    const percent = (share * 100).toFixed(share < 0.1 ? 1 : 0);
    row.insertCell().textContent = format(total.parts);
    row.insertCell().textContent = toThousands(total.ground);
    row.insertCell().textContent = toThousands(total.floor);
    row.insertCell().textContent = `${percent}%`;
    if (total === everything) row.className = "sum";
  }
}
