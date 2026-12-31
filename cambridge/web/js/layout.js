// Which panes to show, and hiding the buttons for screenshots.

const HINT_MS = 2200;
const DOUBLE_TAP_MS = 400;
const DOUBLE_TAP_PX = 30;

// A layout is "both", "model" or "map".
export function showLayout(layout) {
  document.body.classList.remove("buttons-hidden");
  document.body.dataset.layout = layout;
  for (const button of layoutButtons()) {
    button.setAttribute("aria-pressed", button.dataset.layout === layout);
  }
  scrollTo(0, 0);
}

export function currentLayout() {
  return document.body.dataset.layout;
}

// `onChoose` runs after someone picks a layout.
export function setUpLayoutButtons(onChoose) {
  for (const button of layoutButtons()) {
    button.addEventListener("click", () => {
      showLayout(button.dataset.layout);
      onChoose();
    });
  }
  setUpHiding();
}

function layoutButtons() {
  return document.querySelectorAll("button[data-layout]");
}

function setUpHiding() {
  const hint = document.getElementById("hint");
  let hiddenAt = 0;

  document.getElementById("hide-buttons").addEventListener("click", () => {
    document.body.classList.add("buttons-hidden");
    hiddenAt = performance.now();
    scrollTo(0, 0);
    hint.textContent = "Tap twice or press Esc to bring the buttons back";
    hint.classList.add("visible");
    setTimeout(() => hint.classList.remove("visible"), HINT_MS);
  });

  const bringBack = () => document.body.classList.remove("buttons-hidden");
  addEventListener("keydown", (event) => {
    if (event.key === "Escape") bringBack();
  });
  onDoubleTap(document.getElementById("panes"), (firstTapAt) => {
    if (firstTapAt > hiddenAt + 100) bringBack(); // the tap on "Hide buttons" doesn't count
  });
}

// The browser's own double-click event never comes on phones, because the 3D controls cancel it.
function onDoubleTap(element, callback) {
  let last = null;
  const listener = (event) => {
    const tap = { at: performance.now(), x: event.clientX, y: event.clientY };
    const isSecond =
      last &&
      tap.at - last.at < DOUBLE_TAP_MS &&
      Math.hypot(tap.x - last.x, tap.y - last.y) < DOUBLE_TAP_PX;
    if (isSecond) callback(last.at);
    last = isSecond ? null : tap;
  };
  element.addEventListener("pointerdown", listener, { capture: true });
}
