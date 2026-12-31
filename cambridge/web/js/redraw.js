// Ways to do something less often than it is asked for.

// Draw at most once per screen refresh, however often a redraw is asked for.
export function oncePerFrame(draw) {
  let isWaiting = false;
  return () => {
    if (isWaiting) return;
    isWaiting = true;
    requestAnimationFrame(() => {
      isWaiting = false;
      draw();
    });
  };
}

// Wait until nobody has asked for this many milliseconds, then do it once.
export function onceSettled(action, delay) {
  let timer;
  return () => {
    clearTimeout(timer);
    timer = setTimeout(action, delay);
  };
}
