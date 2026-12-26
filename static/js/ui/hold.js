// A long press in the top left corner: easy for a grown-up who knows it, unlikely
// for a child who taps everywhere.
export const HOLD_MS = 5000;
const CORNER_PX = 96;
const DRIFT_PX = 24;

export function onCornerHold(
  element,
  action,
  {
    setTimer = (callback, ms) => setTimeout(callback, ms),
    clearTimer = (timer) => clearTimeout(timer)
  } = {}
) {
  let timer = null;
  let from = null;
  const stop = () => {
    clearTimer(timer);
    timer = null;
    from = null;
  };
  element.addEventListener('pointerdown', (event) => {
    stop();
    const box = element.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    if (x > CORNER_PX || y > CORNER_PX) return;
    from = { x: event.clientX, y: event.clientY };
    timer = setTimer(() => {
      stop();
      action();
    }, HOLD_MS);
  });
  element.addEventListener('pointermove', (event) => {
    if (!from) return;
    const moved = Math.hypot(event.clientX - from.x, event.clientY - from.y);
    if (moved > DRIFT_PX) stop();
  });
  for (const end of ['pointerup', 'pointercancel', 'pointerleave']) {
    element.addEventListener(end, stop);
  }
  // Touch screens open a menu on a long press.
  element.addEventListener('contextmenu', (event) => from && event.preventDefault());
}
