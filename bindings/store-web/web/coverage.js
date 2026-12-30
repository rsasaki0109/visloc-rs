// How much of what the phone sees is on the map already: what to say while
// somebody films shelves, and what a walk without a map lacked.
import { quatMatrix } from "./phone.js";

/** Share of the products in a picture above which its shelf is done. */
export const DONE = 0.8;
/** Metres one has to walk along a shelf before its products get a place. */
export const MOVED = 0.5;
const FAR = 5, WIDER = 0.15; // m; of a box, on every side

/** How many of a picture's `boxes` (x0, y0, x1, y1 each, pixels of `rig`)
 * show a product of the map: { on, of }. `camera` is the picture's pose, and
 * `products` have their `middle` and the direction of their shelf, `along`,
 * in the same world. */
export function covered(boxes, products, camera, rig) {
  const r = quatMatrix(camera), at = [];
  for (const { middle, along } of products) {
    const d = middle.map((v, i) => v - camera[4 + i]), range = Math.hypot(...d);
    if (range > FAR || d[1] * along[0] <= d[0] * along[1]) continue; // far, or from behind
    const [x, y, z] = [0, 1, 2].map((k) => r[0][k] * d[0] + r[1][k] * d[1] + r[2][k] * d[2]);
    if (z > 0.1) at.push([(rig.fx * x) / z + rig.cx, (rig.fy * y) / z + rig.cy]);
  }
  let on = 0;
  for (let i = 0; i < boxes.length; i += 4) {
    const [x0, y0, x1, y1] = boxes.subarray(i, i + 4), w = WIDER * (x1 - x0), h = WIDER * (y1 - y0);
    if (at.some(([x, y]) => x > x0 - w && x < x1 + w && y > y0 - h && y < y1 + h)) on++;
  }
  return { on, of: boxes.length / 4 };
}

/** The key of the text to show while filming: `looks` pictures were searched,
 * `boxes` products are in the last one, a `share` of them on the map. */
export const hint = ({ looks, boxes, share }) => (!looks ? "first" : !boxes ? "none" : share >= DONE ? "shelfDone" : "walk");

/** The widest distance between places [x, y, z], on the floor. */
export function spread(path) {
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [x, y] of path) [x0, x1, y0, y1] = [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y)];
  return path.length ? Math.hypot(x1 - x0, y1 - y0) : 0;
}
