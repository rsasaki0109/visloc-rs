// Which of the boxes in a picture are on the map already: what to say while
// somebody films a room, and what a walk without a map lacked.
import { quatMatrix } from "./phone.js";

/** Share of a picture's things above which there is no more to film there. */
export const DONE = 0.7;
/** Metres one has to move before things get a place. */
export const MOVED = 0.4;
const FAR = 4.5; // m

/** Where the camera `pose` ([qw, qx, qy, qz, x, y, z]) of `rig` sees a thing:
 * [x0, y0, x1, y1] in pixels, or null. */
export function frameOf(o, pose, rig) {
  const r = quatMatrix(pose), d = o.at.map((v, i) => v - pose[4 + i]);
  const [x, y, z] = [0, 1, 2].map((k) => r[0][k] * d[0] + r[1][k] * d[1] + r[2][k] * d[2]);
  if (z < 0.15 || z > FAR) return null;
  const [cx, cy, w, h] = [(rig.fx * x) / z + rig.cx, (rig.fy * y) / z + rig.cy, (rig.fx * o.w) / z / 2, (rig.fy * o.h) / z / 2];
  return [cx - w, cy - h, cx + w, cy + h];
}

/** For each of `boxes` ([class, score, x0, y0, x1, y1]) the thing it shows, or
 * null; boxes cut by the picture's edge are left out: [{ box, thing }]. */
export function matches(boxes, things, pose, rig) {
  const frames = things.map((o) => frameOf(o, pose, rig)), out = [];
  for (const box of boxes) {
    const [, , x0, y0, x1, y1] = box;
    if (x0 < 4 || y0 < 4 || x1 > rig.width - 4 || y1 > rig.height - 4) continue;
    const size = Math.max(x1 - x0, y1 - y0);
    let best = null, least = 0.45;
    frames.forEach((f, i) => {
      if (!f) return;
      const ratio = Math.max(f[2] - f[0], f[3] - f[1]) / size;
      if (ratio < 0.5 || ratio > 2) return;
      const off = Math.hypot(f[0] + f[2] - x0 - x1, f[1] + f[3] - y0 - y1) / 2 / size;
      if (off < least) [best, least] = [things[i], off];
    });
    out.push({ box, thing: best });
  }
  return out;
}

/** The key of the text to show while filming: `looks` pictures were searched,
 * `boxes` whole things are in the last one, a `share` of them on the map, and
 * others `cut` by its edge. */
export const hint = ({ looks, boxes, cut, share }) => (!looks ? "first" : !boxes ? (cut ? "near" : "none") : share >= DONE ? "partDone" : "walk");

/** The widest distance between places [x, y, z], on the floor. */
export function spread(path) {
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [x, y] of path) [x0, x1, y0, y1] = [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y)];
  return path.length ? Math.hypot(x1 - x0, y1 - y0) : 0;
}
