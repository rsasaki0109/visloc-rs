// Owns the planner (pkg, this crate's wasm).
//
// Messages in:  start { rig }, frame { t, camera, trackIds, trackXY, resets },
//               depth { t, width, map }, finish.
// Messages out: plan { yaw, floor, ceiling, rooms: [{ area, outline, unseen }],
//               doors: [[x0, y0, x1, y1]], final, ms },
//               agreement { value } (0 to 1, some time after the final plan),
//               error { message }.
import init, { Planner } from "./pkg/visloc_plan_web.js";

const loaded = init();
let planner = null, width = 0, resets = 0, newest = -1;
let walks = 0;
let waiting = null; // a map whose frame the VIO has not finished

function send(started, final) {
  const [yaw, floor, ceiling] = planner.frame();
  const flat = planner.rooms(), d = planner.doors(), rooms = [], doors = [];
  for (let i = 0; i < flat.length; ) {
    const area = flat[i], n = flat[i + 1], outline = [];
    for (let k = 0; k < n; k++) outline.push([flat[i + 2 + 2 * k], flat[i + 3 + 2 * k]]);
    rooms.push({ area, outline, unseen: [] });
    i += 2 + 2 * n;
  }
  const u = planner.unseen();
  for (let i = 0; i < u.length; i += 5) rooms[u[i]].unseen.push([...u.subarray(i + 1, i + 5)]);
  for (let i = 0; i < d.length; i += 4) doors.push([...d.subarray(i, i + 4)]);
  postMessage({ type: "plan", yaw, floor, ceiling, rooms, doors, final, ms: performance.now() - started });
}

function depth(m) {
  const started = performance.now();
  planner.addDepth(m.t, width, m.width, m.map);
  send(started, false);
}

/** How much of the plan slightly other settings find too. Between them, a new
 * walk can start. */
async function agreement() {
  const walk = walks, n = Planner.trials();
  let sum = 0;
  for (let i = 0; i < n; i++) {
    await new Promise((next) => setTimeout(next));
    if (walk !== walks) return;
    sum += planner.trial(i, 3);
  }
  postMessage({ type: "agreement", value: sum / n });
}

onmessage = async ({ data: m }) => {
  try {
    await loaded;
    if (m.type === "start") {
      walks++;
      planner?.free();
      const { fx, fy, cx, cy } = m.rig;
      planner = new Planner(fx, fy, cx, cy);
      width = m.rig.width;
      resets = 0;
      newest = -1;
      waiting = null;
    } else if (m.type === "frame") {
      if (m.resets !== resets) planner.restartTracks();
      resets = m.resets;
      if (m.camera) planner.addFrame(m.t, m.camera, m.trackIds, m.trackXY);
      newest = m.t;
      if (waiting && waiting.t <= newest) {
        const map = waiting;
        waiting = null;
        depth(map);
      }
    } else if (m.type === "depth") {
      if (m.t <= newest) depth(m);
      else waiting = m;
    } else if (m.type === "finish" && planner) {
      const started = performance.now();
      planner.refine(3);
      send(started, true);
      if (planner.rooms().length) await agreement();
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err?.message ?? err) });
  }
};
