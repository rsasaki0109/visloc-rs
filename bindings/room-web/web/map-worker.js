// Owns the room mapper (pkg, this crate's wasm).
//
// Messages in:  start { rig, classes }, frame { t, camera, trackIds,
//               trackXY, resets }, boxes { t, boxes } (pixels of the
//               tracked frame).
// Messages out: ready, map { view, taken, things, ms }: the map
//               after the detection of frame `view`, or with `taken` false
//               if that frame had no pose; error { message }.
import init, { Mapper } from "./pkg/visloc_room_web.js";

const loaded = init().then(() => postMessage({ type: "ready" }));
let mapper = null;
let resets = 0;
let newest = -1;
let waiting = null; // boxes whose frame the VIO has not finished

function detect({ t, boxes }) {
  const started = performance.now();
  const taken = mapper.addDetection(t, boxes);
  postMessage({ type: "map", view: t, taken, things: mapper.things(), ms: performance.now() - started });
}

onmessage = async ({ data: m }) => {
  try {
    await loaded;
    if (m.type === "start") {
      mapper?.free();
      const { fx, fy, cx, cy, width, height } = m.rig;
      mapper = new Mapper(Float64Array.of(fx, fy, cx, cy, width, height), m.classes);
      resets = 0;
      newest = -1;
      waiting = null;
    } else if (m.type === "frame") {
      if (m.resets !== resets) mapper.restartTracks();
      resets = m.resets;
      if (m.camera) mapper.addFrame(m.t, m.camera, m.trackIds, m.trackXY);
      newest = m.t;
      if (waiting && waiting.t <= newest) {
        const boxes = waiting;
        waiting = null;
        detect(boxes);
      }
    } else if (m.type === "boxes") {
      if (m.t <= newest) detect(m);
      else waiting = m;
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err?.message ?? err) });
  }
};
