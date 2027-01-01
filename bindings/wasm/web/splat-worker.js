// A Gaussian splat from the live VIO's keyframes, in a worker of its own (its
// own wasm, bindings/sfm-web's `Live`, and its own GPU device), so that the
// tracker does not wait for it.
//
//   in:  { cmd: "start", camera: { width, height, fx, fy, cx, cy, distortion }, canvas (OffscreenCanvas), maxSize, maxGaussians }
//        { cmd: "keyframe", pose, rgba, trackIds, trackXY, landmarkIds, landmarks }   while filming
//        { cmd: "look", pose }                      where the camera is: the preview is drawn from there
//        { cmd: "finish", canvas, seconds, steps: [min, max], view: { size, ratio } }   refine the path, train afresh
//        { cmd: "open", canvas, ply, view: { size, ratio } }   instead of all that: show a finished splat
//        { cmd: "stop" }                            end the training with what there is
//        { cmd: "more" }                            once trained: train for as long again
//        { cmd: "picture" }                         once trained: the pixels of what is shown
//        { cmd: "camera", pose, focal, size }       once trained: draw from here
//   out: { type: "ready" } | { type: "capture", keyframes, matched, mapped, waiting }
//        { type: "preview", step, gaussians, ms } | { type: "refined", focal, rms, ms }
//        { type: "train", step, total, gaussians, ms, view? } | { type: "done", ply, splat, step, gaussians, ms, view }
//        { type: "opened" } | { type: "picture", width?, height?, rgba? } | { type: "error", message }
import init, { Live, SplatRun } from "./pkg-splat/visloc_sfm_web.js";

// A Rust panic reaches JavaScript as a bare "unreachable"; what it was about
// goes to the console only, which a phone does not show.
let panic = "";
const consoleError = console.error;
console.error = (...args) => {
  const text = String(args[0]);
  if (text.startsWith("panicked at")) panic = text;
  consoleError.apply(console, args);
};

/** What to tell the page about `err`. */
function reason(err) {
  const message = err?.message ?? String(err);
  if (!/unreachable/i.test(message) || !panic) return message;
  const [where, ...what] = panic.split("\n\nStack:")[0].split("\n");
  const at = where.replace(/^panicked at (.*\/)?/, "").replace(/:$/, "");
  return `${what.join(" ").trim().slice(0, 200)} (${at})`;
}

// A panic while the GPU is awaited ends in no promise, only here; the run it
// was in does not come back.
addEventListener("error", (e) => {
  e.preventDefault();
  postMessage({ type: "error", message: reason(e.error ?? e), fatal: true });
});

const ready = init();
ready.then(() => postMessage({ type: "ready" }), (err) => postMessage({ type: "error", message: `the splat trainer did not load: ${err}` }));

const PREVIEW_MIN = { keyframes: 8, mapped: 60 };
let live = null, run = null, previewCanvas = null, previewFailed = false;
let queue = [], look = null, camera = null, finishing = null, stopped = false;
let wanted = false; // more training, asked for while a picture is drawn
let trained = null; // what the finished run's training took
let refineAt = 24, working = false;

const breathe = () => new Promise((resolve) => setTimeout(resolve, 0));

function refine() {
  const t = performance.now();
  try {
    const [focal, rms] = live.refine();
    postMessage({ type: "refined", focal, rms, ms: performance.now() - t });
  } catch (err) {
    // Too little matched yet: the tracker's own path stays.
    console.warn("refine:", err);
  }
  refineAt = Math.ceil(live.keyframes * 1.6);
}

function takeKeyframe() {
  const k = queue.shift();
  const matched = live.add(k.pose, k.rgba, k.trackIds, k.trackXY, k.landmarkIds, k.landmarks);
  postMessage({ type: "capture", keyframes: live.keyframes, matched, mapped: live.mapped, waiting: queue.length });
}

/** While filming: keyframes first, then a little training, a picture now and then. */
async function film() {
  if (working || finishing) return;
  working = true;
  let drawn = 0, posted = 0, batch = 1;
  try {
    while (live && !finishing) {
      if (queue.length) {
        takeKeyframe();
        await breathe();
        continue;
      }
      if (live.keyframes >= refineAt) refine();
      if (!run) {
        if (previewFailed || live.keyframes < PREVIEW_MIN.keyframes || live.mapped < PREVIEW_MIN.mapped) return;
        try {
          run = await live.preview(previewCanvas);
        } catch (err) {
          // Without a preview the keyframes still count.
          previewFailed = true;
          postMessage({ type: "error", message: reason(err) });
          return;
        }
      }
      run.grow(live);
      const t = performance.now();
      const [step, , gaussians] = await run.step(batch);
      const now = performance.now();
      // Short batches: the tracker uses the same GPU.
      batch = Math.max(1, Math.min(8, Math.round((batch * 60) / Math.max(1, now - t))));
      if (look && now - drawn > 150) {
        const v = live.look(look);
        await run.render(v.slice(0, 12), v[12]);
        drawn = performance.now();
      }
      if (now - posted > 300) {
        posted = now;
        postMessage({ type: "preview", step, gaussians, ms: now - t });
      }
      await breathe();
    }
  } catch (err) {
    postMessage({ type: "error", message: reason(err) });
    previewFailed = true;
    run = null;
  } finally {
    working = false;
    if (finishing) finish();
    else if (queue.length) film();
  }
}

async function draw() {
  const scale = Math.max(camera.size[0] / run.width, camera.size[1] / run.height);
  await run.render(camera.pose, camera.focal / scale);
}

/** Keyframe `i` as the page's camera (see `draw`). */
function keyframeView(i) {
  const v = live.keyframe(i);
  return { pose: Array.from(v.slice(0, 12)), focal: v[12] };
}

/** Trains `run`, `total` steps long, for about `seconds` since `t0`, the
 * total fitted to that within `steps` (beyond `from`, where the run is);
 * `look` draws the splat, given how far the training is. */
async function train({ t0, seconds, steps, total, look, from = 0, before = 0 }) {
  let done = from, gaussians = 0, batch = 1, drawn = 0, refit = 0, mark = null;
  while (done < total && !stopped) {
    const t = performance.now();
    [done, total, gaussians] = await run.step(batch);
    const now = performance.now();
    batch = Math.max(1, Math.min(50, Math.round((batch * 250) / Math.max(1, now - t))));
    // The run's length is fitted to `seconds`: once the shaders are
    // compiled and 1.5 s measured, then at each quarter.
    mark ??= { t: now, step: done };
    if (done > mark.step && done - from >= refit * (total - from) && (refit > 0 || now - mark.t > 1500)) {
      const each = (now - mark.t) / (done - mark.step);
      const left = Math.max(0, seconds * 1000 - (now - t0)) / each;
      total = Math.round(Math.max(from + steps[0], done, Math.min(from + steps[1], done + left)));
      run.set_total(total);
      refit += 0.25;
      mark = { t: now, step: done };
    }
    if (now - drawn > 400) {
      await look((done - from) / (total - from));
      drawn = performance.now();
    }
    postMessage({ type: "train", step: done, total, gaussians, ms: before + performance.now() - t0 });
  }
  return { done, gaussians };
}

/** Pauses the run, trained for `ms` more: its files, and the full picture. */
async function deliver({ done, gaussians }, ms, view) {
  const { size, ratio } = trained.view;
  const [ply, splat] = await run.pause(Math.round(size[0] * ratio), Math.round(size[1] * ratio));
  trained.ms += ms;
  trained.step = done;
  postMessage({ type: "done", ply: ply.buffer, splat: splat.buffer, step: done, gaussians, ms: trained.ms, view }, [ply.buffer, splat.buffer]);
}

/** Trains the finished splat for as long again, seen from the page's camera. */
async function more() {
  working = true;
  wanted = stopped = false;
  try {
    if (!run) throw new Error("the GPU is gone: the splat stays as it is");
    const t0 = performance.now();
    const { seconds, steps, step: from, ms: before } = trained;
    // As long as before, until the speed is measured again.
    const total = from + Math.max(steps[0], Math.min(steps[1], Math.round((from * seconds * 1000) / Math.max(1, before))));
    run.set_total(total);
    run.resume();
    await deliver(await train({ t0, seconds, steps, total, from, before, look: draw }), performance.now() - t0);
  } catch (err) {
    run = null;
    postMessage({ type: "error", message: reason(err) });
  } finally {
    working = false;
  }
  await view3d();
}

async function finish() {
  if (working) return;
  working = true;
  const { canvas, seconds, steps, view } = finishing;
  try {
    const t0 = performance.now();
    while (queue.length) takeKeyframe();
    if (live.keyframes < 3) throw new Error("too few keyframes: film a little longer, moving around");
    refine();
    run?.free();
    run = null;
    let total = steps[1];
    run = await live.train(canvas, total);
    // Watch it from keyframes along the way; the page gets the last one's.
    const n = live.keyframes;
    const middle = keyframeView(Math.floor(n / 2));
    const { width, height } = run;
    postMessage({ type: "train", step: 0, total, gaussians: 0, ms: performance.now() - t0, view: { ...middle, width, height } });
    const step = await train({ t0, seconds, steps, total, look: (part) => {
      const v = keyframeView(Math.min(n - 1, Math.floor(n * part)));
      return run.render(v.pose, v.focal);
    } });
    trained = { seconds, steps, view, ms: 0, step: 0 };
    await deliver(step, performance.now() - t0, { ...middle, width, height });
    live.free();
    live = null;
  } catch (err) {
    run = null;
    postMessage({ type: "error", message: reason(err), fatal: true });
  } finally {
    working = false;
  }
  await view3d();
}

/** Shows a finished splat from its PLY. */
async function open({ canvas, ply, view: { size, ratio } }) {
  working = true;
  try {
    run = await SplatRun.open(canvas, new Uint8Array(ply), Math.round(size[0] * ratio), Math.round(size[1] * ratio));
    postMessage({ type: "opened" });
  } catch (err) {
    postMessage({ type: "error", message: reason(err), fatal: true });
  } finally {
    working = false;
  }
  await view3d();
}

/** The finished splat as the page's camera sees it, for the result card. */
async function picture() {
  while (working) await breathe();
  if (!run || !camera) return postMessage({ type: "picture" });
  working = true;
  try {
    await draw();
    const rgba = await run.picture();
    postMessage({ type: "picture", width: run.width, height: run.height, rgba }, [rgba.buffer]);
  } catch (err) {
    console.error(err);
    postMessage({ type: "picture" });
  } finally {
    working = false;
  }
  await view3d();
}

/** Once trained: a picture per camera change, the last one wins. */
async function view3d() {
  if (working || live || !run || !camera) return;
  working = true;
  try {
    for (let drawn = null; drawn !== camera && !wanted;) {
      drawn = camera;
      await draw();
    }
  } catch (err) {
    console.error(err); // a lost device does not come back: the last picture stays
    run = null;
  } finally {
    working = false;
  }
  if (wanted) more();
}

onmessage = async ({ data: m }) => {
  await ready;
  try {
    if (m.cmd === "start") {
      const c = m.camera;
      live = new Live(c.width, c.height, [c.fx, c.fy, c.cx, c.cy, ...c.distortion], m.maxSize, m.maxGaussians);
      previewCanvas = m.canvas;
    } else if (m.cmd === "keyframe") {
      if (!live || finishing) return;
      queue.push(m);
      film();
    } else if (m.cmd === "look") {
      look = m.pose;
    } else if (m.cmd === "finish") {
      if (!live || finishing) return;
      finishing = m;
      finish();
    } else if (m.cmd === "more") {
      wanted = true;
      if (!working) more();
    } else if (m.cmd === "open") {
      open(m);
    } else if (m.cmd === "picture") {
      picture();
    } else if (m.cmd === "stop") {
      stopped = true;
    } else if (m.cmd === "camera") {
      camera = m;
      view3d();
    }
  } catch (err) {
    postMessage({ type: "error", message: reason(err), fatal: m.cmd === "start" });
  }
};
