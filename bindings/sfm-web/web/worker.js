// The SfM run, off the page's thread: the wasm Session (pkg/, built by
// ../build.sh) stepped through features, matching and the mapper, with a
// message after each step. The browser decodes and shrinks each photo
// (applying its EXIF orientation); SIFT and matching run on WebGPU when the
// browser has it (and `cpu` is not set), else on the CPU. Without a given
// focal length, the photos' EXIF 35 mm equivalent gives the mapper's start.
//   in:  { photos: [{ name, bytes: ArrayBuffer }], maxSize, maxKeypoints, focal, window, exhaustiveMax, cpu,
//          mm35 (a 35 mm equivalent to start from when no photo has one, e.g. a video's frames),
//          keyframes (frames in time order, as a video's: match each with the next `window` and
//          every pair of each `keyframes`-th frame, not all pairs) }
//   out: { type: "backend", gpu (adapter label, or null), reason } | { type: "photo", i, name, keypoints, ms }
//        | { type: "focal", px, from ("given" | "exif" | "hint" | "prior"), mm35 }
//        | { type: "match", done, total, verified, ms } | { type: "mapping", verified }
//        | { type: "model", model (JSON), colmap: [cameras, images, points3D], size: [w, h],
//            orientations, ms, total_ms } | { type: "error", message }
// After a model, { cmd: "dense", maxSize, sources } runs the dense step on the same session
// (PatchMatch MVS on WebGPU, else on the CPU, then fusion):
//   out: { type: "dense-log", line } | { type: "dense", positions: Float32Array, colours: Uint8Array,
//          ply: ArrayBuffer, ms } | { type: "error", message }
// After that, { cmd: "rasters", maxSize, orthoScale } makes a DEM and an orthophoto of the dense points,
// georeferenced (UTM) when enough photos have GPS fixes:
//   out: { type: "rasters", asc (ESRI ASCII grid), meta (JSON text), relief (PNG ArrayBuffer),
//          ortho (PNG ArrayBuffer), demTif, orthoTif (GeoTIFF ArrayBuffers), lines, ms } | { type: "error", message }
// After a model, { cmd: "splat", canvas (OffscreenCanvas), maxSize, maxGaussians, seconds, steps: [min, max], fixed }
// trains a Gaussian splat on WebGPU, drawing it into the canvas as it goes; the run's length is fitted to `seconds`
// on this device (or is `fixed` steps). Meanwhile, and after, { cmd: "splat-camera", pose, focal, size } moves the
// view, and { cmd: "splat-stop" } ends the training with what there is:
// { cmd: "splat-picture" } gives the pixels of what is shown, once trained.
//   out: { type: "splat-picture", width?, height?, rgba? } | { type: "splat-start", size: [w, h] } | { type: "splat-step", step, total, gaussians, loss, ms }
//        | { type: "splat", ply, splat (ArrayBuffers), step, gaussians, ms } | { type: "error", message }
import init, { Session, photo_exif, focal_px_from_35mm } from "./pkg/visloc_sfm_web.js";

const ready = init();

// Pairs per GPU dispatch: a dispatch must end well inside the OS's GPU
// watchdog (Windows resets the GPU after 2 s), on integrated GPUs too.
const GPU_BATCH = 16;

// The photo's RGBA pixels, its long side shrunk to at most `maxSize`, and
// its own (upright) size.
async function pixels(bytes, maxSize) {
  const bitmap = await createImageBitmap(new Blob([bytes]));
  const s = Math.min(1, maxSize / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * s));
  const height = Math.max(1, Math.round(bitmap.height * s));
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  const full = [bitmap.width, bitmap.height];
  bitmap.close();
  return { width, height, full, rgba: ctx.getImageData(0, 0, width, height).data };
}

// What the browser tells about the adapter (vendor and architecture).
async function adapterLabel() {
  const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  return a ? [a.info.vendor, a.info.architecture].filter(Boolean).join(" ") : "";
}

const median = (v) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];

// The last run's session, kept for the dense step.
let session = null;

async function dense({ maxSize, sources }) {
  if (!session) throw new Error("no model yet");
  const t0 = performance.now();
  // the stages' own timings read 0 in wasm (no clock there): the time
  // since the start instead
  const onLog = (line) => postMessage({ type: "dense-log", line: `${line.replace(/ 0\.0 s$/, "")} (${((performance.now() - t0) / 1000).toFixed(1)} s)` });
  const [positions, colours] = await session.densify(maxSize, sources, onLog);
  const ply = session.dense_ply().buffer;
  postMessage({ type: "dense", positions, colours, ply, ms: performance.now() - t0 }, [positions.buffer, colours.buffer, ply]);
}

function rasters({ maxSize, orthoScale }) {
  if (!session) throw new Error("no model yet");
  const t0 = performance.now();
  const lines = [];
  const [asc, meta, relief, ortho, demTif, orthoTif] = session.rasters(maxSize, orthoScale, (line) => lines.push(line));
  postMessage({ type: "rasters", asc, meta, relief: relief.buffer, ortho: ortho.buffer, demTif: demTif.buffer, orthoTif: orthoTif.buffer, lines, ms: performance.now() - t0 },
    [relief.buffer, ortho.buffer, demTif.buffer, orthoTif.buffer]);
}

// The splat (a SplatRun), where the page looks from, and whether to stop.
let splat = null, view = null, stopSplat = false, drawing = false, training = false;

// Draw the splat from the page's camera: `view.focal` is for a canvas shown
// `view.size` large on the page, filling it (object-fit: cover).
async function drawSplat() {
  const { pose, focal, size } = view;
  const scale = Math.max(size[0] / splat.width, size[1] / splat.height);
  await splat.render(pose, focal / scale);
}

// Once trained: a frame per camera change, the last one wins.
async function redraw() {
  if (drawing || training || !splat) return;
  drawing = true;
  try {
    for (let drawn = null; drawn !== view;) {
      drawn = view;
      await drawSplat();
    }
  } catch (err) {
    // A lost device does not come back: leave the last frame up.
    console.error(err);
    splat = null;
  } finally {
    drawing = false;
  }
}

// The finished splat as the page's camera sees it, for the result card.
async function picture() {
  while (drawing || training) await new Promise((resolve) => setTimeout(resolve, 0));
  if (!splat) return postMessage({ type: "splat-picture" });
  drawing = true;
  try {
    await drawSplat();
    const rgba = await splat.picture();
    postMessage({ type: "splat-picture", width: splat.width, height: splat.height, rgba }, [rgba.buffer]);
  } catch (err) {
    console.error(err);
    postMessage({ type: "splat-picture" });
  } finally {
    drawing = false;
  }
  await redraw();
}

async function trainSplat({ canvas, maxSize, maxGaussians, seconds, steps, fixed, camera, pixels }) {
  if (!session) throw new Error("no model yet");
  if (!self.navigator.gpu) throw new Error("the splat needs WebGPU: a current Chrome, Edge or Safari (26 or later)");
  view = camera;
  stopSplat = false;
  training = true;
  try {
    const t0 = performance.now();
    splat = null;
    splat = await session.splat_start(canvas, maxSize, fixed || steps[1], maxGaussians);
    postMessage({ type: "splat-start", size: [splat.width, splat.height] });
    let done = 0, total = fixed || steps[1], gaussians = 0, batch = 1, drawn = 0;
    // The first steps compile the shaders: they do not count for the speed.
    // The length is fitted 1.5 s after that, and again at each quarter of the
    // run, as steps get slower while the splat grows.
    let refit = 0, mark = { t: 0, step: 0 };
    while (done < total && !stopSplat) {
      const t = performance.now();
      let loss;
      [done, total, gaussians, loss] = await splat.step(batch);
      const now = performance.now();
      // batches of about a quarter of a second
      batch = Math.max(1, Math.min(50, Math.round((batch * 250) / Math.max(1, now - t))));
      if (!mark.t) mark = { t: now, step: done };
      if (!fixed && done > mark.step && done >= refit * total && (refit > 0 || now - mark.t > 1500)) {
        const each = (now - mark.t) / (done - mark.step);
        const left = Math.max(0, seconds * 1000 - (now - t0)) / each;
        total = Math.round(Math.max(steps[0], done, Math.min(steps[1], done + left)));
        splat.set_total(total);
        refit += 0.25;
        mark = { t: now, step: done };
      }
      if (now - drawn > 400) {
        await drawSplat();
        drawn = performance.now();
      }
      postMessage({ type: "splat-step", step: done, total, gaussians, loss, ms: performance.now() - t0 });
    }
    const [w, h] = view.size;
    const s = Math.min(pixels.ratio, Math.sqrt(pixels.max / (w * h)));
    const [ply, small] = await splat.finish(Math.round(w * s), Math.round(h * s));
    postMessage({ type: "splat", ply: ply.buffer, splat: small.buffer, step: done, gaussians, ms: performance.now() - t0 },
      [ply.buffer, small.buffer]);
  } finally {
    training = false;
  }
  await redraw();
}

onmessage = async (e) => {
  await ready;
  if (e.data.cmd === "splat-camera") {
    view = e.data;
    redraw();
    return;
  }
  if (e.data.cmd === "splat-stop") {
    stopSplat = true;
    return;
  }
  if (e.data.cmd === "splat-picture") return void picture();
  if (["dense", "rasters", "splat"].includes(e.data.cmd)) {
    try {
      if (e.data.cmd === "dense") await dense(e.data);
      else if (e.data.cmd === "splat") await trainSplat(e.data);
      else rasters(e.data);
    } catch (err) {
      postMessage({ type: "error", message: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  const { photos, maxSize, maxKeypoints, focal, window, exhaustiveMax, cpu, mm35: mm35Hint, keyframes } = e.data;
  session?.free();
  session = new Session(maxKeypoints, focal);
  const t0 = performance.now();
  try {
    let gpu = null, reason = cpu ? "CPU chosen" : "";
    if (!cpu && self.navigator.gpu) {
      try {
        const name = await session.init_gpu();
        gpu = name || (await adapterLabel()) || "an adapter";
      } catch (err) {
        reason = String(err);
      }
    } else if (!cpu) {
      reason = "this browser has no WebGPU";
    }
    postMessage({ type: "backend", gpu, reason });
    const mm35 = [], orientations = [];
    let size = null, fullSize = null;
    for (let i = 0; i < photos.length; i++) {
      const [f35, orientation, ...fix] = photo_exif(new Uint8Array(photos[i].bytes));
      if (fix.length === 3) session.set_fix(i, ...fix);
      if (f35 > 0) mm35.push(f35);
      orientations.push(orientation);
      let image;
      try {
        image = await pixels(photos[i].bytes, maxSize);
      } catch {
        throw new Error(`${photos[i].name}: this browser cannot decode it`);
      }
      size ??= [image.width, image.height];
      // the export goes at the photos' own size when they all share it
      fullSize = i === 0 || (fullSize && fullSize[0] === image.full[0] && fullSize[1] === image.full[1]) ? image.full : null;
      const keypoints = await session.add_photo(photos[i].name, image.width, image.height, image.rgba);
      postMessage({ type: "photo", i, name: photos[i].name, keypoints, ms: performance.now() - t0 });
    }
    // the mapper's starting focal length: given, the EXIF's (median), the
    // caller's 35 mm equivalent, or 1.2 x the long side
    let start = { px: focal, from: "given", mm35: 0 };
    if (!(focal > 0)) {
      if (mm35.length) {
        const f = median(mm35);
        start = { px: focal_px_from_35mm(f, size[0], size[1]), from: "exif", mm35: f };
        session.set_focal(start.px);
      } else if (mm35Hint > 0) {
        start = { px: focal_px_from_35mm(mm35Hint, size[0], size[1]), from: "hint", mm35: mm35Hint };
        session.set_focal(start.px);
      } else {
        start = { px: 1.2 * Math.max(...size), from: "prior", mm35: 0 };
      }
    }
    postMessage({ type: "focal", ...start });
    const total = keyframes > 0 ? session.plan_sequential(window, keyframes) : session.plan_pairs(window, exhaustiveMax);
    const tm = performance.now();
    // the CPU reports more often
    const batch = gpu !== null ? GPU_BATCH : 4;
    let left = total;
    while (left > 0) {
      left = await session.match_some(batch);
      postMessage({ type: "match", done: total - left, total, verified: session.verified_pairs(), ms: performance.now() - tm });
    }
    postMessage({ type: "mapping", verified: session.verified_pairs() });
    const tr = performance.now();
    const model = session.reconstruct();
    const ms = performance.now() - tr;
    const out = fullSize ?? size;
    const colmap = session.colmap(out[0], out[1]);
    postMessage({ type: "model", model, colmap, size: out, orientations, ms, total_ms: performance.now() - t0 });
  } catch (err) {
    postMessage({ type: "error", message: err instanceof Error ? err.message : String(err) });
    session.free();
    session = null;
  }
};
