// The page: photos (the samples in samples/samples.json, or the visitor's
// own) to worker.js, its progress on the bars, and the model in 3D (three.js,
// the browser VIO's bundle in vendor/): the points in their colours and each
// registered photo's camera.
import * as THREE from "three";
import { OrbitControls } from "three";
import { describeDevice, duration, showCard } from "./vendor/result-card.js";

const $ = (id) => document.getElementById(id);
// `?cpu` keeps SIFT and matching off the GPU (to compare)
const SETTINGS = { maxSize: 800, maxKeypoints: 2000, window: 8, exhaustiveMax: 40,
  cpu: new URLSearchParams(location.search).has("cpu") };
// the dense step: PatchMatch on images of this long side (`?dense=480` to
// change it), with this many source views each
const DENSE = { maxSize: Number(new URLSearchParams(location.search).get("dense")) || 640, sources: 6 };
// the Gaussian splat: photos at this long side (`?splat=640` to change it),
// at most this many gaussians, and as many steps as fit in `seconds` on this
// device, within `steps` (`?splat-seconds=`; `?splat-steps=600` for exactly
// that many steps)
const query = new URLSearchParams(location.search);
const SPLAT = { maxSize: Number(query.get("splat")) || 480, maxGaussians: Number(query.get("splat-max")) || 60000,
  seconds: Number(query.get("splat-seconds")) || 60, steps: [400, 3000], fixed: Number(query.get("splat-steps")) || 0, pixels: { ratio: Math.min(2, devicePixelRatio || 1), max: 1e6 } };
// the DEM and orthophoto: at most this many DEM cells on a side, orthophoto
// pixels per cell along each side
const RASTERS = { maxSize: 1024, orthoScale: 2 };

// ---------------------------------------------------------------- 3D view
const canvas = $("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.setClearColor(0x0e1116);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 1000);
camera.position.set(4, 3, 4);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
let spin = true;
canvas.addEventListener("pointerdown", () => { spin = false; });
canvas.addEventListener("wheel", () => { spin = false; }, { passive: true });
// touch screens: one finger orbits, two pan and zoom
if (matchMedia("(pointer: coarse)").matches) $("hint").textContent = "one finger to orbit · two to pan and zoom";
let content = new THREE.Group();
scene.add(content);
// the sparse points and the dense ones, once there are
let sparsePoints = null;
let densePoints = null;
let extent = 1;

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * renderer.getPixelRatio()) || canvas.height !== Math.round(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  }
}
let last = performance.now();
renderer.setAnimationLoop((now) => {
  resize();
  if (spin && content.children.length) {
    // turn about the scene's up through the target
    const dt = Math.min(0.1, (now - last) / 1000);
    const offset = camera.position.clone().sub(controls.target);
    offset.applyAxisAngle(camera.up, dt * 0.25);
    camera.position.copy(controls.target).add(offset);
  }
  last = now;
  controls.update();
  if (splatCanvas) sendCamera();
  else renderer.render(scene, camera);
});

// The splat's canvas, over the 3D view while there is one; the orbit
// controls stay on the view below it, and the worker draws from `camera`.
let splatCanvas = null, sentCamera = "";

// three.js's camera (y up, looking along -z) as the splat renderer's (y down,
// looking along z): the rows of [R | t], and the focal length on the page.
function splatCamera() {
  camera.updateMatrixWorld();
  const m = camera.matrixWorldInverse.elements;
  const row = (r, s) => [0, 1, 2, 3].map((c) => s * m[4 * c + r]);
  const size = [Math.max(1, canvas.clientWidth), Math.max(1, canvas.clientHeight)];
  return { pose: [...row(0, 1), ...row(1, -1), ...row(2, -1)], size,
    focal: size[1] / 2 / Math.tan((camera.fov * Math.PI) / 360) };
}
function sendCamera() {
  const c = splatCamera();
  const key = JSON.stringify(c);
  if (key === sentCamera) return;
  sentCamera = key;
  worker.postMessage({ cmd: "splat-camera", ...c });
}
// Look from the photo taken nearest the middle of them all: a splat is at its
// best where the photos were, and falls apart far from them.
function viewFromPhoto() {
  const centres = model.cameras.map((c) => new THREE.Vector3(...c.centre));
  const mid = centres.reduce((a, c) => a.add(c), new THREE.Vector3()).divideScalar(centres.length);
  let best = 0;
  for (let i = 1; i < centres.length; i++) if (centres[i].distanceTo(mid) < centres[best].distanceTo(mid)) best = i;
  const [, down, forward] = model.cameras[best].rotation.map((r) => new THREE.Vector3(...r));
  // orbit about the scene's centre as deep as it lies ahead
  const depth = Math.max(0.2 * extent, controls.target.clone().sub(centres[best]).dot(forward));
  camera.up.copy(down).negate();
  camera.position.copy(centres[best]);
  controls.target.copy(centres[best]).add(forward.multiplyScalar(depth));
  controls.update();
  spin = false;
}
function removeSplat() {
  splatCanvas?.remove();
  splatCanvas = null;
  sentCamera = "";
}

// Whether the photos look down from the air: mostly one way (`look`, their
// mean viewing direction), from places spread up and down the picture too
// (photos along a facade only spread across it).
function isAerial(m, look) {
  if (look.length() < 0.7) return false;
  const std = (row) => {
    const axis = new THREE.Vector3();
    for (const c of m.cameras) axis.add(new THREE.Vector3(...c.rotation[row]));
    axis.normalize();
    const v = m.cameras.map((c) => axis.dot(new THREE.Vector3(...c.centre)));
    const mid = v.reduce((x, y) => x + y, 0) / v.length;
    return Math.sqrt(v.reduce((x, y) => x + (y - mid) ** 2, 0) / v.length);
  };
  return std(1) > 0.15 * std(0);
}

function showModel(m) {
  scene.remove(content);
  content = new THREE.Group();
  scene.add(content);
  const n = m.points.length / 3;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(m.points, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(Array.from(m.colours, (c) => c / 255), 3));
  // robust centre and size: per-axis medians, 90th percentile distance
  const median = [0, 1, 2].map((a) => {
    const v = [];
    for (let i = a; i < m.points.length; i += 3) v.push(m.points[i]);
    v.sort((x, y) => x - y);
    return v[v.length >> 1] || 0;
  });
  const d = [];
  for (let i = 0; i < n; i++) d.push(Math.hypot(m.points[3 * i] - median[0], m.points[3 * i + 1] - median[1], m.points[3 * i + 2] - median[2]));
  d.sort((x, y) => x - y);
  extent = d[Math.floor(0.9 * (d.length - 1))] || 1;
  sparsePoints = new THREE.Points(geo, new THREE.PointsMaterial({ size: extent / 250, vertexColors: true }));
  densePoints = null;
  content.add(sparsePoints);

  // cameras: a frustum per photo, world-to-camera rotation rows R, so a
  // pixel's ray is R^T [(u - cx) / fx, (v - cy) / fy, 1]
  const [fx, fy, cx, cy] = m.intrinsics;
  const s = extent * 0.04;
  const lines = [];
  let up = [0, 0, 0], forward = [0, 0, 0], mean = [0, 0, 0];
  for (const c of m.cameras) {
    const R = c.rotation;
    const ray = (u, v) => {
      const x = (u - cx) / fx, y = (v - cy) / fy;
      return [0, 1, 2].map((k) => c.centre[k] + s * (R[0][k] * x + R[1][k] * y + R[2][k]));
    };
    const corners = [ray(0, 0), ray(m.width, 0), ray(m.width, m.height), ray(0, m.height)];
    for (let k = 0; k < 4; k++) lines.push(c.centre, corners[k], corners[k], corners[(k + 1) % 4]);
    for (let k = 0; k < 3; k++) {
      up[k] -= R[1][k];
      forward[k] += R[2][k];
      mean[k] += c.centre[k] / m.cameras.length;
    }
  }
  const lg = new THREE.BufferGeometry();
  lg.setAttribute("position", new THREE.Float32BufferAttribute(lines.flat(), 3));
  content.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x35d0ba })));

  // the view: up as the photos', from behind the cameras towards the centre;
  // aerial photos have up against their viewing direction, seen from above
  // at an angle
  const look = new THREE.Vector3(...forward).divideScalar(m.cameras.length);
  const aerial = isAerial(m, look);
  const u = aerial ? look.clone().normalize().negate() : new THREE.Vector3(...up).normalize();
  camera.up.copy(u);
  controls.target.set(...median);
  const back = new THREE.Vector3(...mean).sub(controls.target).add(u.clone().multiplyScalar(0.4 * extent));
  if (aerial) back.copy(u).add(new THREE.Vector3(...up).normalize().negate());
  if (back.length() < 1e-6) back.set(...forward).multiplyScalar(-1);
  camera.position.copy(controls.target).add(back.normalize().multiplyScalar(2.2 * extent));
  camera.near = extent / 1000;
  camera.far = extent * 100;
  camera.updateProjectionMatrix();
  spin = true;
}

// The dense cloud in place of the sparse points (the cameras stay).
function showDense(positions, colours) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  const c = new Float32Array(colours.length);
  for (let i = 0; i < colours.length; i++) c[i] = colours[i] / 255;
  geo.setAttribute("color", new THREE.Float32BufferAttribute(c, 3));
  if (densePoints) content.remove(densePoints);
  removeSplat();
  densePoints = new THREE.Points(geo, new THREE.PointsMaterial({ size: extent / 500, vertexColors: true }));
  content.add(densePoints);
  if (sparsePoints) sparsePoints.visible = false;
}

// ---------------------------------------------------------------- run
let worker = null;
// the last run: its photos (kept for the COLMAP export) and what the worker sent back
let photos = [];
let result = null;
let model = null;
// the dense step's PLY, once it has run
let densePly = null;
// the rasters, once made: { asc, meta, relief, ortho }
let rasterFiles = null;
// the trained splat's files, once made: { ply, splat }
let splatFiles = null;
// for its result card: { photos, sfm (ms), size }, and who waits for its picture
let splatInfo = {}, onPicture = null;
const bar = (id, f) => { $(id).style.width = `${Math.round(100 * f)}%`; };
const log = (line) => { $("log").textContent += line + "\n"; $("log").scrollTop = 1e9; };
const busy = (on) => {
  $("sample").disabled = on;
  $("files").disabled = on;
  $("folder").disabled = on;
  $("video").disabled = on;
  $("dense").disabled = on;
  $("rasters").disabled = on;
  $("splat").disabled = on;
  document.body.classList.toggle("busy", on);
};

function reset() {
  for (const id of ["features", "match", "map", "dense", "splat"]) {
    bar(`b-${id}`, 0);
    $(`s-${id}`).textContent = "";
  }
  $("result").textContent = "";
  $("backend").textContent = "";
  $("downloads").hidden = true;
  $("dense").hidden = true;
  $("dl-dense").hidden = true;
  densePly = null;
  removeSplat();
  splatFiles = null;
  onPicture = null;
  $("splat-card").disabled = false; // a run may end with its picture asked for
  for (const id of ["splat", "splat-stop", "dl-splat", "dl-splat-ply", "splat-card"]) $(id).hidden = true;
  $("rasters").hidden = true;
  $("raster-out").hidden = true;
  rasterFiles = null;
  $("log").textContent = "";
}

function run(list, focal, extra = {}) {
  reset();
  busy(true);
  photos = list;
  result = null;
  worker?.terminate();
  worker = new Worker("worker.js", { type: "module" });
  const n = photos.length;
  let tMatch = 0, start = null;
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "backend") {
      $("backend").textContent = m.gpu !== null ? `SIFT and matching on the GPU (WebGPU: ${m.gpu}).`
        : `SIFT and matching on the CPU (${m.reason}).`;
      log(m.gpu !== null ? `WebGPU: ${m.gpu}` : `CPU: ${m.reason}`);
    } else if (m.type === "photo") {
      bar("b-features", (m.i + 1) / n);
      $("s-features").textContent = m.i + 1 < n ? `${m.i + 1} / ${n}` : `${n} / ${n}, ${(m.ms / 1000).toFixed(1)} s`;
      log(`${m.name}: ${m.keypoints} keypoints (${(m.ms / 1000).toFixed(1)} s)`);
    } else if (m.type === "focal") {
      start = m;
      log(m.from === "exif" ? `focal length from EXIF: ${m.mm35} mm (35 mm equivalent), ${m.px.toFixed(0)} px`
        : m.from === "given" ? `focal length given: ${m.px.toFixed(0)} px`
        : m.from === "hint" ? `no EXIF in a video's frames: starting from ${m.mm35} mm (a phone's main camera), ${m.px.toFixed(0)} px`
        : `no focal length in EXIF: starting from ${m.px.toFixed(0)} px (1.2 x the long side)`);
    } else if (m.type === "match") {
      bar("b-match", m.done / m.total);
      $("s-match").textContent = `${m.done} / ${m.total} pairs, ${m.verified} verified`;
      tMatch = m.ms;
    } else if (m.type === "mapping") {
      log(`matching: ${m.verified} pairs verified (${(tMatch / 1000).toFixed(1)} s)`);
      $("s-match").textContent += `, ${(tMatch / 1000).toFixed(1)} s`;
      $("s-map").textContent = "running…";
      bar("b-map", 0.5);
    } else if (m.type === "model") {
      result = m;
      model = JSON.parse(m.model);
      bar("b-map", 1);
      $("s-map").textContent = `${(m.ms / 1000).toFixed(1)} s`;
      const from = start?.from === "exif" ? ` (from ${start.px.toFixed(0)} px, EXIF)`
        : start?.from === "prior" || start?.from === "hint" ? ` (from ${start.px.toFixed(0)} px, a guess)` : "";
      $("result").innerHTML = `<b>${model.cameras.length} of ${n}</b> photos placed, <b>${(model.points.length / 3).toLocaleString()}</b> points, ` +
        `focal ${model.intrinsics[0].toFixed(1)} px${from} — ${(m.total_ms / 1000).toFixed(0)} s in all, on this device.`;
      splatInfo = { photos: n, sfm: m.total_ms };
      $("downloads").hidden = false;
      $("dense").hidden = model.cameras.length < 2;
      $("splat").hidden = model.cameras.length < 2;
      showModel(model);
      busy(false);
    } else if (m.type === "dense-log") {
      log(`dense: ${m.line}`);
      if (m.line.startsWith("PatchMatch on")) $("s-dense").textContent = m.line.startsWith("PatchMatch on WebGPU") ? "on the GPU…" : "on the CPU (slow)…";
    } else if (m.type === "dense") {
      bar("b-dense", 1);
      const n = m.positions.length / 3;
      $("s-dense").textContent = `${n.toLocaleString()} points, ${(m.ms / 1000).toFixed(1)} s`;
      log(`dense: ${n} points in ${(m.ms / 1000).toFixed(1)} s`);
      densePly = m.ply;
      $("dl-dense").hidden = false;
      $("dense").hidden = true;
      $("rasters").hidden = n === 0;
      showDense(m.positions, m.colours);
      busy(false);
    } else if (m.type === "splat-start") {
      log(`splat: photos at ${m.size[0]} x ${m.size[1]}`);
      splatInfo.size = m.size;
      $("splat-stop").hidden = false;
    } else if (m.type === "splat-step") {
      bar("b-splat", m.step / m.total);
      $("s-splat").textContent = `${m.step} / ${m.total} steps, ${m.gaussians.toLocaleString()} gaussians, ${(m.ms / 1000).toFixed(0)} s`;
    } else if (m.type === "splat-picture") {
      onPicture?.(m.rgba ? new ImageData(new Uint8ClampedArray(m.rgba.buffer), m.width, m.height) : null);
      onPicture = null;
    } else if (m.type === "splat") {
      bar("b-splat", 1);
      $("s-splat").textContent = `${m.gaussians.toLocaleString()} gaussians, ${(m.ms / 1000).toFixed(1)} s`;
      log(`splat: ${m.gaussians} gaussians after ${m.step} steps in ${(m.ms / 1000).toFixed(1)} s`);
      splatFiles = m;
      $("splat").hidden = true;
      $("splat-stop").hidden = true;
      $("splat-card").hidden = false;
      $("dl-splat").hidden = false;
      $("dl-splat-ply").hidden = false;
      busy(false);
    } else if (m.type === "rasters") {
      for (const line of m.lines) log(`rasters: ${line}`);
      log(`rasters: ${(m.ms / 1000).toFixed(1)} s`);
      rasterFiles = m;
      const url = (buffer) => URL.createObjectURL(new Blob([buffer], { type: "image/png" }));
      $("relief").src = url(m.relief);
      $("ortho").src = url(m.ortho);
      const crs = JSON.parse(m.meta).crs;
      $("raster-crs").textContent = crs ? `Placed by the photos' GPS: EPSG:${crs.epsg}, metres.`
        : `In the model's own units, not placed on the map (${(m.lines.find((l) => l.startsWith("not georeferenced: ")) ?? "").slice(19)}).`;
      $("raster-out").hidden = false;
      $("rasters").hidden = true;
      busy(false);
    } else if (m.type === "error") {
      $("result").textContent = `Stopped: ${m.message}`;
      $("splat-stop").hidden = true;
      if (!splatFiles) removeSplat();
      busy(false);
    }
  };
  // copied, not transferred: the page keeps the photos for the export
  worker.postMessage({ photos, focal, ...SETTINGS, ...extra });
}

$("sample").addEventListener("click", async () => {
  const [s] = await (await fetch("samples/samples.json")).json();
  $("credit").innerHTML = s.credit;
  reset();
  $("s-features").textContent = "downloading…";
  const list = await Promise.all(s.files.map(async (f) => ({
    name: f,
    bytes: await (await fetch(`samples/${s.folder}/${f}`)).arrayBuffer(),
  })));
  run(list, s.focal);
});

// ---------------------------------------------------------------- video
// A video becomes photos: up to `frames` frames spread over it (at most two
// a second), each the sharpest of `tries` moments in its share of the video
// (a phone blurs as it moves), as JPEGs at most `size` px on the long side.
// Its frames carry no EXIF: the mapper starts from `mm35`, a phone's main
// camera, and refines it.
const VIDEO = { frames: 40, perSecond: 2, tries: 3, size: 1600, quality: 0.92, mm35: 27, sharpSize: 200,
  window: 8, keyframes: 4 };

function seek(video, t) {
  return new Promise((ok, fail) => {
    video.onseeked = () => ok();
    video.onerror = () => fail(new Error("the video stopped decoding"));
    video.currentTime = t;
  });
}

// How sharp the frame on `ctx` is: the variance of its grey Laplacian.
function sharpness(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data;
  const g = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
  let sum = 0, sq = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const l = g[i - 1] + g[i + 1] + g[i - w] + g[i + w] - 4 * g[i];
      sum += l;
      sq += l * l;
      n++;
    }
  }
  return n ? sq / n - (sum / n) ** 2 : 0;
}

async function videoFrames(file, progress) {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  const url = URL.createObjectURL(file);
  video.src = url;
  try {
    await new Promise((ok, fail) => {
      video.onloadeddata = () => ok();
      video.onerror = () => fail(new Error("this browser cannot decode the video"));
    });
    const duration = video.duration;
    if (!(duration > 0) || !isFinite(duration)) throw new Error("the video has no length");
    const n = Math.max(2, Math.min(VIDEO.frames, Math.floor(duration * VIDEO.perSecond)));
    const vw = video.videoWidth, vh = video.videoHeight;
    const scale = (side) => Math.min(1, side / Math.max(vw, vh));
    const big = document.createElement("canvas");
    big.width = Math.round(vw * scale(VIDEO.size));
    big.height = Math.round(vh * scale(VIDEO.size));
    const small = document.createElement("canvas");
    small.width = Math.round(vw * scale(VIDEO.sharpSize));
    small.height = Math.round(vh * scale(VIDEO.sharpSize));
    const sctx = small.getContext("2d", { willReadFrequently: true });
    const base = file.name.replace(/\.[^.]*$/, "").replace(/\s+/g, "_") || "video";
    const out = [];
    for (let i = 0; i < n; i++) {
      const slot = duration / n;
      let best = { score: -1, t: 0 };
      for (let j = 0; j < VIDEO.tries; j++) {
        const t = Math.min(duration - 1e-3, (i + (j + 0.5) / VIDEO.tries) * slot);
        await seek(video, t);
        sctx.drawImage(video, 0, 0, small.width, small.height);
        const score = sharpness(sctx, small.width, small.height);
        if (score > best.score) best = { score, t };
      }
      if (video.currentTime !== best.t) await seek(video, best.t);
      big.getContext("2d").drawImage(video, 0, 0, big.width, big.height);
      const blob = await new Promise((ok) => big.toBlob(ok, "image/jpeg", VIDEO.quality));
      out.push({ name: `${base}_${String(i + 1).padStart(3, "0")}.jpg`, bytes: await blob.arrayBuffer() });
      progress(i + 1, n);
    }
    return { frames: out, duration, size: [big.width, big.height] };
  } finally {
    URL.revokeObjectURL(url);
    video.removeAttribute("src");
    video.load();
  }
}

async function runVideo(file) {
  reset();
  busy(true);
  $("credit").textContent = "";
  try {
    const t0 = performance.now();
    const { frames, duration, size } = await videoFrames(file, (i, n) => {
      $("s-features").textContent = `frames from the video: ${i} / ${n}`;
    });
    log(`${file.name}: ${frames.length} frames from ${duration.toFixed(1)} s, ${size[0]} x ${size[1]} ` +
      `(${((performance.now() - t0) / 1000).toFixed(1)} s)`);
    const head = $("log").textContent;
    run(frames, 0, { mm35: VIDEO.mm35, window: VIDEO.window, keyframes: VIDEO.keyframes });
    $("log").textContent = head;
  } catch (err) {
    $("result").textContent = `Stopped: ${err instanceof Error ? err.message : err}`;
    busy(false);
  }
}
$("video").addEventListener("change", (e) => {
  if (e.target.files[0]) runVideo(e.target.files[0]);
  e.target.value = "";
});

// The visitor's photos: picked files, a picked folder or anything dropped
// on the page (files and folders), in name order. A dropped video goes to
// runVideo.
const IMAGE = /\.(jpe?g|png|webp)$/i;
const VIDEO_FILE = /\.(mp4|mov|m4v|webm|mkv)$/i;
async function runFiles(files) {
  const video = files.find((f) => f.type.startsWith("video/") || VIDEO_FILE.test(f.name));
  if (video && !files.some((f) => IMAGE.test(f.name))) {
    runVideo(video);
    return;
  }
  files = files.filter((f) => IMAGE.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (files.length < 2) {
    $("result").textContent = "Give it at least two photos (JPEG, PNG or WebP).";
    return;
  }
  $("credit").textContent = "";
  run(await Promise.all(files.map(async (f) => ({ name: f.name, bytes: await f.arrayBuffer() }))), 0);
}
$("files").addEventListener("change", (e) => runFiles([...e.target.files]));
$("folder").addEventListener("change", (e) => runFiles([...e.target.files]));

// every file under a dropped entry
async function entryFiles(entry) {
  if (entry.isFile) return [await new Promise((ok, fail) => entry.file(ok, fail))];
  if (!entry.isDirectory) return [];
  const reader = entry.createReader();
  const out = [];
  for (;;) {
    const batch = await new Promise((ok, fail) => reader.readEntries(ok, fail));
    if (!batch.length) return out;
    for (const e of batch) out.push(...(await entryFiles(e)));
  }
}
addEventListener("dragover", (e) => {
  e.preventDefault();
  document.body.classList.add("drop");
});
addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) document.body.classList.remove("drop");
});
addEventListener("drop", async (e) => {
  e.preventDefault();
  document.body.classList.remove("drop");
  if (document.body.classList.contains("busy")) return;
  const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  const files = entries.length ? (await Promise.all(entries.map(entryFiles))).flat() : [...e.dataTransfer.files];
  runFiles(files);
});

// ---------------------------------------------------------------- downloads
function save(name, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("dl-json").addEventListener("click", () => save("model.json", new Blob([JSON.stringify(model)], { type: "application/json" })));

function plyBlob() {
  const n = model.points.length / 3;
  const header = `ply\nformat binary_little_endian 1.0\nelement vertex ${n}\nproperty float x\nproperty float y\nproperty float z\n` +
    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
  const body = new DataView(new ArrayBuffer(n * 15));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) body.setFloat32(15 * i + 4 * k, model.points[3 * i + k], true);
    for (let k = 0; k < 3; k++) body.setUint8(15 * i + 12 + k, model.colours[3 * i + k]);
  }
  return new Blob([header, body.buffer], { type: "application/octet-stream" });
}
$("dl-ply").addEventListener("click", () => save("points.ply", plyBlob()));
$("dl-dense").addEventListener("click", () => save("dense.ply", new Blob([densePly], { type: "application/octet-stream" })));

$("rasters").addEventListener("click", () => {
  if (!worker || !densePly) return;
  busy(true);
  worker.postMessage({ cmd: "rasters", ...RASTERS });
});
$("dl-dem-tif").addEventListener("click", () => save("dem.tif", new Blob([rasterFiles.demTif], { type: "image/tiff" })));
$("dl-ortho-tif").addEventListener("click", () => save("ortho.tif", new Blob([rasterFiles.orthoTif], { type: "image/tiff" })));
$("dl-dem").addEventListener("click", () => save("dem.asc", new Blob([rasterFiles.asc], { type: "text/plain" })));
$("dl-dem-meta").addEventListener("click", () => save("dem.json", new Blob([rasterFiles.meta], { type: "application/json" })));
$("dl-relief").addEventListener("click", () => save("relief.png", new Blob([rasterFiles.relief], { type: "image/png" })));
$("dl-ortho").addEventListener("click", () => save("ortho.png", new Blob([rasterFiles.ortho], { type: "image/png" })));

$("dense").addEventListener("click", () => {
  if (!worker || !model) return;
  busy(true);
  bar("b-dense", 0.5);
  $("s-dense").textContent = "running…";
  worker.postMessage({ cmd: "dense", ...DENSE });
});

$("splat").addEventListener("click", () => {
  if (!worker || !model) return;
  busy(true);
  $("s-splat").textContent = "starting…";
  removeSplat();
  viewFromPhoto();
  // on a phone the view is below the panel
  canvas.scrollIntoView({ behavior: "smooth", block: "nearest" });
  splatCanvas = document.createElement("canvas");
  splatCanvas.id = "view-splat";
  canvas.after(splatCanvas);
  const offscreen = splatCanvas.transferControlToOffscreen();
  worker.postMessage({ cmd: "splat", canvas: offscreen, camera: splatCamera(), ...SPLAT }, [offscreen]);
});
$("splat-stop").addEventListener("click", () => {
  $("splat-stop").hidden = true;
  worker?.postMessage({ cmd: "splat-stop" });
});
$("splat-card").addEventListener("click", async () => {
  $("splat-card").disabled = true;
  try {
    const picture = new Promise((resolve) => (onPicture = resolve));
    worker.postMessage({ cmd: "splat-picture" });
    const { photos: taken, sfm, size } = splatInfo;
    const [shot, device] = await Promise.all([picture, describeDevice()]);
    const credit = $("credit").textContent.trim().replace(/^Photos: /, "");
    await showCard({
      picture: shot,
      device,
      headline: `${taken} photos to 3D in ${duration(sfm + splatFiles.ms)}`,
      rows: [
        ["Camera poses (SfM)", `${model.cameras.length} of ${taken} photos placed in ${duration(sfm)}`],
        ["Training", `${splatFiles.step.toLocaleString("en")} steps at ${size.join(" × ")} in ${duration(splatFiles.ms)}`],
        ["Result", `${splatFiles.gaussians.toLocaleString("en")} gaussians`],
        ...(credit ? [["Photos", credit]] : []),
      ],
      url: "rsasaki0109.github.io/visloc-rs/sfm",
    });
  } finally {
    $("splat-card").disabled = false;
  }
});
$("dl-splat-ply").addEventListener("click", () => save("splat.ply", new Blob([splatFiles.ply], { type: "application/octet-stream" })));
$("dl-splat").addEventListener("click", () => save("splat.splat", new Blob([splatFiles.splat], { type: "application/octet-stream" })));

// A zip of stored (uncompressed) entries: photos do not compress, and the
// text is small next to them.
const CRC = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function zip(files) {
  const parts = [], central = [];
  let offset = 0;
  for (const { name, data } of files) {
    const path = new TextEncoder().encode(name);
    const crc = crc32(data);
    const head = (sig, extra) => {
      const h = new DataView(new ArrayBuffer(extra));
      h.setUint32(0, sig, true);
      return h;
    };
    // local header: version 20, UTF-8 names (flag bit 11), stored
    const local = head(0x04034b50, 30);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0x0800, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, data.length, true);
    local.setUint32(22, data.length, true);
    local.setUint16(26, path.length, true);
    parts.push(local, path, data);
    const dir = head(0x02014b50, 46);
    dir.setUint16(4, 20, true);
    dir.setUint16(6, 20, true);
    dir.setUint16(8, 0x0800, true);
    dir.setUint32(16, crc, true);
    dir.setUint32(20, data.length, true);
    dir.setUint32(24, data.length, true);
    dir.setUint16(28, path.length, true);
    dir.setUint32(42, offset, true);
    central.push(dir, path);
    offset += 30 + path.length + data.length;
  }
  const size = central.reduce((s, p) => s + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, size, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: "application/zip" });
}

// A COLMAP dataset as 3DGS trainers read it: images/ and sparse/0/ (text).
// A photo goes in as it is when its pixels are already upright, else
// redrawn upright (JPEG), as the browser showed it to the SfM.
$("dl-colmap").addEventListener("click", async () => {
  const button = $("dl-colmap");
  button.disabled = true;
  try {
    const text = (s) => new TextEncoder().encode(s);
    const [cameras, images, points] = result.colmap;
    const files = [
      { name: "sparse/0/cameras.txt", data: text(cameras) },
      { name: "sparse/0/images.txt", data: text(images) },
      { name: "sparse/0/points3D.txt", data: text(points) },
    ];
    for (const [k, c] of model.cameras.entries()) {
      button.textContent = `Packing ${k + 1} / ${model.cameras.length}…`;
      const bytes = photos[c.index].bytes;
      let data = new Uint8Array(bytes);
      if (result.orientations[c.index] > 1) {
        const bitmap = await createImageBitmap(new Blob([bytes]));
        const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
        canvas.getContext("2d").drawImage(bitmap, 0, 0);
        bitmap.close();
        data = new Uint8Array(await (await canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer());
      }
      files.push({ name: `images/${c.file}`, data });
    }
    save("colmap.zip", zip(files));
  } finally {
    button.textContent = "COLMAP (.zip)";
    button.disabled = false;
  }
});
