// The simulator page: steps the synthetic world on the IMU clock, renders
// each camera frame, feeds frames and IMU readings to the VIO in a worker,
// and draws the estimate against ground truth.

import * as THREE from "three";
import { OrbitControls } from "three";
import {
  BOXES, CameraRenderer, IMU_FROM_CAM_POSE, Motion, PATHS, ROOM,
  gaussian, makeTextures, mat, rng,
} from "./world.js";

const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;
const IMU_RATE = 240; // Hz: every frame rate offered divides it
const T0 = 1; // s: clock at step 0 (keeps shifted IMU stamps positive)
/** EuRoC's ADIS16448 (Basalt's EuRoC calibration): noise densities and bias
 * random walks. */
const EUROC = { accelNoise: 2.0e-3, gyroNoise: 1.6968e-4, accelBiasWalk: 3.0e-3, gyroBiasWalk: 1.9393e-5 };
/** Directions the bias sliders push the true biases (IMU frame). */
const norm = (v) => v.map((x) => x / Math.hypot(...v));
const GYRO_BIAS_DIR = norm([0.6, -0.5, 0.62]);
const ACCEL_BIAS_DIR = norm([-0.4, 0.7, 0.3]);

// ---------------------------------------------------------------- controls

const ctl = { speed: 1, keys: new Set(), shakeAmp: 1 };
const live = {};

for (const [key, p] of Object.entries(PATHS)) $("s-path").add(new Option(p.label, key));

const formats = {
  "s-fov": (v) => `${v}°`,
  "s-imunoise": (v) => (v == 0 ? "none" : `× ${v}`),
  "s-offset": (v) => `${v > 0 ? "+" : ""}${v} ms`,
  "s-seed": (v) => `${v}`,
  "l-speed": (v) => `× ${(+v).toFixed(1)}`,
  "l-noise": (v) => `${v}`,
  "l-blur": (v) => (v < 1 ? "none" : `${((v * 1000) / IMU_RATE).toFixed(1)} ms`), // in IMU steps
  "l-gbias": (v) => `${(+v).toFixed(1)} °/s`,
  "l-abias": (v) => `${(+v).toFixed(2)} m/s²`,
};
function readControls() {
  for (const [id, f] of Object.entries(formats)) $(`o-${id.slice(2)}`).textContent = f($(id).value);
  live.noise = +$("l-noise").value;
  live.blurSteps = +$("l-blur").value;
  live.gyroBias = +$("l-gbias").value * DEG;
  live.accelBias = +$("l-abias").value;
  live.realtime = $("l-realtime").checked;
  live.follow = $("l-follow").checked;
  ctl.speed = +$("l-speed").value;
  $("pad-box").hidden = $("s-path").value !== "manual";
}
for (const el of document.querySelectorAll("aside input, aside select")) el.addEventListener("input", readControls);
readControls();

/** Scenario settings, read on Start. */
function scenario() {
  const [w, h] = $("s-res").value.split("x").map(Number);
  const fov = +$("s-fov").value * DEG;
  const f = w / 2 / Math.tan(fov / 2);
  return {
    path: $("s-path").value,
    texture: $("s-texture").value,
    width: w, height: h,
    k: { fx: f, fy: f, cx: (w - 1) / 2, cy: (h - 1) / 2 },
    fps: +$("s-fps").value,
    imuNoise: +$("s-imunoise").value,
    offsetS: +$("s-offset").value / 1000,
    seed: +$("s-seed").value,
  };
}
const scenarioKey = () => JSON.stringify(scenario());
function markDirty() {
  const dirty = sim && scenarioKey() !== sim.key;
  $("restart-hint").textContent = dirty ? "changed: press Restart" : "applies on Start";
  $("restart-hint").classList.toggle("dirty", !!dirty);
}
for (const el of document.querySelectorAll("[id^='s-']")) el.addEventListener("input", markDirty);

$("l-watchdog").addEventListener("change", () => {
  worker.postMessage({ type: "watchdog", watchdog: { enabled: $("l-watchdog").checked } });
});

// Manual driving: keys and the on-screen pad.
const KEYS = {
  KeyW: "forward", KeyS: "back", KeyA: "left", KeyD: "right", KeyE: "up", KeyQ: "down",
  ArrowLeft: "turnLeft", ArrowRight: "turnRight", ArrowUp: "lookUp", ArrowDown: "lookDown",
};
const typing = (e) => e.target instanceof HTMLInputElement && e.target.type !== "checkbox" && e.target.type !== "range"
  || e.target instanceof HTMLSelectElement;
addEventListener("keydown", (e) => {
  if (typing(e)) return;
  if (e.code === "Space" && sim) {
    e.preventDefault();
    togglePause();
    return;
  }
  const k = KEYS[e.code];
  if (k && sim?.scn.path === "manual") {
    e.preventDefault();
    ctl.keys.add(k);
  }
});
addEventListener("keyup", (e) => {
  const k = KEYS[e.code];
  if (k) ctl.keys.delete(k);
});
addEventListener("blur", () => ctl.keys.clear());
for (const b of document.querySelectorAll(".pad button")) {
  const k = b.dataset.key;
  const on = (e) => { e.preventDefault(); b.setPointerCapture?.(e.pointerId); ctl.keys.add(k); b.classList.add("on"); };
  const off = () => { ctl.keys.delete(k); b.classList.remove("on"); };
  b.addEventListener("pointerdown", on);
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) b.addEventListener(ev, off);
}

// ---------------------------------------------------------------- worker

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
// One request at a time per run, matched by id (a restart can overtake a step).
let nextId = 1;
const pending = new Map();
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") return;
  const r = pending.get(m.id);
  pending.delete(m.id);
  if (m.type === "error") {
    if (r) r.reject(new Error(m.message));
    else showError(`The VIO stopped: ${m.message}`);
    return;
  }
  r?.resolve(m);
};
const ask = (msg) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  worker.postMessage({ ...msg, id });
});

function showError(text) {
  $("error").textContent = text;
  $("error").hidden = false;
  setStatus("error", "Stopped", "");
}

// ---------------------------------------------------------------- 3D map

const map = new THREE.WebGLRenderer({ canvas: $("map"), antialias: true });
map.setPixelRatio(Math.min(2, devicePixelRatio));
const scene = new THREE.Scene();
const view = new THREE.PerspectiveCamera(50, 1, 0.05, 200);
view.up.set(0, 0, 1);
view.position.set(-2, -10.5, 9);
const orbit = new OrbitControls(view, $("map"));
orbit.target.set(0, 0, 0.8);
orbit.enableDamping = true;
orbit.update();

{
  const edges = (geo, color, pos) => {
    const l = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color }));
    l.position.set(...pos);
    scene.add(l);
  };
  edges(new THREE.BoxGeometry(2 * ROOM.x, 2 * ROOM.y, ROOM.h), 0x4a525b, [0, 0, ROOM.h / 2]);
  for (const [cx, cy, sx, sy, h] of BOXES) edges(new THREE.BoxGeometry(sx, sy, h), 0x5c656f, [cx, cy, h / 2]);
  const grid = new THREE.GridHelper(10, 10, 0x2b3036, 0x2b3036);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
}

class Path {
  constructor(color, max = 40000) {
    this.max = max;
    this.pos = new Float32Array(max * 3);
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute("position", new THREE.BufferAttribute(this.pos, 3));
    this.geo.setDrawRange(0, 0);
    this.line = new THREE.Line(this.geo, new THREE.LineBasicMaterial({ color }));
    this.line.frustumCulled = false;
    scene.add(this.line);
    this.n = 0;
  }
  push(p) {
    if (this.n >= this.max) {
      // Keep the newer half.
      this.pos.copyWithin(0, (this.max / 2) * 3, this.max * 3);
      this.n = this.max / 2;
    }
    this.pos.set(p, this.n * 3);
    this.n++;
    this.geo.setDrawRange(0, this.n);
    this.geo.attributes.position.needsUpdate = true;
  }
  clear() {
    this.n = 0;
    this.geo.setDrawRange(0, 0);
  }
}

/** A camera frustum, in the OpenCV camera frame. */
function frustum(color, k, w, h) {
  const d = 0.35;
  const c = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) => [((u - k.cx) / k.fx) * d, ((v - k.cy) / k.fy) * d, d]);
  const pts = [];
  for (let i = 0; i < 4; i++) pts.push(0, 0, 0, ...c[i], ...c[i], ...c[(i + 1) % 4]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  const l = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color }));
  l.matrixAutoUpdate = false;
  l.visible = false;
  scene.add(l);
  return l;
}
function placeFrustum(obj, R, p) {
  obj.matrix.set(R[0], R[1], R[2], p[0], R[3], R[4], R[5], p[1], R[6], R[7], R[8], p[2], 0, 0, 0, 1);
  obj.visible = true;
}

const gtPath = new Path(0xc9ced3);
const estPath = new Path(0xe0835c);
const landmarkGeo = new THREE.BufferGeometry();
landmarkGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
const landmarks = new THREE.Points(landmarkGeo, new THREE.PointsMaterial({ color: 0x6aa8e8, size: 0.06 }));
landmarks.frustumCulled = false;
scene.add(landmarks);
let gtFrustum = null, estFrustum = null;

function resizeMap() {
  const el = $("map");
  const w = el.clientWidth, h = el.clientHeight;
  map.setSize(w, h, false);
  view.aspect = w / Math.max(1, h);
  view.fov = view.aspect < 1 ? 80 : 50; // the whole room on a phone held upright
  view.updateProjectionMatrix();
  const c = $("chart");
  c.width = c.clientWidth * devicePixelRatio;
  c.height = c.clientHeight * devicePixelRatio;
  drawChart();
}
new ResizeObserver(resizeMap).observe($("map"));

(function frame() {
  orbit.update();
  map.render(scene, view);
  requestAnimationFrame(frame);
})();

// ---------------------------------------------------------------- the run

let sim = null; // the current run
let runId = 0;
let lastRenderer = null;
const textureCache = new Map();

for (const b of ["b-start", "b-go"]) $(b).addEventListener("click", () => start().catch((err) => showError(String(err?.message ?? err))));
$("b-pause").addEventListener("click", togglePause);
$("b-step").addEventListener("click", () => { if (sim?.paused) sim.stepOnce = true; wake(); });
$("b-shake").addEventListener("click", () => sim?.motion.shake(sim.simT + 0.05, 2));
$("b-cover").addEventListener("click", () => { if (sim) sim.coverUntil = sim.simT + 1.5; });

let waker = null;
const wake = () => { waker?.(); waker = null; };
const sleep = (ms) => new Promise((r) => { const t = setTimeout(r, ms); waker = () => { clearTimeout(t); r(); }; });

function togglePause() {
  if (!sim) return;
  sim.paused = !sim.paused;
  $("b-pause").setAttribute("aria-pressed", sim.paused);
  $("b-pause").textContent = sim.paused ? "Resume" : "Pause";
  $("b-step").disabled = !sim.paused;
  wake();
}

async function start() {
  const id = ++runId;
  sim = null; // stops the previous run before the next session starts
  wake();
  $("error").hidden = true;
  const scn = scenario();
  if (!textureCache.has(scn.texture)) textureCache.set(scn.texture, makeTextures(scn.texture));
  lastRenderer?.dispose();
  const renderer = new CameraRenderer(scn.width, scn.height, scn.k, textureCache.get(scn.texture));
  lastRenderer = renderer;
  const spf = IMU_RATE / scn.fps;
  const noise = (d) => d * Math.max(scn.imuNoise, 0.05);
  const rig = {
    width: scn.width, height: scn.height, ...scn.k, distortion: [0, 0, 0, 0],
    imuFromCamera: IMU_FROM_CAM_POSE,
    imuRateHz: IMU_RATE,
    // What the estimator is told: the noise it gets (with a floor, so a
    // noise-free IMU is not trusted infinitely).
    accelNoise: noise(EUROC.accelNoise), gyroNoise: noise(EUROC.gyroNoise),
    accelBiasWalk: noise(EUROC.accelBiasWalk), gyroBiasWalk: noise(EUROC.gyroBiasWalk),
    frameRateHz: scn.fps,
  };
  setStatus("init", "Starting", "");
  await ask({ type: "start", session: id, rig, watchdog: { enabled: $("l-watchdog").checked, stillStart: true, stillHold: true } });
  if (id !== runId) return;

  ctl.keys.clear();
  sim = {
    id, scn, renderer, spf, rig, key: scenarioKey(),
    motion: new Motion({ path: scn.path, imuRate: IMU_RATE, controls: ctl }),
    rand: rng(scn.seed * 7919),
    noiseTable: null,
    gyroWalk: [0, 0, 0], accelWalk: [0, 0, 0],
    nextImu: 1, frame: 0, simT: 0, wallBase: performance.now(),
    paused: false, stepOnce: false, coverUntil: -1,
    align: null, resets: 0, lastStatus: "",
    // 4-DoF ATE sums over the frames with an estimate (raw estimate e, truth g).
    ate: { n: 0, e: [0, 0, 0], g: [0, 0, 0], ee: 0, gg: 0, xx: 0, xy: 0, zz: 0 },
    lenGt: 0, lenEst: 0, prevGt: null, prevEst: null,
    chart: [], resetsAt: [], rate: [], last: null, msAvg: 0,
    acc: new Float32Array(scn.width * scn.height),
  };
  sim.noiseTable = Float32Array.from({ length: 1 << 18 }, () => gaussian(sim.rand));
  window.simLog = [];
  $("metrics").innerHTML = "";
  gtPath.clear();
  estPath.clear();
  landmarkGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
  for (const f of [gtFrustum, estFrustum]) if (f) scene.remove(f);
  gtFrustum = frustum(0xc9ced3, scn.k, scn.width, scn.height);
  estFrustum = frustum(0xe0835c, scn.k, scn.width, scn.height);
  const cam = $("cam");
  cam.width = scn.width;
  cam.height = scn.height;
  $("cam-cap").textContent = `camera ${scn.width}×${scn.height} @ ${scn.fps} fps`;
  $("b-start").textContent = "Restart";
  $("b-go").hidden = true;
  $("b-pause").disabled = false;
  $("b-pause").setAttribute("aria-pressed", "false");
  $("b-pause").textContent = "Pause";
  $("b-step").disabled = true;
  $("b-shake").disabled = false;
  $("b-cover").disabled = false;
  markDirty();
  drawChart();
  run(sim).catch((err) => { if (sim?.id === id) showError(String(err?.message ?? err)); });
}

/** One IMU sample at `step`, with bias and noise: [t_ns, gx, gy, gz, ax, ay, az]. */
function imuSample(s, step) {
  const { gyro, accel } = s.motion.imuTrue(step);
  const dt = 1 / IMU_RATE;
  const k = Math.max(0, s.scn.imuNoise);
  const g = gaussian.bind(null, s.rand);
  for (let i = 0; i < 3; i++) {
    s.gyroWalk[i] += EUROC.gyroBiasWalk * k * Math.sqrt(dt) * g();
    s.accelWalk[i] += EUROC.accelBiasWalk * k * Math.sqrt(dt) * g();
  }
  s.gyroBias = s.gyroWalk.map((w, i) => w + live.gyroBias * GYRO_BIAS_DIR[i]);
  s.accelBias = s.accelWalk.map((w, i) => w + live.accelBias * ACCEL_BIAS_DIR[i]);
  const gs = EUROC.gyroNoise * k * Math.sqrt(IMU_RATE), as = EUROC.accelNoise * k * Math.sqrt(IMU_RATE);
  const t = T0 + step * dt - s.scn.offsetS;
  return [
    Math.round(t * 1e9),
    ...gyro.map((v, i) => v + s.gyroBias[i] + gs * g()),
    ...accel.map((v, i) => v + s.accelBias[i] + as * g()),
  ];
}

/** The frame at `step`: the view averaged over the exposure (centred on the
 * frame time), plus pixel noise. */
function renderFrame(s, step) {
  const acc = s.acc;
  acc.fill(0);
  const covered = s.simT < s.coverUntil;
  const n = live.blurSteps + 1;
  if (covered) {
    acc.fill(6);
  } else {
    for (let j = 0; j < n; j++) {
      const q = s.motion.pose(step + j - Math.floor((n - 1) / 2));
      s.renderer.renderInto(acc, q.p, q.R, 1 / n);
    }
  }
  const gray = new Uint8Array(acc.length);
  const sigma = live.noise, tab = s.noiseTable, mask = tab.length - 1;
  let o = (s.rand() * tab.length) | 0;
  for (let i = 0; i < acc.length; i++) {
    const v = acc[i] + sigma * tab[(o + i * 7) & mask];
    gray[i] = v < 0 ? 0 : v > 255 ? 255 : v + 0.5;
  }
  return gray;
}

async function run(s) {
  const dt = 1 / IMU_RATE;
  const lead = Math.max(1, Math.ceil(s.scn.offsetS / dt) + 1);
  while (sim === s) {
    if (s.paused && !s.stepOnce) {
      await sleep(1000);
      s.rate.length = 0;
      s.wallBase = performance.now() - s.simT * 1000;
      continue;
    }
    s.stepOnce = false;
    const step = (s.frame + 1) * s.spf;
    s.simT = step * dt;
    const samples = [];
    for (; s.nextImu <= step + lead; s.nextImu++) samples.push(...imuSample(s, s.nextImu));
    const gray = renderFrame(s, step);
    const t = Math.round((T0 + step * dt) * 1e9);
    const res = await ask(
      { type: "step", session: s.id, imu: new Float64Array(samples), t, gray: gray.slice(), landmarks: s.frame % 3 === 0 },
    );
    if (sim !== s) return;
    // Per-frame [time, status, landmarks, tracks], for checks from the console.
    (window.simLog ??= []).push([s.simT, res.status, res.connected, res.trackIds?.length]);
    s.frame++;
    s.motion.forget(step - 64);
    const gt = s.motion.pose(step);
    show(s, res, gt, gray);
    // Pace to real time (never sprinting to catch up after a slow stretch).
    const now = performance.now();
    s.rate.push([now, s.simT]);
    while (s.rate.length > 2 && now - s.rate[0][0] > 3000) s.rate.shift();
    s.wallBase = Math.max(s.wallBase, now - s.simT * 1000 - 100);
    const ahead = s.wallBase + s.simT * 1000 - now;
    if (live.realtime && ahead > 1) await sleep(ahead);
    else await new Promise((r) => setTimeout(r, 0));
  }
}

// ---------------------------------------------------------------- results

const STATUS = {
  wait: ["init", "Waiting for a still start"],
  init: ["init", "Initializing"],
  track: ["track", "Tracking"],
  coast: ["coast", "Coasting on the IMU"],
};
function setStatus(state, text, sub) {
  $("status").dataset.state = state;
  $("status-text").textContent = text;
  $("status-sub").textContent = sub;
}

function show(s, r, gt, acc) {
  drawInset(s, acc, r);
  if (s.prevGt) s.lenGt += Math.hypot(...gt.p.map((v, i) => v - s.prevGt[i]));
  s.prevGt = gt.p;
  gtPath.push(gt.p);
  placeFrustum(gtFrustum, gt.R, gt.p);
  if (r.skipped) return;
  s.msAvg = s.msAvg ? 0.9 * s.msAvg + 0.1 * r.ms : r.ms;
  const status = r.status;
  let err = null;
  if (status.startsWith("reset")) {
    s.resets++;
    s.resetsAt.push(s.simT);
    setStatus("reset", "Reset", status.slice(6).replaceAll("_", " "));
  } else {
    const [state, text] = STATUS[status] ?? ["init", status];
    setStatus(state, text, `${r.connected} landmarks in view`);
  }
  const Re = mat.fromQuat(Array.from(r.camera.slice(0, 4)));
  const pe = Array.from(r.camera.slice(4, 7));
  if (!s.align && status === "track") {
    // Yaw and translation from the first tracked frame (gravity fixes the rest).
    const M = mat.mul(gt.R, mat.t(Re));
    const R = mat.rz(Math.atan2(M[3], M[0]));
    const q = mat.apply(R, pe);
    s.align = { R, t: gt.p.map((v, i) => v - q[i]) };
  }
  if (s.align && !status.startsWith("reset") && status !== "wait") {
    const q = mat.apply(s.align.R, pe);
    const pa = q.map((v, i) => v + s.align.t[i]);
    estPath.push(pa);
    placeFrustum(estFrustum, mat.mul(s.align.R, Re), pa);
    if (s.prevEst) s.lenEst += Math.hypot(...pa.map((v, i) => v - s.prevEst[i]));
    s.prevEst = pa;
    err = Math.hypot(...pa.map((v, i) => v - gt.p[i]));
    const a = s.ate;
    a.n++;
    for (let i = 0; i < 3; i++) { a.e[i] += pe[i]; a.g[i] += gt.p[i]; }
    a.ee += pe[0] ** 2 + pe[1] ** 2 + pe[2] ** 2;
    a.gg += gt.p[0] ** 2 + gt.p[1] ** 2 + gt.p[2] ** 2;
    a.xx += pe[0] * gt.p[0] + pe[1] * gt.p[1];
    a.xy += pe[0] * gt.p[1] - pe[1] * gt.p[0];
    a.zz += pe[2] * gt.p[2];
    if (live.follow) {
      const d = gt.p.map((v, i) => v - orbit.target.getComponent(i));
      orbit.target.set(...gt.p);
      view.position.set(view.position.x + d[0], view.position.y + d[1], view.position.z + d[2]);
    }
  }
  if (r.landmarks && s.align) {
    const L = r.landmarks, out = new Float32Array(L.length);
    for (let i = 0; i < L.length; i += 3) {
      const q = mat.apply(s.align.R, [L[i], L[i + 1], L[i + 2]]);
      out[i] = q[0] + s.align.t[0];
      out[i + 1] = q[1] + s.align.t[1];
      out[i + 2] = q[2] + s.align.t[2];
    }
    landmarkGeo.setAttribute("position", new THREE.BufferAttribute(out, 3));
  }
  s.chart.push([s.simT, err, r.trackIds.length]);
  s.last = r;
  if (s.frame % 3 === 0) {
    drawMetrics(s, r, err);
    drawChart();
  }
}

/** RMSE after the best yaw + translation alignment of all estimates so far. */
function ate4(a) {
  if (a.n < 10) return null;
  const n = a.n, e = a.e.map((v) => v / n), g = a.g.map((v) => v / n);
  const ee = a.ee - n * (e[0] ** 2 + e[1] ** 2 + e[2] ** 2);
  const gg = a.gg - n * (g[0] ** 2 + g[1] ** 2 + g[2] ** 2);
  const A = a.xx - n * (e[0] * g[0] + e[1] * g[1]);
  const B = a.xy - n * (e[0] * g[1] - e[1] * g[0]);
  const C = a.zz - n * e[2] * g[2];
  return Math.sqrt(Math.max(0, (ee + gg - 2 * Math.hypot(A, B) - 2 * C) / n));
}

const fmt = (v, d = 3) => (v == null || !isFinite(v) ? "–" : v.toFixed(d));
function drawMetrics(s, r, err) {
  const ate = ate4(s.ate);
  const gb = Array.from(r.gyroBias), ab = Array.from(r.accelBias);
  const tg = s.gyroBias ?? [0, 0, 0], ta = s.accelBias ?? [0, 0, 0];
  const mrad = (v) => v.map((x) => (x * 1000).toFixed(1).padStart(5)).join(" ");
  const ms2 = (v) => v.map((x) => x.toFixed(2).padStart(5)).join(" ");
  const [w0, t0] = s.rate[0] ?? [0, 0], [w1, t1] = s.rate[s.rate.length - 1] ?? [1, 0];
  const real = (t1 - t0) / Math.max(1e-3, (w1 - w0) / 1000);
  const rows = [
    ["time", `<b>${s.simT.toFixed(1)} s</b> (${Math.min(real, 9.9).toFixed(2)}× real time)`],
    ["VIO per frame", `<b>${s.msAvg.toFixed(1)} ms</b>`],
    ["tracked points", `<b>${r.trackIds.length}</b>, ${r.connected} landmarks`],
    ["resets", `<b>${s.resets}</b>`],
    ["position error", `<b>${fmt(err)} m</b> (from start)`],
    ["ATE (4-DoF)", `<b>${fmt(ate)} m</b> RMSE`],
    ["path length", `${fmt(s.lenEst, 2)} / ${fmt(s.lenGt, 2)} m (est / true)`],
    ["gyro bias mrad/s", `<b>${mrad(gb)}</b> est`],
    ["", `${mrad(tg)} true`],
    ["accel bias m/s²", `<b>${ms2(ab)}</b> est`],
    ["", `${ms2(ta)} true`],
  ];
  $("metrics").innerHTML = rows.map(([k, v]) => `<div><span class="k">${k}</span>${v}</div>`).join("");
}

function drawInset(s, acc, r) {
  const c = $("cam"), g = c.getContext("2d");
  const img = g.createImageData(c.width, c.height);
  const d = img.data;
  for (let i = 0, j = 0; i < acc.length; i++, j += 4) {
    const v = acc[i];
    d[j] = d[j + 1] = d[j + 2] = v;
    d[j + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  if (r.skipped || !r.trackXY) return;
  const xy = r.trackXY, ids = r.trackIds;
  const rad = Math.max(1.5, c.width / 220);
  for (let i = 0; i < ids.length; i++) {
    g.fillStyle = `hsl(${(ids[i] * 47) % 360} 80% 60%)`;
    g.beginPath();
    g.arc(xy[2 * i], xy[2 * i + 1], rad, 0, Math.PI * 2);
    g.fill();
  }
}

function drawChart() {
  const c = $("chart"), g = c.getContext("2d");
  const W = c.width, H = c.height, px = devicePixelRatio;
  g.clearRect(0, 0, W, H);
  g.font = `${11 * px}px ui-monospace, Menlo, monospace`;
  g.fillStyle = "#9aa3ac";
  const data = sim?.chart ?? [];
  const L = 46 * px, R = W - 10 * px, T = 18 * px, B = H - 18 * px;
  g.fillText("position error vs ground truth (m)", L, 13 * px);
  if (data.length < 2) return;
  const t1 = data[data.length - 1][0], t0 = Math.max(0, t1 - 60);
  const shown = data.filter((d) => d[0] >= t0);
  const ymax = Math.max(0.05, ...shown.map((d) => d[1] ?? 0)) * 1.1;
  const x = (t) => L + ((t - t0) / Math.max(1, t1 - t0)) * (R - L);
  const y = (v) => B - (v / ymax) * (B - T);
  g.strokeStyle = "#343a41";
  g.lineWidth = px;
  g.beginPath();
  for (const f of [0, 0.5, 1]) { g.moveTo(L, y(ymax * f)); g.lineTo(R, y(ymax * f)); }
  g.stroke();
  g.textAlign = "right";
  for (const f of [0, 0.5, 1]) g.fillText((ymax * f).toFixed(ymax < 0.5 ? 3 : 2), L - 5 * px, y(ymax * f) + 4 * px);
  g.textAlign = "left";
  g.fillText(`${t0.toFixed(0)} s`, L, H - 4 * px);
  g.textAlign = "right";
  g.fillText(`${t1.toFixed(0)} s`, R, H - 4 * px);
  g.textAlign = "left";
  g.strokeStyle = "#e5655b";
  for (const tr of sim.resetsAt) {
    if (tr < t0) continue;
    g.beginPath(); g.moveTo(x(tr), T); g.lineTo(x(tr), B); g.stroke();
  }
  g.strokeStyle = "#e0835c";
  g.lineWidth = 1.5 * px;
  g.beginPath();
  let pen = false;
  for (const [t, e] of shown) {
    if (e == null) { pen = false; continue; }
    if (pen) g.lineTo(x(t), y(e)); else g.moveTo(x(t), y(e));
    pen = true;
  }
  g.stroke();
}

setStatus("idle", "Press Start", "");
drawChart();
