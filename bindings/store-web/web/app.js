// A store's shelves and products in 3D while you walk through it: the VIO
// (phone.js) gives poses and tracks, the detector (detect-worker.js) product
// boxes of a frame now and then, the mapper (map-worker.js) joins them, and
// view.js draws the map; shelf.js shows what is on the shelves; walks.js keeps
// finished walks in the browser. Nothing leaves the phone.
import { PhoneVio, posed, quatMatrix } from "./phone.js";
import { StoreView, CELL } from "./view.js";
import { Contents } from "./shelf.js";
import * as walks from "./walks.js";

const $ = (id) => document.getElementById(id);
const CAMERA_HEIGHT = 1.45; // m, of the phone at the start: only places the drawn floor
const DETECT_EVERY = 330; // ms, at least, between looks of the detector
const DETECT_SIDE = 960; // px, short side of the picture it gets
const MIN_VIEWS = 2;
const SHEET = [96, 144]; // px, a product's picture in demo/result.jpg
const KEPT_LOOKS = 45; // the last 15 s, for products mapped later
const FACE = 9, PRODUCT = 8; // numbers per item (src/lib.rs)
const MODEL = {
  url: "https://huggingface.co/chistopat/sku110k-yolo11-object-detector/resolve/ee1b8ac34eb3b68969ffa8165e50c43457fe4e35/weights/sku110k-yolo11-s640.onnx",
  sha256: "e8bc019d4241cf9486c4b6aaf50d51b652b3a0d641fce1189fbba12136794cd1",
  bytes: 37927819,
};

const TEXT = {
  en: {
    title: "Store map", lead: "Walk along the shelves with your phone: the shelves and products appear in 3D. Everything runs on the phone; no picture is sent.",
    detector: "Product detector", missing: "Needed for your own store, not for the demo.",
    terms: "38 MB from Hugging Face (chistopat/sku110k-yolo11-object-detector). Trained on SKU-110K: for non-commercial use only.",
    download: "Download", file: "Use my own .onnx", loading: "Loading…", loaded: "Ready", start: "Start the camera", demo: "Watch the demo", result: "Show only its result",
    demoNote: "A virtual store with real product photos (SKUs_on_shelves_PL, CC BY 4.0).", permission: "Ask the store before you film.",
    still: "Hold still for a moment…", walk: "Products found. Walk slowly sideways to place them", none: "No product found yet: point at a shelf, 1 to 1.5 m away", first: "Looking for products…", lost: "Tracking restarted",
    shelves: "shelves", products: "products", stop: "Stop", back: "Back", save: "Export",
    walks: "Kept walks", walksNote: "Kept in this browser only, with names and sales. Clearing the browser's data removes them.", walkName: "name, e.g. the store", open: "Open", remove: "Delete", withSales: "with sales", demoWalk: "Demo",
    sure: (name) => `Delete "${name}" from this device?`, notKept: "The walk could not be kept on this device", contents: "On the shelves", follow: "Follow",
  },
  ja: {
    title: "店舗3Dマップ", lead: "スマホを持って棚に沿って歩くと、棚と商品が3Dで現れます。処理はすべてスマホの中で行い、映像は送信しません。",
    detector: "商品検出モデル", missing: "自分で撮るときに必要です（デモには不要）。",
    terms: "Hugging Faceから38 MB（chistopat/sku110k-yolo11-object-detector）。SKU-110Kで学習されたモデルで、非商用利用に限られます。",
    download: "ダウンロード", file: "手元の .onnx を使う", loading: "読み込み中…", loaded: "準備完了", start: "カメラで始める", demo: "デモを見る", result: "デモの結果だけ見る",
    demoNote: "実物の商品写真を並べた仮想店舗です（SKUs_on_shelves_PL, CC BY 4.0）。", permission: "店内で撮る前に、お店の許可を取ってください。",
    still: "そのまま少し静止…", walk: "商品を検出中。ゆっくり横に歩くと地図に載ります", none: "商品が見つかりません。1〜1.5 m離れて棚に向けてください", first: "商品を探しています…", lost: "追跡をやり直しました",
    shelves: "棚", products: "商品", stop: "停止", back: "戻る", save: "書き出す",
    walks: "保存した計測", walksNote: "このブラウザの中だけに、商品名や売上も含めて保存しています。ブラウザのデータを消すと、これも消えます。", walkName: "名前（店名など）", open: "開く", remove: "削除", withSales: "売上あり", demoWalk: "デモ",
    sure: (name) => `「${name}」をこの端末から削除しますか？`, notKept: "計測をこの端末に保存できませんでした", contents: "棚の中身", follow: "追従",
  },
};
const T = TEXT[navigator.language?.startsWith("ja") ? "ja" : "en"];
document.documentElement.lang = T === TEXT.ja ? "ja" : "en";
for (const el of document.querySelectorAll("[data-t]")) el.textContent = T[el.dataset.t];
document.title = `${T.title} · visloc-rs`;

const video = $("video"), overlay = $("overlay");
const view = new StoreView($("map"));
view.onManual = () => ($("b-follow").hidden = false);
view.onTap = (face) => openContents(face);
const contents = new Contents($("contents"), (message) => fail(message));
let mode = null; // "camera", "demo", "done", "result"
let detector = null; // { backend } once a model is loaded
let looking = null; // t of the frame at the detector
let lastLook = -Infinity;
let demoData = null;
let pictures = new Map(); // t -> { sheet, sizes }: the products of a look, one CELL each
let shots = new Map(); // t -> { blob, boxes }: whole pictures (JPEG) that show a product best, and their boxes
let taken = []; // t of the detections in the map, which the mapper's views index
let found = null; // { boxes, q }: the latest look, and the camera's attitude then
let lookedFrom = null;
let picture = null; // of the look under way
let map = { faces: [], products: [] };
let keptId = null; // of the walk on screen, in walks.js
let preparing = null; // until the ended walk's products are sorted, and it is kept
let walk = []; // [position, direction] of the phone, every few centimetres
let resets = 0;
const timing = { vio: 0, detect: 0, map: 0 };
const smooth = (old, now) => (old ? 0.9 * old + 0.1 * now : now);
const add = (p) => [p[0], p[1], p[2] + CAMERA_HEIGHT];

// ---------------------------------------------------------------- workers

const fail = (message) => {
  console.error(message);
  $("error").textContent = message;
};
const mapper = new Worker(new URL("./map-worker.js", import.meta.url), { type: "module" });
mapper.onerror = (e) => fail(`map: ${e.message}`);
mapper.onmessage = ({ data: m }) => {
  if (m.type === "error") fail(`map: ${m.message}`);
  else if (m.type === "map" && (mode === "camera" || mode === "demo")) onMap(m); // a late one would replace the map being kept
};
const detect = new Worker(new URL("./detect-worker.js", import.meta.url), { type: "module" });
detect.onerror = (e) => fail(`detector: ${e.message}`);
detect.onmessage = ({ data: m }) => {
  if (m.type === "loaded") {
    detector = m;
    $("model-state").textContent = `${T.loaded} (${m.backend === "webgpu" ? "GPU" : "CPU"})`;
    $("model-get").hidden = true;
    $("b-start").disabled = false;
  } else if (m.type === "boxes") {
    timing.detect = smooth(timing.detect, m.ms);
    const { width, height } = phone.rig ?? {};
    if (m.t === looking && mode) onBoxes(m.t, m.boxes.map((v, i) => v * (i % 2 ? height : width)));
    if (m.t === looking) looking = null;
  } else if (m.type === "error") {
    looking = null;
    fail(`detector: ${m.message}`);
    if (m.during === "load") modelMissing();
  }
};

// ---------------------------------------------------------------- the detector's model

const shotWorker = new Worker(new URL("./shot-worker.js", import.meta.url), { type: "module" }), compressing = new Map();
let shotId = 0;
shotWorker.onmessage = ({ data: { id, blob } }) => {
  compressing.get(id)?.(blob);
  compressing.delete(id);
};
shotWorker.onerror = (e) => {
  for (const done of compressing.values()) done(null);
  compressing.clear();
  fail(`pictures: ${e.message ?? "the worker did not start"}`);
};

/** The picture as it is now, as a JPEG (a promise). */
function compress(picture) {
  const id = shotId++, done = new Promise((resolve) => compressing.set(id, resolve));
  createImageBitmap(picture).then((image) => shotWorker.postMessage({ id, image }, [image]), () => {
    compressing.get(id)?.(null);
    compressing.delete(id);
  });
  return done;
}

function modelMissing() {
  $("model-state").textContent = T.missing;
  $("model-get").hidden = false;
  for (const id of ["b-model", "b-model-file"]) $(id).disabled = false;
}

function useModel(buffer) {
  $("model-state").textContent = T.loading;
  detect.postMessage({ type: "load", model: buffer }, [buffer]);
}

async function cachedModel() {
  const hit = await (await caches.open("visloc-store")).match(MODEL.url).catch(() => null);
  return hit ? hit.arrayBuffer() : null;
}

async function downloadModel() {
  $("error").textContent = "";
  for (const id of ["b-model", "b-model-file"]) $(id).disabled = true;
  try {
    const response = await fetch(MODEL.url, { referrerPolicy: "no-referrer", credentials: "omit" });
    if (!response.ok) throw new Error(`Hugging Face: ${response.status}`);
    const chunks = [];
    let got = 0;
    for (const reader = response.body.getReader(); ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      $("model-state").textContent = `${Math.min(99, Math.round((100 * got) / MODEL.bytes))} %`;
    }
    const buffer = await new Blob(chunks).arrayBuffer();
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hash !== MODEL.sha256) throw new Error("the model file is not the expected one");
    await (await caches.open("visloc-store")).put(MODEL.url, new Response(buffer.slice(0))).catch(() => {});
    useModel(buffer);
  } catch (err) {
    fail(String(err.message ?? err));
    modelMissing();
  }
}

// ---------------------------------------------------------------- tracking and mapping

const phone = new PhoneVio(video, {
  onError: fail,
  onSession(rig) {
    mapper.postMessage({ type: "start", rig, minViews: MIN_VIEWS });
    pictures = new Map();
    shots = new Map();
    contents.clear();
    taken = [];
    map = { faces: [], products: [] };
    walk = [];
    looking = found = null;
    lastLook = -Infinity;
    resets = 0;
    view.reset();
    count();
    status(mode === "demo" ? "" : T.still);
  },
  onFrame(t) {
    if (looking !== null || performance.now() - lastLook < DETECT_EVERY) return;
    lookedFrom = phone.cameraNow()?.q ?? null;
    looking = t;
    lastLook = performance.now();
    look(t);
  },
  onResult(m) {
    timing.vio = smooth(timing.vio, m.ms);
    const ok = posed(m.status);
    // The mapper gets a copy: the overlay goes on using this result.
    mapper.postMessage({ type: "frame", t: m.t, camera: ok ? m.camera : null, trackIds: m.trackIds, trackXY: m.trackXY, resets: m.resets });
    if (m.resets !== resets) status(T.lost);
    else if (!ok) status(mode === "demo" ? "" : T.still);
    else if (!map.products.length) status(mode === "demo" ? "" : !found ? T.first : found.boxes.length ? T.walk : T.none);
    else status("");
    resets = m.resets;
  },
  onEnd: finish,
});

/** Takes the picture on screen, and its boxes from the detector (or the
 * demo's, which come as late as a phone's would). */
async function look(t) {
  const frame = phone.demoFrame;
  const scale = Math.min(1, DETECT_SIDE / Math.min(video.videoWidth, video.videoHeight));
  const size = { resizeWidth: Math.round(video.videoWidth * scale), resizeHeight: Math.round(video.videoHeight * scale) };
  const image = await createImageBitmap(video, size);
  if (looking !== t) return image.close();
  picture?.close();
  picture = image;
  if (detector) {
    const copy = await createImageBitmap(image);
    detect.postMessage({ type: "detect", t, image: copy }, [copy]);
  } else {
    setTimeout(() => {
      if (looking !== t) return;
      looking = null;
      if (mode === "demo") onBoxes(t, Float32Array.from(demoData.boxes[frame] ?? [], (v) => v / 2));
    }, 300);
  }
}

function onBoxes(t, boxes) {
  found = { boxes, q: lookedFrom };
  // Every product's own picture is kept, small, not the frame.
  const n = boxes.length / 4, k = picture.width / phone.rig.width;
  const sheet = document.createElement("canvas");
  [sheet.width, sheet.height] = [CELL[0] * Math.max(1, n), CELL[1]];
  const context = sheet.getContext("2d");
  const sizes = [];
  for (let i = 0; i < n; i++) {
    const [x0, y0, x1, y1] = boxes.subarray(4 * i, 4 * i + 4).map((v) => v * k);
    context.drawImage(picture, x0, y0, x1 - x0, y1 - y0, CELL[0] * i, 0, ...CELL);
    sizes.push((x1 - x0) * (y1 - y0));
  }
  pictures.set(t, { sheet, sizes });
  shots.set(t, { blob: compress(picture), boxes: boxes.map((v) => v * k) });
  mapper.postMessage({ type: "boxes", t, boxes });
}

/** Lines the products up on boards: heights at which several stand. */
function boards(feet) {
  const rows = [];
  for (const z of feet.sort((a, b) => a - b)) {
    if (rows.length && z - rows.at(-1)[0] < 0.12) rows.at(-1).push(z);
    else rows.push([z]);
  }
  return rows.filter((r) => r.length >= 3).map((r) => r[r.length >> 1]);
}

function onMap(m) {
  timing.map = smooth(timing.map, m.ms);
  if (!m.taken) {
    pictures.delete(m.view);
    shots.delete(m.view);
    return;
  }
  taken.push(m.view);
  while (pictures.size > KEPT_LOOKS) pictures.delete(pictures.keys().next().value);
  const best = new Set(), recent = [...shots.keys()].slice(-3);
  for (let i = 0; i < m.products.length; i += PRODUCT) best.add(taken[m.products[i + 6]]);
  for (const t of shots.keys()) if (!best.has(t) && !recent.includes(t)) shots.delete(t);
  showMap(m, (i, best, box) => (context, x, y, w, h, shown) => {
    const look = pictures.get(taken[best]), pixels = look?.sizes[box] ?? 0;
    if (!pixels || pixels < 1.3 * shown) return 0;
    context.drawImage(look.sheet, CELL[0] * box, 0, ...CELL, x, y, w, h);
    return pixels;
  });
}

/** Shows the mapper's flat `faces` and `products`; `pictureOf(i, best, box)`
 * gives the function that draws product i. */
function showMap(m, pictureOf) {
  const products = [];
  for (let i = 0; i < m.products.length; i += PRODUCT) {
    const [face, u0, u1, v0, v1, , best, box] = m.products.subarray(i, i + PRODUCT);
    products.push({ face, u: [u0, u1], v: [v0 + CAMERA_HEIGHT, v1 + CAMERA_HEIGHT], picture: pictureOf(i / PRODUCT, best, box) });
  }
  const faces = [];
  for (let i = 0, k = 0; i < m.faces.length; i += FACE, k++) {
    const [x, y, ax, ay, u0, u1, , v1] = m.faces.subarray(i, i + FACE);
    const own = products.filter((p) => p.face === k);
    faces.push({
      origin: [x, y], along: [ax, ay],
      u: [Math.min(u0, ...own.map((p) => p.u[0])), Math.max(u1, ...own.map((p) => p.u[1]))],
      top: v1 + CAMERA_HEIGHT + 0.05, boards: boards(own.map((p) => p.v[0])),
    });
  }
  for (const p of products) {
    const f = faces[p.face], middle = (p.u[0] + p.u[1]) / 2;
    const foot = f.boards.reduce((a, b) => (Math.abs(b - p.v[0]) < Math.abs(a - p.v[0]) ? b : a), Infinity);
    p.along = f.along;
    p.at = [f.origin[0] + f.along[0] * middle, f.origin[1] + f.along[1] * middle, Math.abs(foot - p.v[0]) < 0.12 ? foot : p.v[0]];
    p.w = p.u[1] - p.u[0];
    p.h = p.v[1] - p.v[0];
  }
  map = { faces, products, raw: m };
  view.setMap(faces, products);
  count();
}

/** Every product's own picture, as sharp as it was taken. */
async function cropsOf(m) {
  const crops = [], looks = new Map(); // t -> [product, box]
  for (let i = 0; i < m.products.length; i += PRODUCT) {
    crops.push(null);
    const t = taken[m.products[i + 6]];
    looks.set(t, [...(looks.get(t) ?? []), [i / PRODUCT, m.products[i + 7]]]);
  }
  const cut = async ([t, own]) => {
    const shot = shots.get(t), blob = await shot?.blob;
    if (!blob) return;
    const whole = await createImageBitmap(blob);
    for (const [i, box] of own) {
      const [x0, y0, x1, y1] = shot.boxes.subarray(4 * box, 4 * box + 4);
      if (x1 - x0 < 4 || y1 - y0 < 4) continue;
      const c = document.createElement("canvas");
      [c.width, c.height] = [Math.round(x1 - x0), Math.round(y1 - y0)];
      c.getContext("2d").drawImage(whole, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
      crops[i] = c;
    }
    whole.close();
  };
  // Some at a time: each waits for a frame of the 3D view, and takes memory.
  const all = [...looks];
  while (all.length) await Promise.all(all.splice(0, 6).map(cut));
  return crops;
}

/** Sorts the products of the walk that has just ended. */
async function prepare() {
  const mine = map, crops = await cropsOf(map.raw);
  if (map !== mine) return false;
  map.crops = crops;
  contents.clear();
  contents.set(map, crops);
  count();
  return true;
}

/** What is on the shelves, from the one numbered `face` or the store's view. */
async function openContents(face = -1) {
  if ((mode !== "done" && mode !== "result") || !map.products.length) return;
  await preparing;
  if ((mode === "done" || mode === "result") && contents.key === map) contents.open(face);
}

/** The latest look's boxes, on the map or not, turned with the camera since. */
function drawFound(c, now, cover, left, top) {
  const { rig } = phone;
  const from = now && found.q ? quatMatrix(found.q) : null, to = from && quatMatrix(now.q);
  const place = (x, y) => {
    if (from) {
      const ray = [(x - rig.cx) / rig.fx, (y - rig.cy) / rig.fy, 1];
      const world = from.map((row) => row[0] * ray[0] + row[1] * ray[1] + row[2] * ray[2]);
      const [a, b, d] = [0, 1, 2].map((k) => to[0][k] * world[0] + to[1][k] * world[1] + to[2][k] * world[2]);
      if (d < 0.1) return null;
      [x, y] = [(rig.fx * a) / d + rig.cx, (rig.fy * b) / d + rig.cy];
    }
    return [left + (x + 0.5) * cover, top + (y + 0.5) * cover];
  };
  c.fillStyle = "#ffd23d";
  for (let i = 0; i < found.boxes.length; i += 4) {
    const [x0, y0, x1, y1] = found.boxes.subarray(i, i + 4);
    const at = place((x0 + x1) / 2, (y0 + y1) / 2);
    if (!at) continue;
    c.beginPath();
    c.arc(at[0], at[1], 3.5, 0, 7);
    c.fill();
  }
}

/** The map's products in the camera's picture: outlines on the video, and
 * which of them the phone sees. */
function drawOverlay() {
  const w = overlay.clientWidth, h = overlay.clientHeight, ratio = Math.min(2, devicePixelRatio);
  if (overlay.width !== Math.round(w * ratio) || overlay.height !== Math.round(h * ratio)) {
    overlay.width = Math.round(w * ratio);
    overlay.height = Math.round(h * ratio);
  }
  const c = overlay.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  if (!phone.rig || !video.videoWidth) return;
  const { rig } = phone, now = phone.cameraNow();
  // The video covers its element, cropped.
  const cover = Math.max(w / rig.width, h / rig.height);
  const left = (w - rig.width * cover) / 2, top = (h - rig.height * cover) / 2;
  if (!now) {
    if (found && mode !== "done") drawFound(c, now, cover, left, top);
    return;
  }
  const r = quatMatrix(now.q), p = add(now.p);
  const project = (q) => {
    const d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
    const [x, y, z] = [0, 1, 2].map((k) => r[0][k] * d[0] + r[1][k] * d[1] + r[2][k] * d[2]);
    return z > 0.1 ? [left + ((rig.fx * x) / z + rig.cx + 0.5) * cover, top + ((rig.fy * y) / z + rig.cy + 0.5) * cover] : null;
  };
  c.strokeStyle = "#3d8bff";
  c.lineWidth = 1.6;
  const seen = [];
  for (const q of map.products) {
    const [ax, ay] = q.along, middle = [q.at[0], q.at[1], q.at[2] + q.h / 2];
    const ray = middle.map((v, i) => v - p[i]), range = Math.hypot(...ray);
    if (range > 5 || (ray[1] * ax - ray[0] * ay) / range < 0.2) continue; // far, or from behind
    const center = project(middle);
    if (!center || center[0] < 0 || center[0] > w || center[1] < 0 || center[1] > h) continue;
    // Hidden by a shelf on the way?
    if (map.faces.some((f) => {
      const across = ray[1] * f.along[0] - ray[0] * f.along[1];
      if (Math.abs(across) < 1e-6) return false;
      const s = ((f.origin[1] - p[1]) * f.along[0] - (f.origin[0] - p[0]) * f.along[1]) / across;
      const hit = [0, 1, 2].map((i) => p[i] + s * ray[i]);
      const u = (hit[0] - f.origin[0]) * f.along[0] + (hit[1] - f.origin[1]) * f.along[1];
      return s > 0 && s < 0.93 && u > f.u[0] && u < f.u[1] && hit[2] < f.top;
    })) continue;
    const quad = [[-1, 0], [1, 0], [1, 1], [-1, 1]].map(([side, high]) =>
      project([q.at[0] + (ax * side * q.w) / 2, q.at[1] + (ay * side * q.w) / 2, q.at[2] + high * q.h]));
    if (quad.includes(null)) continue;
    seen.push(middle);
    c.beginPath();
    quad.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.closePath();
    c.stroke();
  }
  // A sign that the detector works, until the map has the products in view.
  if (!seen.length && found && mode !== "done") drawFound(c, now, cover, left, top);
  const forward = r.map((row) => row[2]);
  if (!walk.length || Math.hypot(p[0] - walk.at(-1)[0][0], p[1] - walk.at(-1)[0][1]) > 0.06) walk.push([p, forward]);
  view.setPhone(p, forward, mode === "done" ? [] : seen);
}

// ---------------------------------------------------------------- page

function status(text) {
  $("status").textContent = text;
  $("status").hidden = !text;
}

function count() {
  $("n-shelves").textContent = map.faces.length;
  $("n-products").textContent = (contents.key === map ? contents.map : map).products.length;
}

async function begin(kind) {
  $("error").textContent = "";
  for (const id of ["b-start", "b-demo"]) $(id).disabled = true;
  mode = kind;
  timing.vio = timing.detect = timing.map = 0;
  try {
    if (kind === "camera") await phone.startCamera();
    else {
      demoData ??= await (await fetch("demo/store.json")).json();
      await phone.startDemo(demoData, "demo/store.mp4");
    }
    document.body.classList.add("running");
    $("b-stop").textContent = T.stop;
    follow();
  } catch (err) {
    end();
    fail(String(err.message ?? err));
  }
}

/** A finished walk: `kept` as `keepable` gives it, and its products' pictures. */
function showKept(kept, crops) {
  mode = "result";
  view.reset();
  showMap({ faces: Float64Array.from(kept.faces), products: Float64Array.from(kept.products) }, (i) => (context, x, y, w, h, shown) => {
    if (shown || !crops[i]) return 0;
    context.drawImage(crops[i], x, y, w, h);
    return 1;
  });
  view.number();
  contents.clear();
  map.crops = crops;
  contents.set(map, crops, kept);
  count();
  walk = kept.walk;
  for (const [p, forward] of walk) view.setPhone(p, forward, []);
  status("");
  $("b-stop").textContent = T.back;
  document.body.classList.add("running", "result");
  $("b-contents").hidden = false;
  follow();
}

/** The demo's last screen, as tools/record_result.mjs kept it. */
async function showResult() {
  $("error").textContent = "";
  try {
    const get = (file) => fetch(`demo/${file}`).then((r) => (r.ok ? r : Promise.reject(new Error(`${file}: ${r.status}`))));
    const [kept, sheet] = await Promise.all([
      get("result.json").then((r) => r.json()),
      get("result.jpg").then((r) => r.blob()).then((b) => createImageBitmap(b)),
    ]);
    if (mode) return;
    const columns = sheet.width / SHEET[0];
    showKept(kept, kept.pictured.map((pictured, i) => {
      if (!pictured) return null;
      const c = document.createElement("canvas");
      [c.width, c.height] = SHEET;
      c.getContext("2d").drawImage(sheet, SHEET[0] * (i % columns), SHEET[1] * Math.floor(i / columns), ...SHEET, 0, 0, ...SHEET);
      return c;
    }));
  } catch (err) {
    mode = null;
    fail(String(err.message ?? err));
  }
}

/** What is known of the walk on screen, for showKept. */
function keepable() {
  const { faces, products } = map.raw, groups = map.products.map(() => -1);
  for (const p of contents.map.products) groups[p.id] = p.group;
  return { faces: [...faces], products: [...products], groups, walk, words: contents.words };
}

// ---------------------------------------------------------------- kept walks

/** Keeps the walk that has just ended; of demo walks, only the last. */
async function keepWalk(demo) {
  try {
    const at = Date.now(), id = demo ? "demo" : `${at}`;
    await walks.add({ id, at, name: demo ? T.demoWalk : "", ...keepable(), ...contents.edits(), shelves: map.faces.length, count: contents.map.products.length }, map.crops);
    keptId = id;
  } catch (err) {
    fail(`${T.notKept} (${err?.message ?? err})`);
  }
  await listWalks();
}

async function listWalks() {
  const all = await walks.list().catch(() => []);
  $("walks").hidden = !all.length;
  $("walk-list").replaceChildren(...all.map((w) => {
    const when = new Date(w.at).toLocaleString(document.documentElement.lang, { dateStyle: "medium", timeStyle: "short" });
    const make = (tag, props) => Object.assign(document.createElement(tag), props);
    const name = make("input", { value: w.name, placeholder: T.walkName, onchange: () => walks.change(w.id, { name: name.value.trim() }).catch((err) => fail(String(err?.message ?? err))) });
    name.setAttribute("aria-label", T.walkName);
    const row = make("div", { className: "walk" }), buttons = make("div", { className: "row" });
    buttons.append(
      make("button", { textContent: T.open, onclick: () => openWalk(w.id) }),
      make("button", { textContent: T.remove, onclick: async () => {
        if (!confirm(T.sure(name.value || when))) return;
        await walks.remove(w.id).catch((err) => fail(String(err?.message ?? err)));
        listWalks();
      } }),
    );
    row.append(name, make("small", { textContent: `${when} · ${w.shelves} ${T.shelves} · ${w.count} ${T.products}${w.sales ? ` · ${T.withSales}` : ""}` }), buttons);
    return row;
  }));
}

async function openWalk(id) {
  if (mode) return;
  $("error").textContent = "";
  try {
    const kept = (await walks.list()).find((w) => w.id === id), crops = await walks.pictures(id);
    if (mode) return;
    showKept(kept, crops);
    keptId = id;
  } catch (err) {
    end();
    fail(String(err?.message ?? err));
  }
}

/** Names and sales are kept as they are given. */
contents.onChange = () => {
  if (keptId) walks.change(keptId, contents.edits()).catch((err) => fail(`${T.notKept} (${err?.message ?? err})`));
};

/** For tools/record_result.mjs: the map, its contents and a sheet of its
 * pictures, once the names are read. */
window.demoResult = () => {
  if (mode !== "done" || contents.key !== map || contents.progress || !contents.words.length) return null;
  const columns = 20, sheet = document.createElement("canvas");
  [sheet.width, sheet.height] = [SHEET[0] * columns, SHEET[1] * Math.ceil(map.products.length / columns)];
  const context = sheet.getContext("2d");
  map.crops.forEach((c, i) => c && context.drawImage(c, SHEET[0] * (i % columns), SHEET[1] * Math.floor(i / columns), ...SHEET));
  const result = { ...keepable(), pictured: map.crops.map((c) => (c ? 1 : 0)) };
  return { result, sheet: sheet.toDataURL("image/jpeg", 0.75) };
};

/** Stops looking, and keeps the map on screen. */
function finish() {
  if (mode !== "camera" && mode !== "demo") return;
  if (!map.products.length) return end();
  const demo = mode === "demo";
  mode = "done";
  looking = null;
  phone.stop();
  status("");
  $("b-stop").textContent = T.back;
  $("b-contents").hidden = false;
  document.body.classList.add("result");
  view.number();
  follow();
  preparing = prepare().then((ready) => ready && keepWalk(demo)).catch((err) => fail(String(err?.message ?? err))).finally(() => (preparing = null));
}

async function end() {
  mode = null;
  looking = null;
  phone.stop();
  $("contents").hidden = true;
  $("b-contents").hidden = true;
  document.body.classList.remove("running", "result");
  status("");
  const buttons = ["b-start", "b-demo", "b-result"];
  for (const id of buttons) $(id).disabled = true;
  await preparing; // a walk being kept needs its map
  if (mode) return;
  keptId = null;
  contents.clear();
  for (const id of buttons) $(id).disabled = false;
  $("b-start").disabled = !detector;
  listWalks();
}

function follow() {
  view.follow = true;
  $("b-follow").hidden = true;
}

function save() {
  const round = (v) => Math.round(v * 1000) / 1000;
  const doc = {
    units: "metres, z up; the floor is taken 1.45 m below the phone's start",
    shelves: map.faces.map((f) => ({ origin: f.origin.map(round), along: f.along.map(round), from: round(f.u[0]), to: round(f.u[1]), top: round(f.top) })),
    products: map.products.map((p) => ({ shelf: p.face, foot: p.at.map(round), width: round(p.w), height: round(p.h) })),
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(doc)], { type: "application/json" }));
  link.download = "store_map.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

let last = performance.now(), nextStats = 0;
function loop(now) {
  requestAnimationFrame(loop);
  if (!mode) return;
  const dt = Math.min(0.1, (now - last) / 1000);
  if (now - last < 14) return;
  last = now;
  if (mode !== "result") drawOverlay();
  view.render(dt, mode === "done" || mode === "result" ? 0.35 : 0);
  if (now > nextStats) {
    nextStats = now + 500;
    const ms = (v) => (v ? v.toFixed(0) : "–");
    $("stats").textContent = `VIO ${ms(timing.vio)} ms · ${detector ? `${detector.backend === "webgpu" ? "GPU" : "CPU"} ${ms(timing.detect)} ms · ` : ""}map ${ms(timing.map)} ms · ${found ? found.boxes.length / 4 : 0} boxes`;
  }
}
requestAnimationFrame(loop);

// ?speed=0.5 limits the demo's speed; ?result opens its result.
const query = new URLSearchParams(location.search);
phone.speed = Number(query.get("speed")) || 1;
if (query.has("result")) showResult();

$("b-start").onclick = () => begin("camera");
$("b-demo").onclick = () => begin("demo");
$("b-result").onclick = showResult;
$("b-stop").onclick = () => (mode === "camera" || mode === "demo" ? finish() : end());
$("b-contents").onclick = () => openContents();
$("b-follow").onclick = follow;
$("b-save").onclick = save;
$("b-model").onclick = downloadModel;
$("b-model-file").onclick = () => $("model-file").click();
$("model-file").onchange = async (e) => e.target.files[0] && useModel(await e.target.files[0].arrayBuffer());
document.addEventListener("visibilitychange", () => document.hidden && mode === "camera" && finish());

modelMissing();
phone.load().catch((err) => fail(String(err.message ?? err)));
cachedModel().then((buffer) => buffer && useModel(buffer), () => {});
listWalks();
