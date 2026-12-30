// A store's shelves and products in 3D while you walk through it: the VIO
// (phone.js) gives poses and tracks, the detector (detect-worker.js) product
// boxes of a frame now and then, the mapper (map-worker.js) joins them, and
// view.js draws the map, coverage.js says what is on it already; shelf.js shows what is on the shelves; walks.js keeps
// finished walks in the browser. Nothing leaves the phone.
import { PhoneVio, posed, sighted, quatMatrix } from "./phone.js";
import { StoreView, CELL } from "./view.js";
import { Contents } from "./shelf.js";
import * as walks from "./walks.js";
import { attempts, gpuProblem } from "./attempts.js";
import { MOVED, covered, hint, spread } from "./coverage.js";

const $ = (id) => document.getElementById(id);
const CAMERA_HEIGHT = 1.45; // m, of the phone at the start: only places the drawn floor
const DETECT_EVERY = 330; // ms, at least, between looks of the detector
const DETECT_SIDE = 960; // px, short side of the picture it gets
const MIN_VIEWS = 2;
const SHEET = [96, 144]; // px, a product's picture in demo/result.jpg
const KEPT_LOOKS = 45; // the last 15 s, for products mapped later
const FACE = 9, PRODUCT = 8; // numbers per item (src/lib.rs)
const HUB = "https://huggingface.co/chistopat/sku110k-yolo11-object-detector/resolve/ee1b8ac34eb3b68969ffa8165e50c43457fe4e35/weights/";
const MODELS = {
  gpu: { url: `${HUB}sku110k-yolo11-s640.onnx`, sha256: "e8bc019d4241cf9486c4b6aaf50d51b652b3a0d641fce1189fbba12136794cd1", bytes: 37927819 },
  // A third of the time, half the memory, and nearly as good (docs/store_map.md).
  cpu: { url: `${HUB}sku110k-yolo11-n640.onnx`, sha256: "5810269bf9687ca93b0d4e1bc91cb83ac4311cd48d91c4f6091777721ba083c5", bytes: 10604121 },
};
const SLOW = 1000; // ms a picture, beyond which one has to walk slower

const TEXT = {
  en: {
    title: "Store map", lead: "Walk along the shelves with your phone: the shelves and products appear in 3D. No picture leaves the phone.",
    own: "Film shelves", firstTime: (mb) => `The first time it loads ${mb} MB (Wi-Fi is best).`, licence: "The product detector is for non-commercial use only.",
    howTitle: "How to film", how1: "Stand 1 to 1.5 m from the shelf", how1why: "Hold the phone upright, with the products in the picture.", how2: "Walk slowly sideways along it", how2why: "Products get their place only when you move.", how3: "Yellow dots become blue frames", how3why: "Blue: on the map. The screen says when a shelf is done.",
    preparing: "Getting ready…", begin: "Start filming", access: "Allow the camera and the motion sensors when asked.", reload: "Load again", technical: "Technical details", example: "Example",
    slow: (s) => `Slow on this phone: ${s} s a picture. Walk slower than usual.`,
    killedGpu: "The page stopped last time: it probably needed too much memory. It now works in a lighter way. Please try again.", killed: "The page stopped last time: it probably needed too much memory. Close other tabs and apps, then try again.",
    problems: { motion: "The motion sensors were not allowed. Reload the page, start again and press Allow.", camera: "The camera was not allowed. Allow it for this site in the browser's settings, then try again.", none: "No motion sensors here: open this page on a phone.", network: "Loading failed. Check the connection and try again." },
    empty: "Too little was seen for a map", lackBoxes: ["Products were found", "Point at shelves with products, 1 to 1.5 m away"], lackMoved: ["You moved enough", "Walk two or three steps sideways along the shelf"], lackPlaced: "Show the same products for longer: walk slowly", retry: "Film again", onMap: "On the map",
    missing: "Not loaded yet", terms: "Product detector: chistopat/sku110k-yolo11-object-detector, from Hugging Face, kept in the browser. Trained on SKU-110K: for non-commercial use only.",
    file: "Use my own .onnx", loading: "Loading…", loaded: "Ready", demo: "Replay it", result: "See the result",
    demoNote: "A virtual store with real product photos (SKUs_on_shelves_PL, CC BY 4.0).", permission: "Ask the store before you film.",
    still: "Hold still for a moment…", walk: "Yellow products are not on the map yet: walk slowly sideways", none: "No product in view: point at a shelf, 1 to 1.5 m away", first: "Looking for products…", lost: "Lost track of where you are. Go back to where you just were, point at the shelf, and hold still",
    shelfDone: "✓ This part is done. Walk on, or press Finish",
    shelves: "shelves", products: "products", stop: "Finish", back: "Back", save: "Export",
    keeping: "Keeping…", walks: "Kept walks", walksNote: "Kept in this browser only, with names and sales. Clearing the browser's data removes them.", walkName: "name, e.g. the store", open: "Open", remove: "Delete", withSales: "with sales", demoWalk: "Demo",
    sure: (name) => `Delete "${name}" from this device?`, notKept: "The walk could not be kept on this device", contents: "On the shelves", follow: "Follow",
  },
  ja: {
    title: "店舗3Dマップ", lead: "スマホを持って棚に沿って歩くと、棚と商品が3Dで現れます。映像はスマホの外に送りません。",
    own: "棚を撮る", firstTime: (mb) => `初回だけ${mb} MBを読み込みます（Wi-Fi推奨）。`, licence: "商品検出モデルは非商用利用に限られます。",
    howTitle: "撮り方", how1: "棚から1〜1.5 m離れる", how1why: "スマホを立てて持ち、商品を画面に入れます。", how2: "棚に沿ってゆっくり横に歩く", how2why: "動くと、商品の位置がわかります。", how3: "黄色の点が青い枠になればOK", how3why: "青い枠は地図に載った商品です。棚が終わったことも画面でお知らせします。",
    preparing: "準備中…", begin: "撮影を始める", access: "カメラと動きセンサーの使用を聞かれたら「許可」を押してください。", reload: "もう一度読み込む", technical: "技術情報", example: "例を見る",
    slow: (s) => `このスマホでは計算に時間がかかります（1枚${s}秒）。いつもよりゆっくり歩いてください。`,
    killedGpu: "前回は途中で止まりました。メモリ不足と思われるので、軽い方法に切り替えました。もう一度お試しください。", killed: "前回は途中で止まりました。メモリ不足と思われます。ほかのタブやアプリを閉じて、もう一度お試しください。",
    problems: { motion: "動きセンサーが許可されませんでした。ページを開き直し、もう一度始めて「許可」を押してください。", camera: "カメラが許可されませんでした。ブラウザの設定でこのサイトのカメラを許可してから、もう一度お試しください。", none: "動きセンサーが見つかりません。スマホでこのページを開いてください。", network: "読み込めませんでした。通信を確かめて、もう一度お試しください。" },
    empty: "地図を作るには、映った範囲が足りませんでした", lackBoxes: ["商品は見つかっています", "商品のある棚を、1〜1.5 m離れて映す"], lackMoved: ["動きは足りています", "棚に沿って横に2〜3歩歩く"], lackPlaced: "同じ商品を長めに映す：ゆっくり歩く", retry: "撮り直す", onMap: "地図に載った商品",
    missing: "まだ読み込んでいません", terms: "商品検出モデル：chistopat/sku110k-yolo11-object-detector。Hugging Faceから読み込み、ブラウザに保存します。SKU-110Kで学習されたモデルで、非商用利用に限られます。",
    file: "手元の .onnx を使う", loading: "読み込み中…", loaded: "準備完了", demo: "過程を見る", result: "結果を見る",
    demoNote: "実物の商品写真を並べた仮想店舗です（SKUs_on_shelves_PL, CC BY 4.0）。", permission: "店内で撮る前に、お店の許可を取ってください。",
    still: "そのまま少し静止…", walk: "黄色の商品はまだです。棚に沿ってゆっくり横に歩いてください", none: "商品が映っていません。1〜1.5 m離れて棚に向けてください", first: "商品を探しています…", lost: "位置を見失いました。さっきの場所に戻り、棚を映して、少し静止してください",
    shelfDone: "✓ ここはOK。先へ進むか「完成」を押してください",
    shelves: "棚", products: "商品", stop: "完成", back: "戻る", save: "書き出す",
    keeping: "保存中…", walks: "保存した計測", walksNote: "このブラウザの中だけに、商品名や売上も含めて保存しています。ブラウザのデータを消すと、これも消えます。", walkName: "名前（店名など）", open: "開く", remove: "削除", withSales: "売上あり", demoWalk: "デモ",
    sure: (name) => `「${name}」をこの端末から削除しますか？`, notKept: "計測をこの端末に保存できませんでした", contents: "棚の中身", follow: "追従",
  },
};
const T = TEXT[navigator.language?.startsWith("ja") ? "ja" : "en"];
document.documentElement.lang = T === TEXT.ja ? "ja" : "en";
for (const el of document.querySelectorAll("[data-t]")) el.textContent = T[el.dataset.t];
for (const el of document.querySelectorAll("[data-label]")) el.setAttribute("aria-label", T[el.dataset.label]);
document.title = `${T.title} · visloc-rs`;

// ?gpu tries the GPU where it is known to be too much, ?cpu does without it.
const query = new URLSearchParams(location.search);
const tries = attempts("store");

const video = $("video"), overlay = $("overlay");
const view = new StoreView($("map"));
view.onManual = () => ($("b-follow").hidden = false);
view.onTap = (face) => openContents(face);
const contents = new Contents($("contents"), (message) => fail(message));
let mode = null; // "camera", "demo", "done", "result"
let detector = null; // { backend, ms } once a model is loaded
let getting = false; // it is being loaded
let looking = null; // t of the frame at the detector
let lastLook = -Infinity;
let demoData = null;
let pictures = new Map(); // t -> { sheet, sizes }: the products of a look, one CELL each
let shots = new Map(); // t -> { blob, boxes }: whole pictures (JPEG) that show a product best, and their boxes
let taken = []; // t of the detections in the map, which the mapper's views index
let found = null; // { t, boxes, q }: the latest look, and the camera's attitude then
let looks = 0; // pictures searched
let seenProducts = false; // in any of them
let cover = []; // { on, of } of the last two: how much of them is on the map
const poses = new Map(); // t -> the camera of the last frames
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

/** What went wrong, in words that say what to do; the rest as it came. */
const fail = (message) => {
  console.error(message);
  const known = /motion sensor access/.test(message) ? "motion" : /NotAllowed|Permission denied|not allowed by the user/i.test(message) ? "camera" : /no motion sensor data/.test(message) ? "none" : /Failed to fetch|Load failed|NetworkError|Hugging Face/i.test(message) ? "network" : null;
  $("error").textContent = known ? T.problems[known] : message;
  $("error").scrollIntoView({ block: "center" });
};
const words = (err) => (err?.name === "NotAllowedError" ? `NotAllowed: ${err.message}` : String(err?.message ?? err));
const mapper = new Worker(new URL("./map-worker.js", import.meta.url), { type: "module" });
mapper.onerror = (e) => fail(`map: ${e.message}`);
mapper.onmessage = ({ data: m }) => {
  if (m.type === "error") fail(`map: ${m.message}`);
  else if (m.type === "map" && (mode === "camera" || mode === "demo")) onMap(m); // a late one would replace the map being kept
};
let detect = null; // detect-worker.js, once somebody wants to film
let wanted = null; // { backend, reason: why not the GPU }

function detectWorker() {
  detect?.terminate(); // gives back its memory
  detect = new Worker(new URL("./detect-worker.js", import.meta.url), { type: "module" });
  detect.onerror = (e) => lost(e.message || "the worker did not load");
  detect.onmessage = ({ data: m }) => {
    if (m.type === "loaded") {
      tries.over();
      detector = { ...wanted, ms: m.ms };
      $("model-state").textContent = `${T.loaded} (${detector.backend.toUpperCase()}, ${Math.round(m.ms)} ms${detector.reason ? `, GPU: ${detector.reason}` : ""})`;
      $("model-slow").textContent = m.ms > SLOW ? T.slow((m.ms / 1000).toFixed(1)) : "";
      ready(1);
    } else if (m.type === "boxes") {
      timing.detect = smooth(timing.detect, m.ms);
      const { width, height } = phone.rig ?? {};
      if (m.t === looking && mode) onBoxes(m.t, m.boxes.map((v, i) => v * (i % 2 ? height : width)));
      if (m.t === looking) looking = null;
    } else if (m.type === "error") {
      looking = null;
      if (m.during === "load") lost(m.message);
      else fail(`detector: ${m.message}`);
    }
  };
}

/** Ends the detector, which holds most of the page's memory. The next film
 * loads it again, from the browser's cache. */
function dropDetector() {
  detect?.terminate();
  detect = detector = null;
  modelMissing();
}

/** The detector did not load: on the CPU instead, if that was the GPU. */
function lost(message) {
  tries.over();
  dropDetector();
  if (wanted?.backend === "gpu") {
    console.warn(`gpu: ${message}`);
    wanted = { backend: "cpu", reason: message.slice(0, 120) };
    getModel();
    return;
  }
  fail(`detector: ${message}`);
  $("b-model").hidden = false;
}

// ---------------------------------------------------------------- the detector's file

/** How far the detector's loading is, 0 to 1, or null if nobody asked yet or
 * it failed. Its button starts the camera only from a tap of its own: phones
 * ask for the motion sensors only then. */
function ready(part) {
  $("b-start").disabled = !detector;
  $("b-start").textContent = detector ? T.begin : part > 0 && part < 1 ? `${T.preparing} ${Math.floor(100 * part)}%` : T.preparing;
  $("got").hidden = !!detector;
  if (detector) $("first-time").hidden = true;
  $("got").value = part ?? 0;
  getting = part !== null;
}

function modelMissing() {
  $("model-state").textContent = T.missing;
  ready(null);
}

async function useModel(buffer) {
  $("model-state").textContent = T.loading;
  $("b-model").hidden = true;
  ready(1);
  wanted ??= await backend();
  tries.begin(wanted.backend, "load");
  detectWorker();
  detect.postMessage({ type: "load", model: buffer, backend: wanted.backend }, [buffer]);
}

async function backend() {
  if (query.has("gpu")) tries.gpuAllowed();
  const reason = query.has("cpu") ? "not wanted" : await gpuProblem(navigator, tries, query.has("gpu"), false);
  return { backend: reason ? "cpu" : "gpu", reason };
}

/** Loads the detector, from the browser's cache or else from Hugging Face. */
async function getModel() {
  $("error").textContent = "";
  $("b-model").hidden = true;
  ready(0);
  try {
    wanted ??= await backend();
    const model = MODELS[wanted.backend], cache = await caches.open("visloc-store").catch(() => null);
    const hit = await cache?.match(model.url).catch(() => null);
    if (hit) return await useModel(await hit.arrayBuffer());
    // Only the one in use is kept.
    for (const other of Object.values(MODELS)) if (other !== model) await cache?.delete(other.url).catch(() => {});
    const response = await fetch(model.url, { referrerPolicy: "no-referrer", credentials: "omit" });
    if (!response.ok) throw new Error(`Hugging Face: ${response.status}`);
    // Written straight to its place: several copies at once are too much for a phone.
    const bytes = new Uint8Array(model.bytes);
    let got = 0;
    for (const reader = response.body.getReader(); ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > bytes.length) throw new Error("the model file is not the expected one");
      bytes.set(value, got);
      got += value.length;
      ready(Math.min(0.99, got / model.bytes));
    }
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hash !== model.sha256) throw new Error("the model file is not the expected one");
    await cache?.put(model.url, new Response(bytes)).catch(() => {});
    await useModel(bytes.buffer);
  } catch (err) {
    fail(words(err));
    modelMissing();
    $("b-model").hidden = false;
  }
}

/** Whether the next film needs no download: then nothing is said about one. */
async function haveModel() {
  wanted ??= await backend();
  $("first-time").textContent = T.firstTime(Math.round(MODELS[wanted.backend].bytes / 1e6));
  const cache = await caches.open("visloc-store");
  if (await cache.match(MODELS[wanted.backend].url)) $("first-time").hidden = true;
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
    looks = 0;
    seenProducts = false;
    cover = [];
    poses.clear();
    lastLook = -Infinity;
    resets = 0;
    view.reset();
    count();
    status(mode === "demo" ? "" : T.still);
  },
  onFrame(t) {
    if (looking !== null || performance.now() - lastLook < DETECT_EVERY || !sighted(phone.latest?.status)) return;
    lookedFrom = phone.cameraNow()?.q ?? null;
    looking = t;
    lastLook = performance.now();
    look(t);
  },
  onResult(m) {
    timing.vio = smooth(timing.vio, m.ms);
    // Without anything in view the pose soon drifts away: no products from there.
    const ok = sighted(m.status);
    if (ok) poses.set(m.t, Array.from(m.camera));
    if (poses.size > 150) poses.delete(poses.keys().next().value);
    // The mapper gets a copy: the overlay goes on using this result.
    mapper.postMessage({ type: "frame", t: m.t, camera: ok ? m.camera : null, trackIds: m.trackIds, trackXY: m.trackXY, resets: m.resets });
    if (mode === "demo") status(""); // its walk follows nobody
    else if (!posed(m.status)) status(m.resets ? T.lost : T.still);
    else status(T[hint({ looks, boxes: found?.boxes.length ?? 0, share: cover.length < 2 ? 0 : Math.min(...cover.map((c) => c.on / c.of)) })]);
  },
  onEnd: finish,
});
// Walks with a phone in the hand: of 11 real ones, the default made one run away.
phone.gyroJitterPower = 1;
// A blank wall or a hand before the camera: the motion sensors alone are 0.2 m
// off after 1 s, 0.4 m after 2 and metres after 5 (docs/store_map.md).
phone.maxBlind = 1.5;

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
  found = { t, boxes, q: lookedFrom };
  looks++;
  seenProducts ||= boxes.length > 0;
  if (!boxes.length) cover = [];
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
  const whole = document.createElement("canvas");
  [whole.width, whole.height] = [picture.width, picture.height];
  whole.getContext("2d").drawImage(picture, 0, 0);
  const blob = new Promise((resolve) => whole.toBlob((made) => {
    whole.width = whole.height = 0; // iPhones free a canvas late, and allow only so many
    resolve(made);
  }, "image/jpeg", 0.88));
  shots.set(t, { blob, boxes: boxes.map((v) => v * k) });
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
  judge(m.view);
}

/** How much of the look at frame t is on the map now. */
function judge(t) {
  const camera = poses.get(t);
  if (!camera || found?.t !== t || !found.boxes.length) return;
  camera[6] += CAMERA_HEIGHT;
  poses.delete(t);
  const products = map.products.map((p) => ({ middle: [p.at[0], p.at[1], p.at[2] + p.h / 2], along: p.along }));
  cover = [...cover.slice(-1), covered(found.boxes, products, camera, phone.rig)];
  count();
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

/** The latest look's boxes, turned with the camera since, but for those with a
 * product of the map, `frames` ([x0, y0, x1, y1] each), in them. */
function drawFound(c, now, cover, left, top, frames = []) {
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
    if (!at || frames.some(([a, b, d, e]) => at[0] > a && at[0] < d && at[1] > b && at[1] < e)) continue;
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
  const seen = [], frames = [];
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
    const [xs, ys] = [0, 1].map((k) => quad.map((v) => v[k]));
    frames.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
    c.beginPath();
    quad.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.closePath();
    c.stroke();
  }
  if (found && mode !== "done") drawFound(c, now, cover, left, top, frames);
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
  const now = cover.at(-1), done = cover.length > 1 && hint({ looks, boxes: 1, share: Math.min(...cover.map((c) => c.on / c.of)) }) === "shelfDone";
  $("now").hidden = !now;
  if (now) $("now").textContent = `${T.onMap} ${now.on}/${now.of}${done ? " ✓" : ""}`;
  $("now").classList.toggle("ok", done);
  $("b-stop").classList.toggle("main", done && mode === "camera");
}

async function begin(kind) {
  $("error").textContent = "";
  for (const id of ["b-start", "b-demo"]) $(id).disabled = true;
  mode = kind;
  document.body.classList.remove("empty");
  document.body.classList.toggle("own", kind === "camera");
  timing.vio = timing.detect = timing.map = 0;
  try {
    if (detector) tries.begin(detector.backend, "film");
    if (kind === "camera") await phone.startCamera();
    else {
      demoData ??= await (await fetch("demo/store.json")).json();
      await phone.startDemo(demoData, "demo/store.mp4");
    }
    document.body.classList.add("running");
    $("b-stop").textContent = T.stop;
    $("killed").textContent = "";
    follow();
  } catch (err) {
    end();
    fail(words(err));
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

/** Says so while a walk is being kept: a page closed now would lose it. */
function keeping(now) {
  $("b-contents").disabled = now;
  $("b-contents").textContent = now ? T.keeping : T.contents;
}

/** Stops looking, and keeps the map on screen. */
function finish() {
  if (mode !== "camera" && mode !== "demo") return;
  tries.over();
  if (!map.products.length) return mode === "camera" ? failed() : end();
  const demo = mode === "demo";
  mode = "done";
  looking = null;
  phone.stop();
  dropDetector(); // reading the names takes memory too
  status("");
  count();
  $("b-stop").textContent = T.back;
  $("b-contents").hidden = false;
  document.body.classList.add("result");
  view.number();
  follow();
  keeping(true);
  preparing = prepare().then((ready) => ready && keepWalk(demo)).catch((err) => fail(String(err?.message ?? err))).finally(() => {
    preparing = null;
    keeping(false);
  });
}

/** No map came out: what was seen, and what to do otherwise. */
function failed() {
  mode = "failed";
  looking = null;
  phone.stop();
  status("");
  $("b-stop").textContent = T.back;
  document.body.classList.add("result", "empty");
  const moved = spread(walk.map(([p]) => p)) >= MOVED, item = (ok, text) => {
    const li = document.createElement("li");
    li.dataset.sign = ok ? "✓" : "→";
    li.classList.toggle("ok", ok);
    li.textContent = text;
    return li;
  };
  $("lacks").replaceChildren(item(seenProducts, T.lackBoxes[seenProducts ? 0 : 1]), item(moved, T.lackMoved[moved ? 0 : 1]), ...(seenProducts && moved ? [item(false, T.lackPlaced)] : []));
}

async function end() {
  mode = null;
  looking = null;
  phone.stop();
  tries.over();
  $("contents").hidden = true;
  $("b-contents").hidden = true;
  document.body.classList.remove("running", "result", "empty", "own");
  status("");
  const buttons = ["b-own", "b-demo", "b-result"];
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
  if (mode === "failed") return;
  if (mode !== "result") drawOverlay();
  view.render(dt, mode === "done" || mode === "result" ? 0.35 : 0);
  if (now > nextStats) {
    nextStats = now + 500;
    const ms = (v) => (v ? v.toFixed(0) : "–");
    $("stats").textContent = `VIO ${ms(timing.vio)} ms · ${detector ? `${detector.backend.toUpperCase()} ${ms(timing.detect)} ms · ` : ""}map ${ms(timing.map)} ms · ${found ? found.boxes.length / 4 : 0} boxes`;
  }
}
requestAnimationFrame(loop);

// ?speed=0.5 limits the demo's speed; ?result opens its result; ?debug shows
// how long each step takes.
document.body.classList.toggle("debug", query.has("debug"));
phone.speed = Number(query.get("speed")) || 1;
if (query.has("result")) showResult();

const how = (open) => {
  document.body.classList.toggle("how", open);
  scrollTo(0, 0);
};
$("b-own").onclick = () => {
  how(true);
  if (!detector && !getting) getModel();
};
$("b-home").onclick = () => {
  $("error").textContent = "";
  how(false);
};
$("b-start").onclick = () => begin("camera");
$("b-retry").onclick = async () => {
  document.body.classList.remove("empty");
  end(); // nothing is being kept, so it is over at once
  begin("camera");
};
$("b-demo").onclick = () => begin("demo");
$("b-result").onclick = showResult;
$("b-stop").onclick = () => {
  if (mode === "camera" || mode === "demo") return finish();
  end();
  how(false);
};
$("b-contents").onclick = () => openContents();
$("b-follow").onclick = follow;
$("b-save").onclick = save;
$("b-model").onclick = getModel;
$("b-model-file").onclick = () => $("model-file").click();
$("model-file").onchange = async (e) => e.target.files[0] && useModel(await e.target.files[0].arrayBuffer());
document.addEventListener("visibilitychange", () => document.hidden && mode === "camera" && finish());

modelMissing();
phone.load().catch((err) => fail(words(err)));
const killed = tries.died();
if (killed) $("killed").textContent = `${killed.backend === "gpu" ? T.killedGpu : T.killed} (${killed.backend.toUpperCase()}, ${killed.stage})`;
haveModel().catch(() => {});
listWalks();
// A page closed or put aside was not killed by its work.
addEventListener("pagehide", tries.over);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) tries.over();
  else if (getting && !detector && detect) tries.begin(wanted.backend, "load");
});
