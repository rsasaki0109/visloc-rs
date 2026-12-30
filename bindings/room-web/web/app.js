// What stands where in a room, and how many of each, while you walk through
// it: the VIO (phone.js) gives poses and tracks, the detector
// (detect-worker.js) named boxes of a frame now and then, the mapper
// (map-worker.js) joins them, view.js draws the map, coverage.js says what is
// on it already, inventory.js makes the list, rooms.js keeps finished ones in
// the browser. Nothing leaves the phone.
import { PhoneVio, posed, sighted, quatMatrix } from "./phone.js";
import { RoomView } from "./view.js";
import { Replay } from "./replay.js";
import * as rooms from "./rooms.js";
import { attempts } from "./attempts.js";
import { DONE, MOVED, frameOf, hint, matches, spread } from "./coverage.js";
import { colorOf, csv, kinds, names, place } from "./inventory.js";

const $ = (id) => document.getElementById(id);
const make = (tag, props = {}, ...children) => {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children);
  return el;
};
const CAMERA_HEIGHT = 1.4; // m, of the phone at the start: only places the floor
const DETECT_EVERY = 400; // ms, at least, between looks of the detector
const LOOK_SIDE = 960; // px, short side of the picture things are cut from
const NETWORK_SIDE = 640; // px, of the square the detector gets
const CELL = 192; // px, a thing's picture
const THING = 9, BOX = 6; // numbers per item (src/lib.rs)
const MODEL = {
  url: "https://huggingface.co/onnx-community/dfine_s_obj365-ONNX/resolve/a61e4cdfe4f9d3188a305d91e37dbf38688ffbb8/onnx/model_quantized.onnx",
  sha256: "6f4343599a65e57cc299980db0cca320d7fc27e92c57d682a12fe0d7daf891db", bytes: 11333821,
};
const SLOW = 1200; // ms a picture, beyond which one has to walk slower

const TEXT = {
  en: {
    title: "What is in this room", lead: "Walk through a room or office with your phone: what stands where, and how many of each, appears in 3D. No picture leaves the phone.",
    own: "Film a room", firstTime: (mb) => `The first time it loads ${mb} MB (Wi-Fi is best).`,
    howTitle: "How to film", how1: "Stand 1 to 2 m away", how1why: "Hold the phone upright, with desks and shelves in the picture.", how2: "Walk slowly sideways", how2why: "Things get their place only when you move. Turning on the spot is not enough.", how3: "Yellow dots become blue frames", how3why: "Blue: on the map. The screen says when to move on.",
    preparing: "Getting ready…", begin: "Start filming", access: "Allow the camera and the motion sensors when asked.", permission: "In an office, ask before you film.", reload: "Load again", technical: "Technical details", example: "Example",
    slow: (s) => `Slow on this phone: ${s} s a picture. Walk slower than usual.`,
    killed: "The page stopped last time: it probably needed too much memory. Close other tabs and apps, then try again.",
    problems: { motion: "The motion sensors were not allowed. Reload the page, start again and press Allow.", camera: "The camera was not allowed. Allow it for this site in the browser's settings, then try again.", none: "No motion sensors here: open this page on a phone.", network: "Loading failed. Check the connection and try again." },
    empty: "Too little was seen for a map", lackBoxes: ["Things were found", "Point at furniture and things, 1 to 2 m away"], lackMoved: ["You moved enough", "Walk two or three steps sideways"], lackPlaced: "Show the same things for longer: walk slowly", retry: "Film again", onMap: "On the map",
    missing: "Not loaded yet", terms: "Finds 63 kinds of things with D-FINE-S trained on Objects365 (onnx-community/dfine_s_obj365-ONNX, Apache-2.0), loaded from Hugging Face and kept in the browser. It makes mistakes, and other kinds of things are not found.",
    loading: "Loading…", loaded: "Ready", demo: "Watch it", result: "See the result",
    demoNote: "A real office (TUM RGB-D, CC BY 4.0). Positions of the camera were measured with special equipment, so a phone's result will be rougher.",
    still: "Hold still for a moment…", walk: "Yellow things are not on the map yet: walk slowly sideways", none: "Nothing in view: point at things, 1 to 2 m away", near: "Too close: step back a little", first: "Looking for things…", lost: "Lost track of where you are. Go back to where you just were and hold still", partDone: "✓ This part is done. Move on, or press Finish",
    things: "things", kinds: "kinds", stop: "Finish", back: "Back", list: "List", follow: "Whole room", save: "Save as CSV",
    keeping: "Keeping…", rooms: "Kept rooms", roomsNote: "Kept in this browser only, with small pictures of the things. Clearing the browser's data removes them.", roomName: "name, e.g. office", open: "Open", remove: "Delete", demoRoom: "Example",
    sure: (name) => `Delete "${name}" from this device?`, notKept: "The room could not be kept on this device",
    search: "Find a thing", nothing: "Nothing like that on the list", listNote: "Names and numbers can be wrong. Correct a name by tapping it.", show: "Where?", wrong: "Remove", name: "Name", close: "Close", toRoom: "See in 3D",
    on: (f) => `on ${f}`, by: (f) => `near ${f}`, floor: "on the floor",
  },
  ja: {
    title: "部屋の持ち物マップ", lead: "スマホを持って部屋やオフィスを歩くと、何がどこに何個あるかが3Dで現れます。映像はスマホの外に送りません。",
    own: "部屋を撮る", firstTime: (mb) => `初回だけ${mb} MBを読み込みます（Wi-Fi推奨）。`,
    howTitle: "撮り方", how1: "物から1〜2 m離れる", how1why: "スマホを立てて持ち、机や棚を画面に入れます。", how2: "ゆっくり横に歩く", how2why: "動くと、物の位置がわかります。その場で回るだけでは載りません。", how3: "黄色の点が青い枠になればOK", how3why: "青い枠は地図に載った物です。次へ進むタイミングも画面でお知らせします。",
    preparing: "準備中…", begin: "撮影を始める", access: "カメラと動きセンサーの使用を聞かれたら「許可」を押してください。", permission: "オフィスなどで撮る前に、許可を取ってください。", reload: "もう一度読み込む", technical: "技術情報", example: "例を見る",
    slow: (s) => `このスマホでは計算に時間がかかります（1枚${s}秒）。いつもよりゆっくり歩いてください。`,
    killed: "前回は途中で止まりました。メモリ不足と思われます。ほかのタブやアプリを閉じて、もう一度お試しください。",
    problems: { motion: "動きセンサーが許可されませんでした。ページを開き直し、もう一度始めて「許可」を押してください。", camera: "カメラが許可されませんでした。ブラウザの設定でこのサイトのカメラを許可してから、もう一度お試しください。", none: "動きセンサーが見つかりません。スマホでこのページを開いてください。", network: "読み込めませんでした。通信を確かめて、もう一度お試しください。" },
    empty: "地図を作るには、映った範囲が足りませんでした", lackBoxes: ["物は見つかっています", "家具や物を、1〜2 m離れて映す"], lackMoved: ["動きは足りています", "横に2〜3歩歩く"], lackPlaced: "同じ物を長めに映す：ゆっくり歩く", retry: "撮り直す", onMap: "地図に載った物",
    missing: "まだ読み込んでいません", terms: "Objects365で学習したD-FINE-S（onnx-community/dfine_s_obj365-ONNX, Apache-2.0）で、63種類の物を見つけます。モデルはHugging Faceから読み込み、ブラウザに保存します。間違えることがあり、63種類以外の物は見つかりません。",
    loading: "読み込み中…", loaded: "準備完了", demo: "過程を見る", result: "結果を見る",
    demoNote: "本物のオフィスの映像です（TUM RGB-D, CC BY 4.0）。カメラの位置は専用の装置で測ったものなので、スマホでの結果はこれより粗くなります。",
    still: "そのまま少し静止…", walk: "黄色の物はまだです。ゆっくり横に歩いてください", none: "物が映っていません。1〜2 m離れて物に向けてください", near: "近すぎます。少し離れてください", first: "物を探しています…", lost: "位置を見失いました。さっきの場所に戻って、少し静止してください", partDone: "✓ ここはOK。次へ進むか「完成」を押してください",
    things: "個", kinds: "種類", stop: "完成", back: "戻る", list: "一覧", follow: "全体を見る", save: "CSVで保存",
    keeping: "保存中…", rooms: "保存した部屋", roomsNote: "このブラウザの中だけに、物の小さな写真も含めて保存しています。ブラウザのデータを消すと、これも消えます。", roomName: "名前（オフィスなど）", open: "開く", remove: "削除", demoRoom: "例",
    sure: (name) => `「${name}」をこの端末から削除しますか？`, notKept: "部屋をこの端末に保存できませんでした",
    search: "物を探す", nothing: "一覧に見つかりません", listNote: "名前や数は間違っていることがあります。名前はタップして直せます。", show: "場所", wrong: "外す", name: "名前", close: "閉じる", toRoom: "3Dで見る",
    on: (f) => `${f}の上`, by: (f) => `${f}のそば`, floor: "床の上",
  },
};
const LANG = navigator.language?.startsWith("ja") ? "ja" : "en", T = TEXT[LANG];
document.documentElement.lang = LANG;
for (const el of document.querySelectorAll("[data-t]")) el.textContent = T[el.dataset.t];
for (const el of document.querySelectorAll("[data-label]")) el.setAttribute("aria-label", T[el.dataset.label]);
$("search").placeholder = T.search;
document.title = `${T.title} · visloc-rs`;

const query = new URLSearchParams(location.search);
const tries = attempts("room");
const CLASSES = await (await fetch("things.json")).json();

const video = $("video"), overlay = $("overlay");
const view = new RoomView($("map"));
let mode = null; // "camera", "demo", "done", "result", "failed"
let detector = null; // { ms } once the model is loaded
let getting = false; // it is being loaded
let looking = null; // t of the frame at the detector
let picture = null; // of the look under way
let lastLook = -Infinity;
let crops = []; // for each detection the mapper took: { sheet: JPEG blob, sizes }
let pending = new Map(); // t -> the same, before the mapper has it
let cut = new Map(); // "detection/box" -> a thing's picture, a canvas
let eyes = []; // where each of those detections was seen from
let found = []; // the latest look's whole boxes, { box, thing }
let foundPose = null; // the camera then
let inView = 0; // boxes of the latest look, those cut by its edge too
let looks = 0; // pictures searched
let seenThings = false; // in any of them
let cover = []; // { on, of } of the last two
const poses = new Map(); // t -> the camera of the last frames
let things = [];
let walk = []; // [position, direction] of the phone, every few centimetres
let floor = 0; // m, from the tracker's zero up to the camera's height at the start
let chosen = null; // the thing whose card is open
let keptId = null; // of the room on screen
let preparing = null; // until the ended walk is kept
const timing = { vio: 0, detect: 0, map: 0 };
const smooth = (old, now) => (old ? 0.9 * old + 0.1 * now : now);
/** A tracker's pose in the map's world, whose floor is z = 0. */
const raised = (pose) => {
  const p = Array.from(pose);
  p[6] += floor;
  return p;
};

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

/** furniture, alike, stacked, least, most of each class, as the mapper takes
 * them; names of groups become bits. */
const TRAITS = (() => {
  const groups = [], bits = (all = []) => all.reduce((sum, name) => {
    if (!groups.includes(name)) groups.push(name);
    return sum | (1 << groups.indexOf(name));
  }, 0);
  return Float64Array.from(CLASSES.flatMap((c) => [c.furniture ? 1 : 0, bits(c.alike), bits(c.stacked), ...c.size]));
})();
/** For each of the network's classes its place in things.json, or -1. */
const NETWORK = Int32Array.from({ length: 366 }, (_, id) => CLASSES.findIndex((c) => c.ids.includes(id)));

let detect = null; // detect-worker.js, once somebody wants to film

function detectWorker() {
  detect?.terminate(); // gives back its memory
  detect = new Worker(new URL("./detect-worker.js", import.meta.url), { type: "module" });
  detect.onerror = (e) => lost(e.message || "the worker did not load");
  detect.onmessage = ({ data: m }) => {
    if (m.type === "loaded") {
      tries.over();
      detector = { ms: m.ms };
      $("model-state").textContent = `${T.loaded} (${Math.round(m.ms)} ms)`;
      $("model-slow").textContent = m.ms > SLOW ? T.slow((m.ms / 1000).toFixed(1)) : "";
      ready(1);
    } else if (m.type === "boxes") {
      timing.detect = smooth(timing.detect, m.ms);
      if (m.t !== looking) return;
      looking = null;
      const { width, height } = phone.rig ?? {}, size = [1, 1, width, height, width, height];
      if (mode === "camera") onBoxes(m.t, m.boxes.map((v, i) => v * size[i % BOX]));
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
  $("model-state").textContent = T.missing;
  ready(null);
}

function lost(message) {
  tries.over();
  dropDetector();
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

function useModel(buffer) {
  $("model-state").textContent = T.loading;
  ready(1);
  tries.begin("cpu", "load");
  detectWorker();
  detect.postMessage({ type: "load", model: buffer, classes: NETWORK }, [buffer]);
}

/** Loads the detector, from the browser's cache or else from Hugging Face. */
async function getModel() {
  $("error").textContent = "";
  $("b-model").hidden = true;
  ready(0);
  try {
    const cache = await caches.open("visloc-room").catch(() => null);
    const hit = await cache?.match(MODEL.url).catch(() => null);
    if (hit) return useModel(await hit.arrayBuffer());
    const response = await fetch(MODEL.url, { referrerPolicy: "no-referrer", credentials: "omit" });
    if (!response.ok) throw new Error(`Hugging Face: ${response.status}`);
    // Written straight to its place: several copies at once are too much for a phone.
    const bytes = new Uint8Array(MODEL.bytes);
    let got = 0;
    for (const reader = response.body.getReader(); ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > bytes.length) throw new Error("the model file is not the expected one");
      bytes.set(value, got);
      got += value.length;
      ready(Math.min(0.99, got / MODEL.bytes));
    }
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hash !== MODEL.sha256) throw new Error("the model file is not the expected one");
    await cache?.put(MODEL.url, new Response(bytes)).catch(() => {});
    useModel(bytes.buffer);
  } catch (err) {
    fail(words(err));
    dropDetector();
    $("b-model").hidden = false;
  }
}

/** Whether the next film needs no download: then nothing is said about one. */
async function haveModel() {
  $("first-time").textContent = T.firstTime(Math.round(MODEL.bytes / 1e6));
  if (await (await caches.open("visloc-room")).match(MODEL.url)) $("first-time").hidden = true;
}

// ---------------------------------------------------------------- tracking and mapping

/** A new walk, or a new world of the tracker's. */
function clear(rig) {
  if (rig) mapper.postMessage({ type: "start", rig, classes: TRAITS });
  crops = [];
  pending = new Map();
  cut = new Map();
  eyes = [];
  things = [];
  walk = [];
  found = [];
  cover = [];
  looking = foundPose = chosen = null;
  looks = inView = 0;
  seenThings = false;
  poses.clear();
  lastLook = -Infinity;
  view.show(null);
  view.reset();
  card();
  count();
}

const phone = new PhoneVio(video, {
  onError: fail,
  onSession(rig) {
    clear(rig);
    status(T.still);
  },
  onFrame(t) {
    if (looking !== null || performance.now() - lastLook < DETECT_EVERY || !sighted(phone.latest?.status)) return;
    looking = t;
    lastLook = performance.now();
    look(t);
  },
  onResult(m) {
    timing.vio = smooth(timing.vio, m.ms);
    // Without anything in view the pose soon drifts away: nothing from there.
    frame(m.t, sighted(m.status) ? m.camera : null, m.trackIds, m.trackXY, m.resets);
    if (!posed(m.status)) status(m.resets ? T.lost : T.still);
    else status(T[hint({ looks, boxes: found.length, cut: inView > found.length, share: cover.length < 2 ? 0 : Math.min(...cover.map((c) => c.on / c.of)) })]);
  },
  onEnd: finish,
});
// As on the store map's page, for walks with a phone in the hand.
phone.gyroJitterPower = 1;
phone.maxBlind = 1.5;

const replay = new Replay(video, {
  onFrame: (t, pose, ids, xy) => frame(t, pose, ids, xy, 0),
  async onLook(t, boxes) {
    const image = await grab();
    // As late as from a phone's detector.
    setTimeout(() => {
      if (mode !== "demo") return image.close();
      picture?.close();
      picture = image;
      onBoxes(t, Float32Array.from(boxes));
    }, 400);
  },
  onEnd: finish,
});
/** What gives the camera's pose now, and its lens. */
const source = () => (mode === "demo" ? replay : phone);

/** A tracked frame, for the mapper; without a `camera` it only counts on. */
function frame(t, camera, trackIds, trackXY, resets) {
  if (camera) poses.set(t, raised(camera));
  if (poses.size > 150) poses.delete(poses.keys().next().value);
  mapper.postMessage({ type: "frame", t, camera, trackIds, trackXY, resets });
}

/** The picture on screen. */
function grab() {
  const scale = Math.min(1, LOOK_SIDE / Math.min(video.videoWidth, video.videoHeight));
  return createImageBitmap(video, { resizeWidth: Math.round(video.videoWidth * scale), resizeHeight: Math.round(video.videoHeight * scale) });
}

/** Takes the picture on screen, and its boxes from the detector. */
async function look(t) {
  const image = await grab();
  if (looking !== t || !detect) return image.close();
  picture?.close();
  picture = image;
  const square = await createImageBitmap(image, { resizeWidth: NETWORK_SIDE, resizeHeight: NETWORK_SIDE, resizeQuality: "medium" });
  if (looking !== t || !detect) return square.close();
  detect.postMessage({ type: "detect", t, image: square }, [square]);
}

const rows = (flat, n) => Array.from({ length: flat.length / n }, (_, i) => Array.from(flat.subarray(n * i, n * i + n)));

function onBoxes(t, boxes) {
  looks++;
  seenThings ||= boxes.length > 0;
  // Every thing's own picture is kept, small, not the frame.
  const all = rows(boxes, BOX), k = picture.width / source().rig.width;
  const sheet = make("canvas", { width: CELL * Math.max(1, all.length), height: CELL }), context = sheet.getContext("2d");
  const sizes = all.map(([, , ...b], i) => {
    const [x0, y0, x1, y1] = b.map((v) => v * k);
    const x = Math.max(0, x0), y = Math.max(0, y0), w = Math.min(picture.width, x1) - x, h = Math.min(picture.height, y1) - y;
    if (w < 3 || h < 3) return null;
    const s = Math.min(1, CELL / Math.max(w, h)), size = [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))];
    context.drawImage(picture, x, y, w, h, CELL * i, 0, ...size);
    return size;
  });
  const blob = new Promise((resolve) => sheet.toBlob((made) => {
    sheet.width = sheet.height = 0; // iPhones free a canvas late, and allow only so many
    resolve(made);
  }, "image/jpeg", 0.85));
  pending.set(t, { sheet: blob, sizes, boxes: all });
  mapper.postMessage({ type: "boxes", t, boxes });
}

/** A thing's own picture: at once if it was cut out before, else later. */
function pictureOf(detection, box) {
  const key = `${detection}/${box}`;
  if (!cut.has(key)) {
    cut.set(key, null);
    const from = crops[detection], size = from?.sizes[box], now = cut;
    if (size) {
      from.sheet.then((blob) => blob && createImageBitmap(blob, CELL * box, 0, ...size)).then((image) => {
        if (!image) return;
        const c = make("canvas", { width: size[0], height: size[1] });
        c.getContext("2d").drawImage(image, 0, 0);
        image.close();
        now.set(key, c);
        if (now !== cut) return;
        for (const o of things) if (o.key2 === key) o.picture = c;
        draw();
      }).catch((err) => console.warn(err));
    }
  }
  return cut.get(key);
}

function onMap(m) {
  timing.map = smooth(timing.map, m.ms);
  const look = pending.get(m.view);
  pending.delete(m.view);
  if (!m.taken || !look) return;
  const pose = poses.get(m.view);
  crops.push(look);
  eyes.push(pose ? pose.slice(4, 6) : null);
  const before = things;
  things = rows(m.things, THING).map(([index, x, y, z, w, h, , detection, box]) => {
    const o = { key: CLASSES[index].key, name: "", at: [x, y, z + floor], w, h, eye: eyes[detection], key2: `${detection}/${box}`, picture: pictureOf(detection, box) };
    // Until its new picture is there, the one it had.
    o.picture ??= before.find((b) => b.key === o.key && Math.hypot(...b.at.map((v, i) => v - o.at[i])) < 0.25)?.picture ?? null;
    return o;
  });
  for (const key of cut.keys()) if (cut.get(key) && !things.some((o) => o.key2 === key)) cut.delete(key);
  if (pose) {
    found = matches(look.boxes, things, pose, source().rig);
    foundPose = pose;
    if (found.length) cover = [...cover.slice(-1), { on: found.filter((f) => f.thing).length, of: found.length }];
    else cover = [];
  }
  inView = look.boxes.length;
  delete look.boxes;
  draw();
  count();
}

// ---------------------------------------------------------------- what is shown

/** Hands the things to the 3D view. */
function draw() {
  const word = names(things, CLASSES, LANG);
  for (const o of things) {
    const c = CLASSES.find((k) => k.key === o.key);
    o.furniture = !!c?.furniture;
    o.table = o.key === "desk";
    o.color = colorOf(CLASSES, o.key);
    o.label = word.get(o);
    // A box is as wide as it looked from where it was seen best.
    o.yaw = o.eye ? Math.atan2(o.at[1] - o.eye[1], o.at[0] - o.eye[0]) + Math.PI / 2 : (o.yaw ?? 0);
  }
  view.setThings(things);
}

/** The camera's picture with the things in it: a frame and a name for what is
 * on the map, a dot for what is not. */
function drawOverlay() {
  const w = overlay.clientWidth, h = overlay.clientHeight, ratio = Math.min(2, devicePixelRatio);
  if (overlay.width !== Math.round(w * ratio) || overlay.height !== Math.round(h * ratio)) {
    overlay.width = Math.round(w * ratio);
    overlay.height = Math.round(h * ratio);
  }
  const c = overlay.getContext("2d"), { rig } = source();
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  const now = source().cameraNow();
  if (!rig || !video.videoWidth || !now) return;
  // The video covers its element, cropped.
  const zoom = Math.max(w / rig.width, h / rig.height), left = (w - rig.width * zoom) / 2, top = (h - rig.height * zoom) / 2;
  const pose = raised([...now.q, ...now.p]), to = quatMatrix(now.q), from = foundPose && quatMatrix(foundPose);
  c.font = "600 13px system-ui, sans-serif";
  c.textBaseline = "middle";
  const tags = [];
  const tag = (text, x, y) => {
    const wide = c.measureText(text).width + 10;
    x = Math.max(2, Math.min(w - wide - 2, x));
    if (tags.some((t) => x < t[0] + t[2] && t[0] < x + wide && Math.abs(y - t[1]) < 19)) return;
    tags.push([x, y, wide]);
    c.fillStyle = "#1f66e5";
    c.fillRect(x, y, wide, 19);
    c.fillStyle = "#fff";
    c.fillText(text, x + 5, y + 10);
  };
  for (const { box, thing } of found) {
    if (thing && things.includes(thing)) {
      const f = frameOf(thing, pose, rig);
      if (!f) continue;
      const [x0, y0, x1, y1] = f.map((v, i) => (i % 2 ? top : left) + (v + 0.5) * zoom);
      if (x1 < 0 || y1 < 0 || x0 > w || y0 > h) continue;
      c.strokeStyle = "#3d8bff";
      c.lineWidth = 2;
      c.strokeRect(x0, y0, x1 - x0, y1 - y0);
      tag(thing.label, x0, Math.max(0, y0 - 19));
      continue;
    }
    // Turned with the camera since the look; how far it is, is not known.
    const ray = [((box[2] + box[4]) / 2 - rig.cx) / rig.fx, ((box[3] + box[5]) / 2 - rig.cy) / rig.fy, 1];
    const world = from.map((r) => r[0] * ray[0] + r[1] * ray[1] + r[2] * ray[2]);
    const [x, y, z] = [0, 1, 2].map((k) => to[0][k] * world[0] + to[1][k] * world[1] + to[2][k] * world[2]);
    if (z < 0.1) continue;
    const [px, py] = [left + ((rig.fx * x) / z + rig.cx + 0.5) * zoom, top + ((rig.fy * y) / z + rig.cy + 0.5) * zoom];
    c.fillStyle = "#ffd23d";
    c.strokeStyle = "rgba(0, 0, 0, 0.6)";
    c.lineWidth = 1.5;
    c.beginPath();
    c.arc(px, py, 6, 0, 7);
    c.fill();
    c.stroke();
  }
  const forward = to.map((r) => r[2]), p = pose.slice(4);
  if (!walk.length || Math.hypot(p[0] - walk.at(-1)[0][0], p[1] - walk.at(-1)[0][1]) > 0.06) walk.push([p, forward]);
  view.setPhone(p, forward);
}

function status(text) {
  $("status").textContent = text;
  $("status").hidden = !text;
}

function count() {
  $("n-things").textContent = things.length;
  $("n-kinds").textContent = new Set(things.map((o) => o.key)).size;
  const now = cover.at(-1), done = cover.length > 1 && Math.min(...cover.map((c) => c.on / c.of)) >= DONE;
  $("now").hidden = !now;
  if (now) $("now").textContent = `${T.onMap} ${now.on}/${now.of}${done ? " ✓" : ""}`;
  $("now").classList.toggle("ok", done);
  $("b-stop").classList.toggle("main", done && mode === "camera");
}

const placeText = (o) => {
  const p = place(o, things, CLASSES);
  return !p ? "" : p.how === "floor" ? T.floor : T[p.how](p.at.label);
};

/** A thing's picture, or a patch of its colour. */
function thumb(o) {
  const box = make("span", { className: "thumb" });
  box.style.borderColor = o.color;
  if (o.picture) {
    const c = make("canvas", { width: o.picture.width, height: o.picture.height });
    c.getContext("2d").drawImage(o.picture, 0, 0);
    box.append(c);
  }
  return box;
}

const finished = () => mode === "done" || mode === "result";
let openKinds = new Set();

/** The list of what is on the map, as the search leaves it. */
function list() {
  const wanted = $("search").value.trim().toLowerCase();
  const fits = (o) => {
    const c = CLASSES.find((k) => k.key === o.key);
    return [o.label, c?.ja, c?.en, placeText(o)].some((s) => s?.toLowerCase().includes(wanted));
  };
  $("total").textContent = `${things.length} ${T.things} · ${new Set(things.map((o) => o.key)).size} ${T.kinds}`;
  const groups = kinds(things, CLASSES).map(({ key, things: own }) => ({ key, own: own.filter(fits) })).filter((g) => g.own.length);
  $("rows").replaceChildren(...(groups.length ? groups.map(({ key, own }) => {
    const word = CLASSES.find((k) => k.key === key)?.[LANG] ?? key;
    const kind = make("details", { className: "kind", open: !!wanted || openKinds.has(key), ontoggle: () => kind.open ? openKinds.add(key) : openKinds.delete(key) });
    const dots = make("span", { className: "few" }, ...own.slice(0, 4).map(thumb));
    kind.append(make("summary", {}, make("b", { textContent: word }), dots, make("span", { className: "n", textContent: own.length })));
    for (const o of own) {
      const name = make("input", { value: o.label, onchange: () => rename(o, name.value) });
      name.setAttribute("aria-label", T.name);
      kind.append(make("div", { className: "item" }, thumb(o), make("div", {}, name, make("small", { textContent: placeText(o) })),
        make("button", { textContent: T.show, onclick: () => choose(o) })));
    }
    return kind;
  }) : [make("p", { className: "muted", textContent: T.nothing })]));
}

function openList(open) {
  $("list").hidden = !open;
  if (open) {
    choose(null);
    list();
  }
}

/** Brings a thing out in 3D, with its card; null: the whole room. */
function choose(o) {
  chosen = o;
  if (o) $("list").hidden = true;
  view.show(o ? (p) => p === o : null);
  follow();
  card();
}

function card() {
  $("card").hidden = !chosen;
  if (!chosen) return;
  $("card-picture").replaceChildren(thumb(chosen));
  $("card-name").value = chosen.label;
  $("card-place").textContent = placeText(chosen);
}

function changed() {
  draw();
  count();
  card();
  if (!$("list").hidden) list();
  if (keptId) rooms.change(keptId, { things: things.map(keepable) }).catch((err) => fail(`${T.notKept} (${err?.message ?? err})`));
}

function rename(o, name) {
  o.name = name.trim();
  changed();
}

function drop(o) {
  things = things.filter((p) => p !== o);
  choose(null);
  changed();
}

view.onManual = () => ($("b-follow").hidden = false);
view.onTap = (o) => finished() && choose(o);

// ---------------------------------------------------------------- kept rooms

/** A thing as rooms.js keeps it. */
function keepable(o) {
  o.url ??= o.picture?.toDataURL("image/jpeg", 0.85) ?? null;
  const round = (v) => Math.round(v * 1000) / 1000;
  return { key: o.key, name: o.name, at: o.at.map(round), w: round(o.w), h: round(o.h), yaw: round(o.yaw), picture: o.url };
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Keeps the room that has just been filmed; of examples, only the last. */
async function keepRoom(demo) {
  // The last pictures may still be on their way.
  for (let i = 0; i < 30 && things.some((o) => !cut.get(o.key2)); i++) await wait(100);
  for (const o of things) o.picture = cut.get(o.key2) ?? o.picture;
  draw();
  crops = [];
  try {
    const at = Date.now(), id = demo ? "demo" : `${at}`;
    await rooms.add({ id, at, name: demo ? T.demoRoom : "", things: things.map(keepable), walk });
    keptId = id;
  } catch (err) {
    fail(`${T.notKept} (${err?.message ?? err})`);
  }
  await listRooms();
}

async function listRooms() {
  const all = await rooms.list().catch(() => []);
  $("rooms").hidden = !all.length;
  $("room-list").replaceChildren(...all.map((r) => {
    const when = new Date(r.at).toLocaleString(LANG, { dateStyle: "medium", timeStyle: "short" });
    const name = make("input", { value: r.name, placeholder: T.roomName, onchange: () => rooms.change(r.id, { name: name.value.trim() }).catch((err) => fail(words(err))) });
    name.setAttribute("aria-label", T.roomName);
    return make("div", { className: "room" }, name,
      make("small", { textContent: `${when} · ${r.things.length} ${T.things} · ${new Set(r.things.map((o) => o.key)).size} ${T.kinds}` }),
      make("div", { className: "row" },
        make("button", { textContent: T.open, onclick: () => openRoom(r.id) }),
        make("button", { textContent: T.remove, onclick: async () => {
          if (!confirm(T.sure(name.value || when))) return;
          await rooms.remove(r.id).catch((err) => fail(words(err)));
          listRooms();
        } })));
  }));
}

/** Shows a finished room as rooms.js or demo/result.json have it. */
async function showRoom(kept, id) {
  const pictures = await Promise.all(kept.things.map(async ({ picture }) => {
    if (!picture) return null;
    const image = new Image();
    image.src = picture;
    await image.decode();
    const c = make("canvas", { width: image.width, height: image.height });
    c.getContext("2d").drawImage(image, 0, 0);
    return c;
  }));
  if (mode) return;
  mode = "result";
  clear();
  things = kept.things.map((o, i) => ({ ...o, url: o.picture, picture: pictures[i] }));
  walk = kept.walk;
  keptId = id;
  draw();
  for (const [p, forward] of walk) view.setPhone(p, forward);
  shown();
}

/** The screen of a finished room. */
function shown() {
  view.hidePhone();
  status("");
  count();
  $("b-stop").textContent = T.back;
  document.body.classList.add("running", "result");
  $("search").value = "";
  openKinds = new Set();
  choose(null);
}

async function openRoom(id) {
  if (mode) return;
  $("error").textContent = "";
  try {
    await showRoom((await rooms.list()).find((r) => r.id === id), id);
  } catch (err) {
    end();
    fail(words(err));
  }
}

/** The example's last screen, as tools/record_result.mjs kept it. */
async function showResult() {
  if (mode) return;
  $("error").textContent = "";
  try {
    const r = await fetch("demo/result.json");
    if (!r.ok) throw new Error(`result.json: ${r.status}`);
    await showRoom(await r.json(), null);
  } catch (err) {
    end();
    fail(words(err));
  }
}

/** For tools/record_result.mjs: the room, once it is kept. */
window.demoResult = () => (mode === "done" && !preparing ? { things: things.map(keepable), walk: walk.map(([p, f]) => [p, f].map((v) => v.map((x) => Math.round(x * 1000) / 1000))) } : null);

// ---------------------------------------------------------------- page

async function begin(kind) {
  $("error").textContent = "";
  for (const id of ["b-start", "b-demo"]) $(id).disabled = true;
  mode = kind;
  document.body.classList.remove("empty");
  timing.vio = timing.detect = timing.map = 0;
  try {
    if (kind === "camera") {
      tries.begin("cpu", "film");
      floor = CAMERA_HEIGHT;
      await phone.startCamera();
    } else {
      floor = 0; // the recording's own
      await replay.load();
      clear(replay.rig);
      await replay.start();
      status("");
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

/** Stops looking, and keeps the map on screen. */
function finish() {
  if (mode !== "camera" && mode !== "demo") return;
  tries.over();
  const demo = mode === "demo";
  if (!things.length) return demo ? end() : failed();
  mode = "done";
  looking = null;
  stopSource();
  dropDetector();
  shown();
  $("b-list").disabled = true;
  $("b-list").textContent = T.keeping;
  preparing = keepRoom(demo).finally(() => {
    preparing = null;
    $("b-list").disabled = false;
    $("b-list").textContent = T.list;
  });
}

function stopSource() {
  replay.stop();
  if (phone.worker) phone.stop();
}

/** No map came out: what was seen, and what to do otherwise. */
function failed() {
  mode = "failed";
  looking = null;
  stopSource();
  status("");
  $("b-stop").textContent = T.back;
  document.body.classList.add("result", "empty");
  const moved = spread(walk.map(([p]) => p)) >= MOVED, item = (ok, text) => {
    const li = make("li", { textContent: text, className: ok ? "ok" : "" });
    li.dataset.sign = ok ? "✓" : "→";
    return li;
  };
  $("lacks").replaceChildren(item(seenThings, T.lackBoxes[seenThings ? 0 : 1]), item(moved, T.lackMoved[moved ? 0 : 1]), ...(seenThings && moved ? [item(false, T.lackPlaced)] : []));
}

async function end() {
  mode = null;
  looking = null;
  stopSource();
  tries.over();
  $("list").hidden = true;
  document.body.classList.remove("running", "result", "empty");
  status("");
  const buttons = ["b-own", "b-demo", "b-result"];
  for (const id of buttons) $(id).disabled = true;
  await preparing; // a room being kept needs its map
  if (mode) return;
  keptId = null;
  clear();
  for (const id of buttons) $(id).disabled = false;
  $("b-start").disabled = !detector;
  listRooms();
}

function follow() {
  view.follow = true;
  $("b-follow").hidden = true;
}

function save() {
  const link = make("a", { href: URL.createObjectURL(new Blob([csv(things, CLASSES, LANG, placeText)], { type: "text/csv" })), download: "room.csv" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

let last = performance.now(), nextStats = 0;
function loop(now) {
  requestAnimationFrame(loop);
  if (!mode || mode === "failed" || !$("list").hidden) return;
  if (now - last < 14) return;
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (!finished()) drawOverlay();
  view.render(dt, finished() ? 0.25 : 0);
  if (now > nextStats) {
    nextStats = now + 500;
    const ms = (v) => (v ? v.toFixed(0) : "–");
    $("stats").textContent = `VIO ${ms(timing.vio)} ms · CPU ${ms(timing.detect)} ms · map ${ms(timing.map)} ms · ${looks} looks`;
  }
}
requestAnimationFrame(loop);

// ?speed=1 sets the example's speed; ?result opens its result; ?debug shows
// how long each step takes.
document.body.classList.toggle("debug", query.has("debug"));
replay.speed = Number(query.get("speed")) || 1.5;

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
$("b-list").onclick = () => openList(true);
$("b-room").onclick = () => openList(false);
$("b-follow").onclick = () => (chosen ? choose(null) : follow());
$("b-save").onclick = save;
$("b-model").onclick = getModel;
$("search").oninput = list;
$("card-name").onchange = () => chosen && rename(chosen, $("card-name").value);
$("card-drop").onclick = () => chosen && drop(chosen);
$("card-close").onclick = () => choose(null);

dropDetector();
phone.load().catch((err) => fail(words(err)));
if (tries.died()) $("killed").textContent = T.killed;
haveModel().catch(() => {});
listRooms();
if (query.has("result")) showResult();
// A page closed or put aside was not killed by its work.
addEventListener("pagehide", tries.over);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return getting && !detector && detect && tries.begin("cpu", "load");
  if (mode === "camera") finish();
  tries.over();
});
