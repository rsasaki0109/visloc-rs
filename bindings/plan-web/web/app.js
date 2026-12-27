// A home's floor plan while you walk through it: the VIO (phone.js, of the
// store map's page) gives poses and tracks, the depth network
// (depth-worker.js) a disparity map now and then, the planner
// (plan-worker.js) joins them, and draw.js draws the plan. Nothing leaves the
// phone.
import { PhoneVio, posed, sighted, quatMatrix } from "./phone.js";
import { drawPlan } from "./draw.js";
import { DOUBTFUL, corrected, measurable, metres, scales, wallOf } from "./measure.js";
import { readDepthFile } from "./depth-file.js";
import { attempts, gpuProblem } from "./attempts.js";
import { lacking, levelHint, spread } from "./hints.js";

const $ = (id) => document.getElementById(id);
const STEADY = 4; // maps over which a room's area stays the same
const LOOK_EVERY = 330; // ms, at least, between depth maps
const LOOK_SIDE = 504; // px, short side of the picture the network gets
const JO = 1.62; // m² of a tatami mat, as estate agents count
const HUB = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/";
const MODELS = {
  gpu: { url: `${HUB}model_fp16.onnx`, sha256: "2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04", bytes: 49642442 },
  cpu: { url: `${HUB}model_quantized.onnx`, sha256: "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d", bytes: 27258801 }, // 8 bits
};
const SLOW = 1000; // ms a picture, beyond which one has to pause

const TEXT = {
  en: {
    title: "Floor plan", lead: "Film your room with your phone and get its floor plan, with sizes and areas. No picture leaves the phone.",
    own: "Film my own room", firstTime: (mb) => `The first time it loads ${mb} MB (Wi-Fi is best).`, technical: "Technical details", reload: "Load again",
    howTitle: "How to film", how1: "Take one or two steps sideways", how1why: "Distances show only when you move.", how2: "Show where walls meet the ceiling", how2why: "Not the bare ceiling. Show the floor too, before or after.", how3: "Go around once, slowly", how3why: "The screen tells you what is missing and when a room is done.",
    preparing: "Getting ready…", begin: "Start filming", permission: "Allow the camera and the motion sensors when asked.",
    retry: "Film again", caution: "Sizes are estimates: not for contracts or building work.", more: "More", aboutTitle: "About this plan", close: "Close", measuring: "measuring",
    lackMoved: ["You moved about", "Move more: one or two steps sideways, still filming"], lackFloor: ["The floor was seen", "Show the floor: tilt down a little"], lackCeiling: ["The ceiling was found", "Show where walls meet the ceiling, not the bare ceiling"], lackWalls: ["The walls were seen", "Go around the room once, slowly"],
    problems: { motion: "The motion sensors were not allowed. Reload the page, start again and press Allow.", camera: "The camera was not allowed. Allow it for this site in the browser's settings, then try again.", none: "No motion sensors here: open this page on a phone.", network: "Loading failed. Check the connection and try again." },
    terms: "Depth network: Depth Anything V2 Small (Apache-2.0), from Hugging Face, kept in the browser.",
    file: "Use my own .onnx", missing: "Not loaded yet", loading: "Loading…", loaded: "Ready", demo: "Replay it", result: "See the result",
    demos: "Examples", room: "Real room", home: "Virtual home",
    roomNote: "A living room filmed with an iPad: Apple's ARKitScenes, public research data. The result is compared with its walls as a laser scanner measured them.", homeNote: "Two furnished rooms, computer-made.",
    real: (size) => `Green: the real walls, from a laser scan (${size}).`, rough: "Sizes are estimates, and in tests with real rooms some were far off: not for contracts or building work.",
    still: "Hold still for a moment…", first: "Look around slowly…",
    levels: "Show the floor, then where walls meet the ceiling: tilt slowly, not both at once", floorMissing: "Ceiling done. Now tilt down a little and show the floor", ceilingMissing: "Floor done. Now tilt up a little and show where a wall meets the ceiling",
    tooHigh: "Too high: a bare ceiling cannot be measured. Tilt down until the edge between wall and ceiling is in the middle", move: "Keep pointing there and take one or two steps sideways: distances show only when you move",
    slow: (s) => `Slow on this phone: ${s} s a picture. Pause 2 s in every direction.`,
    killedGpu: "The page stopped last time: it probably needed too much memory. It now works in a lighter way. Please try again.", killed: "The page stopped last time: it probably needed too much memory. Close other tabs and apps, then try again.",
    walls: "Go around once, showing where walls meet the ceiling", toRoom: "Look around slowly in this room",
    missing_ahead: "Show the orange wall in front of you, up to the ceiling", missing_left: "← Turn left: a wall there is still missing", missing_right: "Turn right: a wall there is still missing →", missing_behind: "Turn around: the wall behind you is still missing",
    settling: "All walls seen. Checking the sizes: look around a little more", roomDone: "✓ This room is done. Go to the next one, or press Finish",
    floor: "floor", up: "ceiling", wall: "walls", guessed: "Orange: guessed walls.", checking: "Checking the result…", sure: "Slightly other settings gave nearly the same shape.",
    again: "This plan may be wrong: film again.", unsure: "This plan may be wrong: slightly other settings gave another shape. Please film again, slowly, with the edges of walls and ceiling in the picture.",
    lost: "Lost track of where you are. Go back to where you just were, point at furniture or a corner, and hold still", finishing: "Finishing…", done: "Done", empty: "Too little was seen for a plan",
    rooms: "rooms", total: "in all", ceiling: "ceiling", finish: "Finish", back: "Back", image: "Image", data: "Save the data", measure: "Fix sizes",
    measureTitle: (length) => `The blue wall: ${length} m on the plan. What did you measure?`, measureHow: "Along the wall, from corner to corner. All walls are corrected with it; the ceiling's height is not.",
    guessedWhy: "Orange walls were not seen; their place is a guess.", measureWhy: "With one wall along the room and one across it measured, both directions are right.",
    correct: "Correct", undo: "Undo all", cancel: "Cancel", notNear: "That is under half or over twice the plan's length. Check the number, and which wall it is.",
    tap: "Measured a wall? Tap its blue length to fix the sizes.", tapAcross: "Measure one wall across it too, and both directions are right.",
    by: (lengths) => `Corrected by measured walls: ${lengths}.`, doubtful: "A measured wall is over 15 % off the plan: it may be another wall, or the plan may be wrong.",
  },
  ja: {
    title: "間取りメーカー", lead: "スマホで部屋を映すだけで、寸法と面積の入った間取り図ができます。映像はスマホの外に送りません。",
    own: "自分の部屋を撮る", firstTime: (mb) => `初回だけ${mb} MBを読み込みます（Wi-Fi推奨）。`, technical: "技術情報", reload: "もう一度読み込む",
    howTitle: "撮り方", how1: "横に1〜2歩動く", how1why: "動くと距離がわかります。", how2: "壁と天井の境目を映す", how2why: "天井だけではダメです。床も、前か後に映してください。", how3: "ゆっくりひと回りする", how3why: "足りない所と、終わったことは画面でお知らせします。",
    preparing: "準備中…", begin: "撮影を始める", permission: "カメラと動きセンサーの使用を聞かれたら「許可」を押してください。",
    retry: "撮り直す", caution: "寸法は目安です。契約や工事には使えません。", more: "詳しく", aboutTitle: "この間取りについて", close: "閉じる", measuring: "計測中",
    lackMoved: ["動きは足りています", "もっと動く：映しながら横に1〜2歩"], lackFloor: ["床は映っています", "床を映す：少し下に向ける"], lackCeiling: ["天井は見つかっています", "壁と天井の境目を映す（天井だけではダメです）"], lackWalls: ["壁は映っています", "部屋をゆっくりひと回りする"],
    problems: { motion: "動きセンサーが許可されませんでした。ページを開き直し、もう一度始めて「許可」を押してください。", camera: "カメラが許可されませんでした。ブラウザの設定でこのサイトのカメラを許可してから、もう一度お試しください。", none: "動きセンサーが見つかりません。スマホでこのページを開いてください。", network: "読み込めませんでした。通信を確かめて、もう一度お試しください。" },
    terms: "奥行き推定モデル：Depth Anything V2 Small（Apache-2.0）。Hugging Faceから読み込み、ブラウザに保存します。",
    file: "手元の .onnx を使う", missing: "まだ読み込んでいません", loading: "読み込み中…", loaded: "準備完了", demo: "過程を見る", result: "結果を見る",
    demos: "例を見る", room: "本物の居間", home: "仮想の家",
    roomNote: "iPadで撮った本物の居間です（Appleの公開研究データ ARKitScenes）。結果に、レーザーで測った実際の壁を重ねて見比べられます。", homeNote: "家具を置いた、2部屋の仮想の家です。",
    real: (size) => `緑の線：実際の壁（レーザー計測、${size}）。`, rough: "寸法は推定値で、本物の部屋の試験では大きく外れたこともあります。契約や工事には使えません。",
    still: "そのまま少し静止…", first: "ゆっくり見回してください…",
    levels: "床と、壁と天井の境目を、順番にゆっくり映してください（同時でなくてOK）", floorMissing: "天井はOK。次は少し下に向けて、床を映してください", ceilingMissing: "床はOK。次は少し上に向けて、壁と天井の境目を映してください",
    tooHigh: "上を向きすぎです。天井だけでは測れません。壁と天井の境目が真ん中に来るまで下げてください", move: "そのまま映しながら、横に1〜2歩動いてください（動くと距離がわかります）",
    slow: (s) => `このスマホでは計算に時間がかかります（1枚${s}秒）。向きを変えるたびに2秒ほど止めてください。`,
    killedGpu: "前回は途中で止まりました。メモリ不足と思われるので、軽い方法に切り替えました。もう一度お試しください。", killed: "前回は途中で止まりました。メモリ不足と思われます。ほかのタブやアプリを閉じて、もう一度お試しください。",
    walls: "壁と天井の境目を映しながら、ゆっくり一周してください", toRoom: "この部屋をゆっくり見回してください",
    missing_ahead: "正面のオレンジの壁を、天井まで映してください", missing_left: "← 左を向いてください。まだの壁があります", missing_right: "右を向いてください。まだの壁があります →", missing_behind: "後ろを向いてください。まだの壁があります",
    settling: "壁は全部映りました。寸法を確認中です。もう少し見回してください", roomDone: "✓ この部屋はOK。次の部屋へ行くか「完成」を押してください",
    floor: "床", up: "天井", wall: "壁", guessed: "オレンジの点線：推測した壁。", checking: "結果を検算中…", sure: "条件を少し変えて検算しても、ほぼ同じ形でした。",
    again: "この間取りは間違っているかもしれません。撮り直してください。", unsure: "この間取りは間違っているかもしれません（条件を少し変えると形が変わります）。壁と天井の境目を入れて、ゆっくり撮り直してください。",
    lost: "位置を見失いました。さっきの場所に戻り、家具や部屋の角を映して、少し静止してください", finishing: "仕上げ中…", done: "完成", empty: "間取りを作るには、映った範囲が足りませんでした",
    rooms: "部屋", total: "合計", ceiling: "天井高", finish: "完成", back: "戻る", image: "画像保存", data: "データ保存", measure: "実測で補正",
    measureTitle: (length) => `青い壁：図では ${length} m。実際に測った長さは？`, measureHow: "壁に沿って、角から角までの長さを入れてください。すべての壁の寸法を直します（天井高は変わりません）。",
    guessedWhy: "オレンジの点線の壁は映っていないので、位置は推測です。", measureWhy: "縦と横の壁を1か所ずつ測って入力すると、両方の向きの寸法が合います。",
    correct: "補正する", undo: "補正をやめる", cancel: "キャンセル", notNear: "図の長さの半分未満か、2倍を超えています。数字と、どの壁かを確かめてください。",
    tap: "壁を実際に測ったら、青い長さをタップして直せます。", tapAcross: "直角の向きの壁も1か所測ると、縦と横の両方が合います。",
    by: (lengths) => `実測した壁（${lengths}）で補正しました。`, doubtful: "実測と図が15%以上違います。別の壁か、間取りが間違っているかもしれません。",
  },
};
const japanese = !!navigator.language?.startsWith("ja");
const T = TEXT[japanese ? "ja" : "en"];
document.documentElement.lang = japanese ? "ja" : "en";
for (const el of document.querySelectorAll("[data-t]")) el.textContent = T[el.dataset.t];
for (const el of document.querySelectorAll("[data-label]")) el.setAttribute("aria-label", T[el.dataset.label]);
document.title = `${T.title} · visloc-rs`;
const areaText = (m2) => (japanese ? [`${m2.toFixed(1)} ㎡`, `約${(m2 / JO).toFixed(1)}畳`] : [`${m2.toFixed(1)} m²`]);

// ?gpu tries the GPU where it is known to be too much, ?cpu does without it.
const query = new URLSearchParams(location.search);
const tries = attempts();

const video = $("video"), overlay = $("overlay"), paper = $("plan");
let mode = null; // "camera", "demo", "finishing", "done"
let getting = false; // the network is being loaded
let network = null; // { backend } once the model is loaded
let looking = null; // t of the frame at the network
let planning = false; // a map is at the planner
let lastLook = -Infinity;
let demo = "room"; // or "home"
const demoData = {}; // by its name
let plan = null;
let measured = []; // walls somebody measured: see measure.js
let drawn = []; // the walls on the paper, for tapping
let asked = null; // the wall the dialog asks for
let path = []; // [x, y] in the VIO's world
let walked = []; // when, for each of them (ns)
let times = []; // [s, x, y] of every pose of a demo
let areas = []; // of the room the phone is in, after the last maps
let guide = { text: null, done: false }; // what to do next
let looks = []; // [x, y, direction] of the phone in the VIO's world, whenever it turned or moved
let levels = []; // [floor, ceiling] after the last maps
let known = [null, null]; // both, once they stayed where they are
let finished = []; // areas of rooms that were done, by a point inside: [x, y, area]
let resets = 0;
const timing = { vio: 0, depth: 0, plan: 0 };
const smooth = (old, now) => (old ? 0.9 * old + 0.1 * now : now);
const heights = () => Number.isFinite(plan?.floor) && Number.isFinite(plan?.ceiling);
/** The plan to show: with its walls corrected, if any was measured. */
const shown = () => (plan && measured.length ? corrected(plan, measured) : plan);
const turn = (x, y, yaw) => [Math.cos(yaw) * x + Math.sin(yaw) * y, Math.cos(yaw) * y - Math.sin(yaw) * x];

// ---------------------------------------------------------------- workers

/** What went wrong, in words that say what to do; the rest as it came. */
const fail = (message) => {
  console.error(message);
  const known = /motion sensor access/.test(message) ? "motion" : /NotAllowed|Permission denied|not allowed by the user/i.test(message) ? "camera" : /no motion sensor data/.test(message) ? "none" : /Failed to fetch|Load failed|NetworkError|Hugging Face/i.test(message) ? "network" : null;
  $("error").textContent = known ? T.problems[known] : message;
  $("error").scrollIntoView({ block: "center" });
};
const words = (err) => (err?.name === "NotAllowedError" ? `NotAllowed: ${err.message}` : String(err?.message ?? err));
// Less agreement than this between slightly other settings: in tests with real
// rooms nearly all such plans were badly wrong (docs/floor_plan.md).
const TRUSTED = 0.8;
const planner = new Worker(new URL("./plan-worker.js", import.meta.url), { type: "module" });
planner.onerror = (e) => fail(`plan: ${e.message}`);
planner.onmessage = ({ data: m }) => {
  if (m.type === "error") return fail(`plan: ${m.message}`);
  if (m.type === "agreement") {
    if (mode !== "done" || !plan) return;
    plan.agreement = m.value;
    if (m.value < TRUSTED) status(T.unsure, true);
    count();
    return;
  }
  if (m.final ? mode !== "finishing" : mode !== "camera" && mode !== "demo") return;
  plan = m;
  if (m.final) {
    plan.real = realWalls();
    mode = "done";
    document.body.classList.add("done");
    status("");
    if (!plan.rooms.length) failed();
  } else timing.plan = smooth(timing.plan, m.ms);
  planning = false;
  if (!m.final) judge();
  count();
};
let depth = null; // depth-worker.js, once the network is wanted
let wanted = null; // { backend, reason: why not the GPU }

function depthWorker() {
  depth?.terminate(); // gives back its memory
  depth = new Worker(new URL("./depth-worker.js", import.meta.url), { type: "module" });
  depth.onerror = (e) => lost(e.message || "the worker did not load");
  depth.onmessage = ({ data: m }) => {
    if (m.type === "loaded") {
      tries.over();
      network = { ...wanted, ms: m.ms };
      $("model-state").textContent = `${T.loaded} (${network.backend.toUpperCase()}, ${Math.round(m.ms)} ms${network.reason ? `, GPU: ${network.reason}` : ""})`;
      $("model-slow").textContent = m.ms > SLOW ? T.slow((m.ms / 1000).toFixed(1)) : "";
      ready(1);
    } else if (m.type === "depth") {
      timing.depth = smooth(timing.depth, m.ms);
      if (m.t !== looking) return;
      looking = null;
      if (mode === "camera" || mode === "demo") plotMap(m.t, m.width, m.map);
    } else if (m.type === "error") {
      looking = null;
      if (m.during === "load") lost(m.message);
      else fail(`depth: ${m.message}`);
    }
  };
}

/** The network did not load: on the CPU instead, if that was the GPU. */
function lost(message) {
  tries.over();
  depth?.terminate();
  depth = null;
  if (wanted?.backend === "gpu") {
    console.warn(`gpu: ${message}`);
    wanted = { backend: "cpu", reason: message.slice(0, 120) };
    getModel();
    return;
  }
  fail(`depth: ${message}`);
  modelMissing();
  $("b-model").hidden = false;
}

// ---------------------------------------------------------------- the network's file

/** How far the network's loading is, 0 to 1, or null if nobody asked yet or it
 * failed. Its button starts the camera only from a tap of its own: phones ask
 * for the motion sensors only then. */
function ready(part) {
  $("b-start").disabled = !network;
  $("b-start").textContent = network ? T.begin : part > 0 && part < 1 ? `${T.preparing} ${Math.floor(100 * part)}%` : T.preparing;
  $("got").hidden = $("first-time").hidden = !!network;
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
  depthWorker();
  depth.postMessage({ type: "load", model: buffer, backend: wanted.backend }, [buffer]);
}

async function backend() {
  if (query.has("gpu")) tries.gpuAllowed();
  const reason = query.has("cpu") ? "not wanted" : await gpuProblem(navigator, tries, query.has("gpu"));
  return { backend: reason ? "cpu" : "gpu", reason };
}

/** Loads the network, from the browser's cache or else from Hugging Face. */
async function getModel() {
  $("error").textContent = "";
  $("b-model").hidden = true;
  ready(0);
  try {
    wanted ??= await backend();
    const model = MODELS[wanted.backend], cache = await caches.open("visloc-plan").catch(() => null);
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
  wanted = await backend();
  $("first-time").textContent = T.firstTime(Math.round(MODELS[wanted.backend].bytes / 1e6));
  const cache = await caches.open("visloc-plan");
  if (await cache.match(MODELS[wanted.backend].url)) $("first-time").hidden = true;
}

// ---------------------------------------------------------------- tracking and planning

const phone = new PhoneVio(video, {
  onError: fail,
  onSession(rig) {
    planner.postMessage({ type: "start", rig });
    plan = null;
    measured = [];
    path = [];
    walked = [];
    times = [];
    areas = [];
    looks = [];
    levels = [];
    known = [null, null];
    finished = [];
    guide = { text: null, done: false };
    planning = false;
    looking = null;
    lastLook = -Infinity;
    resets = 0;
    count();
    status(mode === "demo" ? "" : T.still);
  },
  onFrame(t) {
    if (looking !== null || planning || performance.now() - lastLook < LOOK_EVERY || !sighted(phone.latest?.status)) return;
    // Without the network the demo has the maps of some frames only.
    if (!network && !demoData[demo]?.depth.maps.has(phone.demoFrame)) return;
    looking = t;
    lastLook = performance.now();
    look(t);
  },
  onResult(m) {
    timing.vio = smooth(timing.vio, m.ms);
    // Without anything in view the pose soon drifts away: no walls from there.
    const ok = sighted(m.status);
    planner.postMessage({ type: "frame", t: m.t, camera: ok ? m.camera : null, trackIds: m.trackIds, trackXY: m.trackXY, resets: m.resets });
    if (ok) {
      const at = [m.camera[4], m.camera[5]], last = path.at(-1);
      if (mode === "demo") times.push([m.t / 1e9, ...at]);
      if (!last || Math.hypot(at[0] - last[0], at[1] - last[1]) > 0.05) {
        path.push(at);
        walked.push(m.t);
      }
      const [dx, dy] = quatMatrix(m.camera).map((row) => row[2]), way = Math.atan2(dy, dx), old = looks.at(-1);
      if (!old || Math.abs(angle(way - old[2])) > 0.08 || Math.hypot(at[0] - old[0], at[1] - old[1]) > 0.3) looks.push([...at, way]);
    }
    if (m.resets !== resets) {
      // It goes on from where it was a second ago.
      while (walked.at(-1) > m.t - 1e9) {
        walked.pop();
        path.pop();
      }
    }
    if (m.resets && !posed(m.status)) status(T.lost);
    else if (mode === "demo") status(guide.done ? guide.text : ""); // its walk follows nobody
    else status(!posed(m.status) ? T.still : (guide.text ?? T.first));
    resets = m.resets;
  },
  onEnd: finish,
});
// The default suits long walks. In rooms it makes distances too short: with a
// third of it, half as wrong in 18 real ones (docs/floor_plan.md).
phone.imuNoise = 1 / 3;
// With that noise, the default for walks made one of the 18 run away.
phone.gyroJitterPower = 1;
// Nobody films a room faster; a lost estimate is then noticed sooner.
phone.maxSpeed = 2;
// A curtain or a bare wall from nearby shows nothing to follow. In a room it is
// better to stop and ask than to drift metres away on the motion sensors.
phone.maxBlind = 1;

function plotMap(t, width, map) {
  planning = true;
  planner.postMessage({ type: "depth", t, width, map });
}

async function look(t) {
  if (!network) {
    // As late as a phone's network would be.
    const { width, maps } = demoData[demo].depth, map = maps.get(phone.demoFrame);
    setTimeout(() => {
      if (looking !== t) return;
      looking = null;
      plotMap(t, width, map);
    }, 250);
    return;
  }
  const scale = Math.min(1, LOOK_SIDE / Math.min(video.videoWidth, video.videoHeight));
  const size = { resizeWidth: Math.round(video.videoWidth * scale), resizeHeight: Math.round(video.videoHeight * scale) };
  const image = await createImageBitmap(video, size);
  if (looking === t) depth.postMessage({ type: "depth", t, image }, [image]);
  else image.close();
}

/** Stops the camera, and lets the planner go over everything again. */
function finish() {
  if (mode !== "camera" && mode !== "demo") return;
  mode = "finishing";
  looking = null;
  phone.stop();
  tries.over();
  status(T.finishing);
  planner.postMessage({ type: "finish" });
}

const size = (outline) => Math.abs(outline.reduce((sum, a, i) => {
  const b = outline[(i + 1) % outline.length];
  return sum + (a[0] * b[1] - b[0] * a[1]) / 2;
}, 0));

/** The real room of the demo, laid on the plan by the two paths: turned and
 * moved, not scaled. */
function realWalls() {
  const real = demoData[demo]?.real;
  if (!real || times.length < 100) return null;
  const pairs = [];
  for (const [t, x, y] of real.path) {
    const i = times.findIndex((p) => p[0] >= t);
    if (i > 0 && times[i][0] - times[i - 1][0] < 0.5) pairs.push([x, y, times[i][1], times[i][2]]);
  }
  if (pairs.length < 30) return null;
  const mean = [0, 1, 2, 3].map((k) => pairs.reduce((sum, p) => sum + p[k], 0) / pairs.length);
  let [along, across] = [0, 0];
  for (const p of pairs) {
    const [a, b, c, d] = p.map((v, k) => v - mean[k]);
    along += a * c + b * d;
    across += a * d - b * c;
  }
  const way = Math.atan2(across, along);
  return real.outline.map(([x, y]) => {
    const [a, b] = turn(x - mean[0], y - mean[1], -way);
    return turn(a + mean[2], b + mean[3], plan.yaw);
  });
}

// ---------------------------------------------------------------- what is still missing

const inside = (outline, x, y) => outline.reduce((odd, a, i) => {
  const b = outline[(i + 1) % outline.length];
  return a[1] > y !== b[1] > y && x < a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]) ? !odd : odd;
}, false);
const long = ([a, b, x, y]) => Math.hypot(x - a, y - b);

/** How much of a room's walls was seen, 0 to 1. */
function seen(room) {
  const around = room.outline.reduce((sum, a, i) => sum + long([...a, ...room.outline[(i + 1) % room.outline.length]]), 0);
  return 1 - room.unseen.reduce((sum, s) => sum + long(s), 0) / around;
}
const complete = (room) => seen(room) >= 0.9 && !room.unseen.some((s) => long(s) > 0.8);
const angle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** Directions (of 24, in the VIO's world) the phone has not looked in from
 * inside a room. An outline can look closed before the phone went around. */
function blind(room) {
  const open = new Set(Array.from({ length: 24 }, (_, i) => i));
  for (const [x, y, way] of looks) {
    if (!inside(room.outline, ...turn(x, y, plan.yaw))) continue;
    for (const i of open) if (Math.abs(angle((i * Math.PI) / 12 - way)) < 0.35) open.delete(i);
  }
  return [...open].map((i) => (i * Math.PI) / 12);
}
/** Heights are known once they stay where they are, until they are far off. */
function settle() {
  levels = [...levels.slice(1 - STEADY), [plan.floor, plan.ceiling]];
  known = known.map((height, k) => {
    const now = levels.at(-1)[k];
    if (height !== null && Math.abs(now - height) < 0.2) return height;
    return levels.length === STEADY && levels.every((l) => Math.abs(l[k] - now) < 0.05) ? now : null;
  });
}
const steady = (k) => known[k] !== null;

/** After every map: what the room the phone is in still lacks. */
function judge() {
  const now = phone.cameraNow(), before = guide.text;
  guide = { text: null, done: false, seen: null };
  const say = (text) => (guide.text = text);
  settle();
  if (!heights() || !plan.rooms.length) say(steady(0) && steady(1) ? T.walls : now ? T[levelHint({ up: Math.asin(Math.max(-1, Math.min(1, quatMatrix(now.q)[2][2]))), moved: spread(path), floor: steady(0), ceiling: steady(1) })] : (before ?? T.levels));
  else if (!now) say(before ?? T.walls);
  else {
    const [x, y] = turn(now.p[0], now.p[1], plan.yaw), room = plan.rooms.find((r) => inside(r.outline, x, y));
    if (!room) {
      areas = [];
      say(T.toRoom);
      return;
    }
    // Done stays done, unless the room became another one.
    finished = finished.filter(([a, b, area]) => !inside(room.outline, ...turn(a, b, plan.yaw)) || (Math.abs(room.area / area - 1) < 0.12 && seen(room) > 0.75));
    if (isDone(room)) {
      guide.done = true;
      say(T.roomDone);
      return;
    }
    const missing = blind(room), whole = complete(room);
    guide.seen = Math.min(seen(room), 1 - missing.length / 24);
    // Another room, or a wall found elsewhere: start again.
    areas = [...areas.slice(1 - STEADY), room.area];
    const to = (left) => say(Math.abs(left) < 30 ? T.missing_ahead : Math.abs(left) > 135 ? T.missing_behind : left > 0 ? T.missing_left : T.missing_right);
    const degrees = (a) => (angle(a) * 180) / Math.PI;
    if (whole && missing.length > 1) {
      // The nearest direction not looked in.
      const forward = quatMatrix(now.q).map((row) => row[2]), way = Math.atan2(forward[1], forward[0]);
      const left = missing.map((m) => degrees(m - way)).reduce((a, b) => (Math.abs(b) < Math.abs(a) ? b : a));
      say(Math.abs(left) > 135 ? T.missing_behind : left > 0 ? T.missing_left : T.missing_right);
    } else if (!whole) {
      const forward = quatMatrix(now.q).map((row) => row[2]), [fx, fy] = turn(forward[0], forward[1], plan.yaw);
      const s = room.unseen.reduce((a, b) => (long(b) > long(a) ? b : a)), dx = (s[0] + s[2]) / 2 - x, dy = (s[1] + s[3]) / 2 - y;
      to(degrees(Math.atan2(fx * dy - fy * dx, fx * dx + fy * dy)));
    } else if (!steady(0) || !steady(1) || areas.length < STEADY || Math.max(...areas) > 1.04 * Math.min(...areas)) say(T.settling);
    else {
      guide.done = true;
      finished.push([now.p[0], now.p[1], room.area]);
      say(T.roomDone);
    }
  }
}

const isDone = (room) => finished.some(([a, b]) => inside(room.outline, ...turn(a, b, plan.yaw)));

/** No plan came out: what was seen, and what to do otherwise. */
function failed() {
  document.body.classList.add("empty");
  const lacks = lacking({ moved: spread(path, Infinity), floor: steady(0), ceiling: steady(1) });
  $("lacks").replaceChildren(...["lackMoved", "lackFloor", "lackCeiling", "lackWalls"].map((key) => {
    const item = document.createElement("li"), missing = lacks.includes(key);
    item.dataset.sign = missing ? "→" : "✓";
    item.classList.toggle("ok", !missing);
    item.textContent = T[key][missing ? 1 : 0];
    return item;
  }));
}

// ---------------------------------------------------------------- drawing

function fit(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = Math.min(2, devicePixelRatio);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const c = canvas.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  return [c, w, h];
}

/** The edges of the walls the phone faces, over the video. */
function drawOverlay(now) {
  const [c, w, h] = fit(overlay);
  c.clearRect(0, 0, w, h);
  if (!now || !heights() || !plan.rooms.length) return;
  const { rig } = phone, r = quatMatrix(now.q);
  const shown = Math.min(w / rig.width, h / rig.height);
  const left = (w - rig.width * shown) / 2, top = (h - rig.height * shown) / 2;
  const camera = ([x, y, z]) => {
    const d = [x - now.p[0], y - now.p[1], z - now.p[2]];
    return [0, 1, 2].map((k) => r[0][k] * d[0] + r[1][k] * d[1] + r[2][k] * d[2]);
  };
  const NEAR = 0.1;
  const line = (a, b) => {
    let [p, q] = [camera(a), camera(b)];
    if (p[2] < NEAR && q[2] < NEAR) return;
    if (p[2] < NEAR) [p, q] = [q, p];
    if (q[2] < NEAR) {
      const s = (p[2] - NEAR) / (p[2] - q[2]);
      q = p.map((v, i) => v + s * (q[i] - v));
    }
    const at = (v) => [left + ((rig.fx * v[0]) / v[2] + rig.cx + 0.5) * shown, top + ((rig.fy * v[1]) / v[2] + rig.cy + 0.5) * shown];
    c.beginPath();
    c.moveTo(...at(p));
    c.lineTo(...at(q));
    c.stroke();
  };
  const [x, y] = turn(now.p[0], now.p[1], plan.yaw);
  const room = plan.rooms.find((r) => inside(r.outline, x, y));
  if (!room) return;
  c.strokeStyle = "#3d8bff";
  c.lineWidth = 2.5;
  room.outline.forEach((a, i) => {
    const b = room.outline[(i + 1) % room.outline.length];
    // The room is on the left of its outline: only walls facing the phone.
    if ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) <= 0) return;
    const [p, q] = [turn(...a, -plan.yaw), turn(...b, -plan.yaw)];
    line([...p, plan.floor], [...q, plan.floor]);
    line([...p, plan.ceiling], [...q, plan.ceiling]);
    line([...p, plan.floor], [...p, plan.ceiling]);
    line([...q, plan.floor], [...q, plan.ceiling]);
  });
  // What is still missing, where it meets the ceiling.
  c.strokeStyle = "#ff9d1a";
  c.lineWidth = 7;
  for (const [ax, ay, bx, by] of room.unseen) line([...turn(ax, ay, -plan.yaw), plan.ceiling], [...turn(bx, by, -plan.yaw), plan.ceiling]);
}

function draw() {
  const live = mode === "camera" || mode === "demo", now = live && phone.rig && video.videoWidth ? phone.cameraNow() : null;
  if (live) drawOverlay(now);
  const yaw = plan?.yaw ?? 0, [c, w, h] = fit(paper);
  let where = null;
  if (now) {
    const forward = quatMatrix(now.q).map((row) => row[2]);
    where = { at: turn(now.p[0], now.p[1], yaw), facing: turn(forward[0], forward[1], yaw) };
  }
  const warned = !$("note").hidden && $("note").classList.contains("warning");
  drawn = drawPlan(c, w, h, shown(), { mark: mode === "done" ? mark : null, path: live ? path.map((p) => turn(...p, yaw)) : null, phone: where, areaText, pending: live ? (room) => (isDone(room) ? null : T.measuring) : null, margins: mode === "done" ? [warned ? 88 + $("note").offsetHeight : 84, 36, 158, 36] : [22, 30, 66, 30] });
}

// ---------------------------------------------------------------- page

function status(text, warning = false) {
  $("note").classList.toggle("warning", warning);
  $("status").textContent = $("note").textContent = text;
  $("status").hidden = $("note").hidden = !text;
}

function count() {
  const rooms = shown()?.rooms ?? [], total = rooms.reduce((sum, r) => sum + r.area, 0);
  $("n-rooms").textContent = rooms.length;
  $("n-total").textContent = rooms.length ? areaText(total)[0] : "–";
  const tick = (id, text, done, rest = "–") => {
    $(id).textContent = `${text} ${done ? "✓" : rest}`;
    $(id).classList.toggle("ok", !!done);
  };
  const part = guide.done ? 1 : guide.seen;
  tick("t-floor", T.floor, steady(0));
  tick("t-ceiling", T.up, steady(1));
  tick("t-walls", T.wall, guide.done, part == null ? "–" : `${Math.min(99, Math.floor(100 * part))}%`);
  $("b-finish").classList.toggle("main", rooms.length > 0 && rooms.every(complete) && guide.done);
  const walls = mode === "done" && rooms.length > 0;
  $("b-measure").hidden = !walls;
  document.body.classList.toggle("measuring", walls);
  // A plan that may be wrong is to be filmed again, not kept.
  const doubted = !walls || (plan.agreement ?? 1) < TRUSTED;
  $("b-retry").classList.toggle("main", doubted);
  $("b-image").classList.toggle("main", !doubted || !document.body.classList.contains("own"));
  if (walls) {
    const guessed = rooms.some((r) => r.unseen?.length);
    $("legend").textContent = [guessed && T.guessed, plan.real && T.real(areaText(size(plan.real))[0])].filter(Boolean).join(" ");
    $("sizes").textContent = measured.length ? `${measuredText()} ${measured.length < 2 ? T.tapAcross : ""}` : T.tap;
    const checked = plan.agreement == null ? T.checking : plan.agreement < TRUSTED ? T.unsure : T.sure;
    $("about-text").replaceChildren(...[checked, guessed && T.guessedWhy, T.measureWhy, T.rough].filter(Boolean).map((text) => Object.assign(document.createElement("div"), { textContent: text })));
  }
  $("n-ceiling").textContent = heights() ? `${(plan.ceiling - plan.floor).toFixed(2)} m` : "–";
}

// ---------------------------------------------------------------- measured walls

const measuredText = () => `${T.by(measured.map((m) => `${m.length.toFixed(2)} m`).join(", "))}${scales(measured).some((k) => Math.abs(k - 1) > DOUBTFUL) ? ` ${T.doubtful}` : ""}`;

function mark(room, wall) {
  if (asked) return asked.room === room && asked.wall === wall ? "asked" : null;
  if (measured.some((m) => m.room === room && m.wall === wall)) return "measured";
  return measurable(plan, room, wall) ? "tap" : null;
}

/** The longest wall that can be measured, across those already measured. */
function nextWall() {
  const walls = plan.rooms.flatMap((r, i) => r.outline.map((_, k) => wallOf(plan, i, k))).filter((w) => measurable(plan, w.room, w.wall));
  const across = walls.filter((w) => measured.every((m) => m.axis !== w.axis));
  return (across.length ? across : walls).reduce((a, b) => (b.length > a.length ? b : a), { length: 0 });
}

function askLength(wall) {
  if (!wall.length) return;
  asked = wall;
  const now = wallOf(shown(), wall.room, wall.wall).length;
  $("m-title").textContent = T.measureTitle(now.toFixed(2));
  $("m-length").value = "";
  $("m-problem").textContent = "";
  $("m-undo").hidden = !measured.length;
  $("measure").showModal();
}

/** The wall nearest to a tap, if it is near and can be measured. */
function tapped(e) {
  if (mode !== "done" || !plan?.rooms.length) return;
  const box = paper.getBoundingClientRect(), [x, y] = [e.clientX - box.left, e.clientY - box.top];
  const near = drawn.filter((w) => measurable(plan, w.room, w.wall)).map(({ room, wall, a, b }) => {
    const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    const u = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)));
    return { room, wall, far: Math.hypot(x - a[0] - u * dx, y - a[1] - u * dy) };
  }).reduce((a, b) => (b.far < a.far ? b : a), { far: 30 });
  if (near.far < 30) askLength(wallOf(plan, near.room, near.wall));
}

function useLength(e) {
  e.preventDefault();
  const { room, wall, axis, length: was } = asked, length = metres($("m-length").value, was);
  if (!length) {
    $("m-problem").textContent = T.notNear;
    return;
  }
  measured = [...measured.filter((m) => m.axis !== axis), { room, wall, axis, was, length }];
  $("measure").close();
  count();
}

async function begin(kind) {
  $("error").textContent = "";
  for (const id of ["b-start", "b-demo"]) $(id).disabled = true;
  mode = kind;
  document.body.classList.remove("done", "empty");
  document.body.classList.toggle("own", kind === "camera");
  timing.vio = timing.depth = timing.plan = 0;
  try {
    if (network) tries.begin(network.backend, "film");
    if (kind === "camera") await phone.startCamera();
    else {
      if (!demoData[demo]) {
        const get = (file) => fetch(`demo/${demo}/${file}`).then((r) => (r.ok ? r : Promise.reject(new Error(`${file}: ${r.status}`))));
        const [walk, maps] = await Promise.all([get("walk.json").then((r) => r.json()), get("depth.bin").then((r) => r.arrayBuffer())]);
        demoData[demo] = { ...walk, depth: readDepthFile(maps) };
      }
      await phone.startDemo(demoData[demo], `demo/${demo}/walk.mp4`);
    }
    document.body.classList.add("running");
    $("killed").textContent = "";
  } catch (err) {
    end();
    fail(words(err));
  }
}

/** The demo's last screen, as tools/record_result.mjs kept it. */
async function showResult() {
  $("error").textContent = "";
  try {
    const response = await fetch(`demo/${demo}/result.json`);
    if (!response.ok) throw new Error(`result.json: ${response.status}`);
    const kept = await response.json();
    if (mode) return;
    plan = kept;
    measured = [];
    mode = "done";
    status("");
    count();
    document.body.classList.add("running", "done");
  } catch (err) {
    fail(words(err));
  }
}

function end() {
  mode = null;
  looking = null;
  phone.stop();
  tries.over();
  document.body.classList.remove("running", "done", "empty", "own");
  status("");
  $("b-start").disabled = !network;
  $("b-demo").disabled = false;
}

function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

function saveImage() {
  const canvas = document.createElement("canvas"), [w, h] = [900, 1100];
  [canvas.width, canvas.height] = [2 * w, 2 * h];
  const c = canvas.getContext("2d");
  c.scale(2, 2);
  const best = shown();
  drawPlan(c, w, h, best, { areaText, margins: [90, 70, 110, 70], mark: (room, wall) => (measured.some((m) => m.room === room && m.wall === wall) ? "measured" : null) });
  c.textAlign = "left";
  c.fillStyle = "#22262b";
  c.font = "600 24px system-ui, sans-serif";
  const total = best.rooms.reduce((sum, r) => sum + r.area, 0);
  c.fillText(`${T.total} ${areaText(total)[0]}   ${T.ceiling} ${$("n-ceiling").textContent}`, 70, 46);
  c.font = "14px system-ui, sans-serif";
  c.fillStyle = "#62666e";
  c.fillText(T.rough, 70, h - 30);
  if (plan.rooms.some((r) => r.unseen?.length)) c.fillText(T.guessed, 70, h - 50);
  if (plan.agreement < TRUSTED) c.fillText(T.again, 70, h - 70);
  if (measured.length) c.fillText(measuredText(), 70, h - 90);
  canvas.toBlob((blob) => save(blob, "floor_plan.png"));
}

function saveData() {
  const round = (v) => Math.round(v * 1000) / 1000, best = shown();
  const doc = {
    units: "metres; estimates",
    ceiling: round(plan.ceiling - plan.floor),
    agreement: plan.agreement == null ? null : round(plan.agreement), // under 0.8: probably wrong
    measured: measured.map((m) => ({ room: m.room, wall: m.wall, length: round(m.length), estimated: round(m.was) })), // walls the rest was corrected by
    rooms: best.rooms.map((r) => ({ area: round(r.area), outline: r.outline.map((p) => p.map(round)), guessed: (r.unseen ?? []).map((s) => s.map(round)) })),
    doors: best.doors.map(([a, b, x, y]) => ({ from: [round(a), round(b)], to: [round(x), round(y)] })),
  };
  save(new Blob([JSON.stringify(doc)], { type: "application/json" }), "floor_plan.json");
}

let last = 0, nextStats = 0;
function loop(now) {
  requestAnimationFrame(loop);
  if (!mode || now - last < 28) return;
  last = now;
  draw();
  if (now > nextStats) {
    nextStats = now + 500;
    const ms = (v) => (v ? v.toFixed(0) : "–");
    $("stats").textContent = `VIO ${ms(timing.vio)} ms · ${network ? `${network.backend.toUpperCase()} ${ms(timing.depth)} ms · ` : ""}plan ${ms(timing.plan)} ms`;
  }
}
requestAnimationFrame(loop);

function choose(name) {
  demo = name;
  for (const b of document.querySelectorAll("[data-demo]")) b.setAttribute("aria-pressed", b.dataset.demo === name);
  $("demo-note").textContent = T[`${name}Note`];
}
for (const b of document.querySelectorAll("[data-demo]")) b.onclick = () => choose(b.dataset.demo);

// ?demo=home chooses the virtual home; ?speed=0.5 limits a demo's speed;
// ?result opens its result; ?debug shows how long each step takes.
phone.speed = Number(query.get("speed")) || 1;
choose(query.get("demo") === "home" ? "home" : "room");
document.body.classList.toggle("debug", query.has("debug"));
if (query.has("result")) showResult();
// For tools/record_result.mjs.
window.demoResult = () => {
  if (mode !== "done") return null;
  const { yaw, floor, ceiling, rooms, doors, real, agreement } = plan;
  if (rooms.length && agreement == null) return null;
  return { yaw, floor, ceiling, rooms, doors, agreement, ...(real && { real }) };
};

const how = (open) => {
  document.body.classList.toggle("how", open);
  scrollTo(0, 0);
};
$("b-own").onclick = () => {
  how(true);
  if (!network && !getting) getModel();
};
$("b-home").onclick = () => {
  $("error").textContent = "";
  how(false);
};
$("b-start").onclick = () => begin("camera");
$("b-retry").onclick = () => {
  end();
  begin("camera");
};
$("b-more").onclick = () => $("about").showModal();
$("b-demo").onclick = () => begin("demo");
$("b-result").onclick = showResult;
$("b-finish").onclick = finish;
$("b-back").onclick = () => {
  end();
  how(false);
};
$("b-image").onclick = saveImage;
$("b-data").onclick = saveData;
$("b-measure").onclick = () => askLength(nextWall());
paper.onclick = tapped;
$("measure").querySelector("form").onsubmit = useLength;
$("m-cancel").onclick = () => $("measure").close();
$("m-undo").onclick = () => {
  measured = [];
  $("measure").close();
  count();
};
$("measure").onclose = () => (asked = null);
$("b-model").onclick = getModel;
$("b-model-file").onclick = () => $("model-file").click();
$("model-file").onchange = async (e) => e.target.files[0] && useModel(await e.target.files[0].arrayBuffer());
document.addEventListener("visibilitychange", () => document.hidden && mode === "camera" && finish());

modelMissing();
phone.load().catch((err) => fail(words(err)));
const killed = tries.died();
if (killed) $("killed").textContent = `${killed.backend === "gpu" ? T.killedGpu : T.killed} (${killed.backend.toUpperCase()}, ${killed.stage})`;
haveModel().catch(() => {});
// A page closed or put aside was not killed by its work.
addEventListener("pagehide", tries.over);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) tries.over();
  else if (getting && !network && depth) tries.begin(wanted.backend, "load");
});
