// The splat on the live page: picks keyframes from the tracker's results,
// hands them with their colour frames to splat-worker.js, shows the preview
// while filming and the finished splat full screen, to look round in.
import * as THREE from "three";
import { OrbitControls } from "three";

const query = new URLSearchParams(location.search);
// Training images at this long side (`?splat-size=`), at most this many
// gaussians (`?splat-max=`). The final training takes each photo about
// `perPhoto` times, within `seconds` ([at least, at most]; `?splat-seconds=`
// sets both) and `steps`.
const OPTIONS = {
  maxSize: Number(query.get("splat-size")) || 480,
  maxGaussians: Number(query.get("splat-max")) || 60000,
  seconds: Number(query.get("splat-seconds")) ? Array(2).fill(Number(query.get("splat-seconds"))) : [30, 90],
  perPhoto: 20,
  steps: [300, 3000],
};
// A keyframe every so far or so much turning, whichever is first; of the
// frames in between, the sharpest. No more than `max` (memory).
const STEP = { metres: 0.12, degrees: 9, max: 240 };
// Fewer keyframes than this make a poor splat.
export const ENOUGH = 20;
const DEG = Math.PI / 180;

/** Whether this browser and host have what the splat needs. */
export async function available() {
  if (!navigator.gpu) return false;
  try {
    return (await fetch("pkg-splat/visloc_sfm_web_bg.wasm", { method: "HEAD" })).ok;
  } catch {
    return false;
  }
}

/** Mean gradient of every other pixel of an RGBA frame's green: blurred
 * frames of a place have less. */
function sharpness(rgba, width, height) {
  let sum = 0;
  for (let y = 0; y < height - 2; y += 2) {
    for (let i = 4 * y * width + 1, end = i + 4 * (width - 2); i < end; i += 8) {
      sum += Math.abs(rgba[i] - rgba[i + 8]) + Math.abs(rgba[i] - rgba[i + 8 * width]);
    }
  }
  return sum;
}

/** Metres and degrees between two poses `[qw, qx, qy, qz, tx, ty, tz]`. */
function apart(a, b) {
  const dot = Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]));
  return [Math.hypot(a[4] - b[4], a[5] - b[5], a[6] - b[6]), (2 * Math.acos(dot)) / DEG];
}

/** One splat, from the first keyframe to the finished view. `ui` has the
 * elements `panel` (the preview goes in), `full` (the finished splat) and
 * `text`; `onState(state, info)` hears "film", "train", "done", "error"
 * and "restart" (tracking was lost with few keyframes: begin again).
 * With `kept`, `{ info, view, files }` of a finished one, it shows that. */
export class SplatSession {
  constructor(rig, ui, onState, kept = null) {
    this.ui = ui;
    this.onState = onState;
    this.state = "film";
    this.rig = rig;
    this.frames = new Map(); // time (ns) -> RGBA of the frames the tracker has
    this.last = null; // the last keyframe's pose
    this.best = null; // the sharpest frame since
    this.count = 0;
    this.landmarks = null;
    this.resets = null;
    this.files = null;
    this.canMore = false; // the finished run can go on
    this.info = {};
    this.raf = 0;
    this.worker = new Worker("splat-worker.js", { type: "module" });
    this.worker.onmessage = (e) => this.onMessage(e.data);
    this.worker.onerror = (e) => this.onMessage({ type: "error", message: e.message || "the splat worker stopped", fatal: true });
    if (kept) {
      this.state = "open";
      this.kept = kept;
      ui.full.hidden = false;
      const canvas = this.canvas(ui.full);
      this.worker.postMessage({ cmd: "open", canvas, ply: kept.files.ply, view: this.viewSize() }, [canvas]);
      this.say("opening the splat…");
      return;
    }
    const canvas = this.canvas(ui.panel);
    this.worker.postMessage({
      cmd: "start", canvas, maxSize: OPTIONS.maxSize, maxGaussians: OPTIONS.maxGaussians,
      camera: { width: rig.width, height: rig.height, fx: rig.fx, fy: rig.fy, cx: rig.cx, cy: rig.cy, distortion: rig.distortion ?? [0, 0, 0, 0] },
    }, [canvas]);
    ui.panel.hidden = false;
    this.say("move around to begin");
  }

  canvas(parent) {
    parent.querySelector("canvas")?.remove();
    const canvas = document.createElement("canvas");
    parent.prepend(canvas);
    this.element = canvas;
    return canvas.transferControlToOffscreen();
  }

  /** The full view's size, and its canvas's pixels per CSS pixel. */
  viewSize() {
    const size = [Math.max(1, this.ui.full.clientWidth), Math.max(1, this.ui.full.clientHeight)];
    // About a million pixels: the sorting and blending of the splats is per pixel.
    return { size, ratio: Math.min(devicePixelRatio, Math.sqrt(1.2e6 / (size[0] * size[1]))) };
  }

  say(text) {
    this.ui.text.textContent = text;
  }

  /** A frame that goes to the tracker, at time `t` (ns), in colour. */
  frame(t, rgba) {
    if (this.state !== "film") return;
    this.frames.set(t, rgba);
    // Frames the tracker dropped have no result.
    for (const old of this.frames.keys()) {
      if (this.frames.size <= 6) break;
      this.frames.delete(old);
    }
  }

  /** The tracker's result for one of them. */
  result(m) {
    const rgba = this.frames.get(m.t);
    this.frames.delete(m.t);
    if (this.state !== "film") return;
    if (this.resets !== null && m.resets !== this.resets && this.count) {
      // A restarted tracker has another world: what is filmed so far is one
      // splat, or too little for one.
      if (this.count < ENOUGH) return this.onState("restart", { keyframes: this.count });
      this.lost = true;
      this.say(`tracking was lost: tap Finish to train on the ${this.count} photos so far`);
      return;
    }
    this.resets = m.resets;
    if (this.lost) return;
    if (m.landmarks) this.landmarks = { ids: m.landmarkIds.slice(), xyz: m.landmarks.slice() };
    if (m.status !== "track") return;
    this.worker.postMessage({ cmd: "look", pose: m.camera });
    if (!rgba || !this.landmarks || this.count >= STEP.max) return;
    const [metres, degrees] = this.last ? apart(this.last, m.camera) : [Infinity, Infinity];
    const moved = Math.max(metres / STEP.metres, degrees / STEP.degrees);
    if (moved < 0.5) return;
    const score = sharpness(rgba, this.rig.width, this.rig.height);
    if (!this.best || score > this.best.score) {
      this.best = { score, pose: m.camera, rgba, trackIds: m.trackIds.slice(), trackXY: m.trackXY.slice() };
    }
    if (moved < 1) return;
    const { pose, rgba: image, trackIds, trackXY } = this.best;
    this.worker.postMessage({ cmd: "keyframe", pose, rgba: image, trackIds, trackXY, landmarkIds: this.landmarks.ids, landmarks: this.landmarks.xyz }, [image.buffer]);
    this.last = pose;
    this.best = null;
    this.count++;
  }

  /** The filming is over: the final training, full screen. */
  finish() {
    if (this.state !== "film") return;
    this.state = "train";
    this.frames.clear();
    this.ui.panel.hidden = true;
    this.ui.full.hidden = false;
    const canvas = this.canvas(this.ui.full);
    this.worker.postMessage({ cmd: "finish", canvas, seconds: OPTIONS.seconds, perPhoto: OPTIONS.perPhoto, steps: OPTIONS.steps, view: this.viewSize() }, [canvas]);
    this.say("refining the path…");
    this.onState("train", this.info);
  }

  /** End the final training with what there is. */
  enough() {
    this.worker.postMessage({ cmd: "stop" });
  }

  /** Train the finished splat for as long again. */
  more() {
    if (this.state !== "done" || !this.canMore) return;
    this.state = "train";
    this.worker.postMessage({ cmd: "more" });
    this.onState("train", this.info);
  }

  /** The finished splat as it is on the screen, an ImageData (or null). */
  picture() {
    return new Promise((resolve) => {
      this.onPicture = resolve;
      this.worker.postMessage({ cmd: "picture" });
    });
  }

  close() {
    this.state = "closed";
    cancelAnimationFrame(this.raf);
    this.controls?.dispose();
    this.worker.terminate();
    for (const el of [this.ui.panel, this.ui.full]) {
      el.querySelector("canvas")?.remove();
      el.hidden = true;
    }
  }

  onMessage(m) {
    if (this.state === "closed") return;
    if (m.type === "capture") {
      this.info.keyframes = m.keyframes;
      this.info.mapped = m.mapped;
      if (this.state === "film" && !this.lost && !this.info.gaussians) this.say(`${m.keyframes} photos, ${m.mapped} points`);
    } else if (m.type === "preview") {
      this.info.gaussians = m.gaussians;
      if (this.state === "film" && !this.lost) this.say(`${this.info.keyframes} photos · ${m.gaussians.toLocaleString()} gaussians`);
    } else if (m.type === "picture") {
      this.onPicture?.(m.rgba ? new ImageData(new Uint8ClampedArray(m.rgba.buffer), m.width, m.height) : null);
      this.onPicture = null;
    } else if (m.type === "refined") {
      this.info.refined = { focal: m.focal, rms: m.rms, ms: Math.round(m.ms) };
    } else if (m.type === "train") {
      this.say(`training ${m.step} / ${m.total} · ${m.gaussians.toLocaleString()} gaussians · ${(m.ms / 1000).toFixed(0)} s`);
    } else if (m.type === "done") {
      this.state = "done";
      this.canMore = true;
      this.files = { ply: m.ply, splat: m.splat };
      Object.assign(this.info, { gaussians: m.gaussians, steps: m.step, ms: Math.round(m.ms) });
      this.sayDone();
      if (m.view) {
        this.view = m.view;
        this.info.size = [m.view.width, m.view.height];
      }
      if (!this.controls) this.orbit(m.view);
      this.onState("done", this.info);
    } else if (m.type === "opened") {
      this.state = "done";
      ({ info: this.info, view: this.view, files: this.files } = this.kept);
      this.sayDone();
      this.orbit(this.view);
      this.onState("done", this.info);
    } else if (m.type === "error") {
      console.error("splat:", m.message);
      this.say(`splat: ${m.message}`);
      if (this.files) {
        // Training on failed: the splat from before can still be saved.
        this.state = "done";
        this.canMore = false;
        this.onState("done", this.info);
      } else if (m.fatal || this.state === "train") {
        this.state = "error";
        this.onState("error", { ...this.info, message: m.message });
      }
    }
  }

  sayDone() {
    const { gaussians, keyframes, steps, ms } = this.info;
    this.say(`${gaussians.toLocaleString()} gaussians from ${keyframes} photos after ${steps} steps in ${(ms / 1000).toFixed(1)} s · drag to look round`);
  }

  /** Look round from a keyframe's camera (rows of [R | t], y down, z ahead). */
  orbit(view) {
    const { clientWidth: w, clientHeight: h } = this.ui.full;
    const [r, t] = [(i) => new THREE.Vector3(...view.pose.slice(4 * i, 4 * i + 3)), (i) => view.pose[4 * i + 3]];
    const scale = Math.max(w / view.width, h / view.height); // object-fit: cover
    const camera = new THREE.PerspectiveCamera((2 * Math.atan(h / 2 / (view.focal * scale))) / DEG, w / h, 0.01, 100);
    const centre = new THREE.Vector3();
    for (let i = 0; i < 3; i++) centre.addScaledVector(r(i), -t(i));
    camera.up.set(0, 0, 1); // the tracker's world is upright
    camera.position.copy(centre);
    this.controls = new OrbitControls(camera, this.element);
    this.controls.target.copy(centre).addScaledVector(r(2), 1.5);
    this.controls.update();
    let sent = "";
    const tick = () => {
      this.raf = requestAnimationFrame(tick);
      this.controls.update();
      camera.updateMatrixWorld();
      const e = camera.matrixWorldInverse.elements;
      const row = (i, s) => [0, 1, 2, 3].map((c) => s * e[4 * c + i]);
      const pose = [...row(0, 1), ...row(1, -1), ...row(2, -1)];
      const size = [this.ui.full.clientWidth, this.ui.full.clientHeight];
      const key = `${pose}|${size}`;
      if (key === sent) return;
      sent = key;
      this.worker.postMessage({ cmd: "camera", pose, size, focal: size[1] / 2 / Math.tan((camera.fov * DEG) / 2) });
    };
    tick();
  }
}
