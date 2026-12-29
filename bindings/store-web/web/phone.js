// The phone's camera and motion sensors, or a recorded demo, run through the
// browser VIO (vio/worker.js, built from bindings/wasm). Shares that page's
// per-phone calibration: what it measured and saved is used here, and the
// other way round. bindings/wasm/web/app.js explains the choices made here.
import { detectDevice, loadCalibration, saveCalibration, intrinsics, IMU_DEFAULT } from "./vio/profiles.js";

const DEG = Math.PI / 180;
const TRACK_WIDTH = 360; // short side of the frames the VIO tracks

// Device (x, y, z) rates from rotationRate's (alpha, beta, gamma).
const GYRO_AXES = {
  w3c: [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
  webkit: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
};

export const posed = (status) => status !== "init" && status !== "wait";
/** Whether the camera had a part in the pose: not the motion sensors alone, and
 * not a pose the watchdog just rejected. */
export const sighted = (status) => status === "track";

export function quatMul(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

/** Rows of the rotation matrix of [w, x, y, z]. */
export function quatMatrix([w, x, y, z]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

const matMul = (a, b) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
const transpose = (a) => [0, 1, 2].map((i) => [a[0][i], a[1][i], a[2][i]]);
const apply = (m, v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const angleDeg = (m) => Math.acos(Math.max(-1, Math.min(1, (m[0][0] + m[1][1] + m[2][2] - 1) / 2))) / DEG;

/** T_imu_cam of the back camera with the screen turned by `angle` degrees:
 * the image's axes are the device's (x, -y, -z), turned about z. */
function imuFromCamera(angle) {
  const half = (-angle * DEG) / 2;
  return quatMul([Math.cos(half), 0, 0, Math.sin(half)], [0, 1, 0, 0]);
}

function waitFor(condition, ms, message) {
  return new Promise((resolve, reject) => {
    const started = performance.now();
    const tick = () => {
      if (condition()) resolve();
      else if (performance.now() - started > ms) reject(new Error(message));
      else setTimeout(tick, 50);
    };
    tick();
  });
}

const videoConstraints = { width: { ideal: 1280 }, height: { ideal: 960 }, frameRate: { ideal: 30, max: 30 } };

/** The tracker needs the lens its focal length describes: the main camera,
 * not a virtual multi-camera device or an ultra-wide. */
async function mainCamera() {
  const any = { audio: false, video: { facingMode: { ideal: "environment" }, ...videoConstraints } };
  const stream = await navigator.mediaDevices.getUserMedia(any);
  const current = stream.getVideoTracks()[0];
  const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const backId = (label) => {
    const m = /facing back.*?(\d+)|(\d+).*facing back/i.exec(label);
    return m ? Number(m[1] ?? m[2]) : null;
  };
  const backs = cameras.filter((d) => backId(d.label) !== null).sort((a, b) => backId(a.label) - backId(b.label));
  const main = cameras.find((d) => d.label === "Back Camera") ?? backs[0];
  if (!main || main.label === current.label) return stream;
  stream.getTracks().forEach((t) => t.stop());
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: { exact: main.deviceId }, ...videoConstraints } });
  } catch {
    return navigator.mediaDevices.getUserMedia(any);
  }
}

/**
 * Callbacks:
 * - `onSession(rig)`: tracking (re)starts in a new world.
 * - `onFrame(t)`: a frame of the video was sent to the VIO; its result will
 *   carry the same `t` (ns). The video element still shows it.
 * - `onResult(result)`: vio/worker.js's result message.
 * - `onEnd()`: the demo video finished.
 * - `onError(message)`.
 */
export class PhoneVio {
  constructor(video, callbacks) {
    this.video = video;
    this.callbacks = callbacks;
    this.running = false;
    this.rig = null;
    this.demo = null;
    this.speed = 1; // of the demo, at most
    this.imuNoise = 1; // of IMU_DEFAULT's white noise, with the camera
    this.maxSpeed = 3; // m/s, with the camera: faster, and the estimate starts over
    // Seconds without anything in view, with the camera, after which it starts
    // over where it last saw something. Infinite: the motion sensors carry it on.
    this.maxBlind = Infinity;
    this.gyroJitterPower = 3; // with the camera: see vio.rs
    this.capture = document.createElement("canvas");
    this.context = this.capture.getContext("2d", { willReadFrequently: true });
    this.history = []; // { t (ms), g }
    this.batch = [];
    this.ready = null;
    this.worker = null;
    this.onMotion = this.onMotion.bind(this);
    this.onOrientation = this.onOrientation.bind(this);
  }

  /** Loads the VIO and this phone's calibration. */
  async load() {
    this.worker = new Worker(new URL("./vio/worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = (e) => this.onMessage(e.data);
    this.worker.onerror = (e) => this.callbacks.onError(e.message || "the VIO worker did not load");
    this.worker.postMessage({ type: "init", threads: true });
    this.device = await detectDevice();
    this.calibration = loadCalibration(this.device);
  }

  onMessage(m) {
    if (m.type === "ready") this.ready = m;
    else if (m.type === "started") {
      this.gpu = m.gpu;
      this.starting = false;
    }
    else if (m.type === "dropped") this.inflight = Math.max(0, this.inflight - 1);
    else if (m.type === "error") {
      if (m.frameT != null) this.inflight = Math.max(0, this.inflight - 1);
      this.callbacks.onError(m.message);
    } else if (m.type === "log") console.log("[vio]", m.message);
    else if (m.type === "result") {
      this.inflight = Math.max(0, this.inflight - 1);
      // Results of the session before a restart are of no use.
      if (!this.running || this.starting) return;
      this.latest = m;
      if (m.sync && !this.demo && this.onSync(m.sync)) return;
      this.callbacks.onResult(m);
    }
  }

  // --- starting and stopping

  /** To be called straight from a tap: iOS asks for motion access only then. */
  async startCamera() {
    const asks = [globalThis.DeviceMotionEvent, globalThis.DeviceOrientationEvent]
      .filter((e) => e?.requestPermission)
      .map((e) => e.requestPermission().catch(String));
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("no camera access in this browser (https needed)");
    const stream = mainCamera();
    stream.catch(() => {});
    if ((await Promise.all(asks)).some((a) => a !== "granted")) {
      stream.then((s) => s.getTracks().forEach((t) => t.stop()), () => {});
      throw new Error("motion sensor access was denied");
    }
    this.demo = null;
    this.stream = await stream;
    this.lastMotion = null;
    this.motionPeriod = 0;
    this.history = [];
    this.gyroSwitches = this.syncs = 0;
    addEventListener("devicemotion", this.onMotion);
    addEventListener("deviceorientation", this.onOrientation);
    this.video.srcObject = this.stream;
    await this.video.play();
    await waitFor(() => this.video.videoWidth > 0, 5000, "the camera did not start");
    await waitFor(() => this.history.length > 10, 10000, "no motion sensor data (a phone is needed)");
    await waitFor(() => this.ready, 20000, "the VIO did not load");
    this.beginSession();
  }

  /** `demo`: { fps, frameTimes (s), imu: [[t, gx, gy, gz, ax, ay, az]], rig }. */
  async startDemo(demo, url) {
    this.demo = { ...demo, next: 0 };
    this.demoFrame = undefined;
    this.lost = 0; // frames of the demo left out
    this.video.srcObject = null;
    this.video.src = url;
    await waitFor(() => this.ready, 20000, "the VIO did not load");
    this.video.onended = () => {
      this.running = false;
      this.callbacks.onEnd();
    };
    this.video.load();
    await waitFor(() => this.video.readyState >= 2, 15000, "the demo video did not load");
    this.beginSession();
    await this.video.play();
    this.video.playbackRate = Math.min(this.speed, 0.4);
  }

  stop() {
    this.running = false;
    removeEventListener("devicemotion", this.onMotion);
    removeEventListener("deviceorientation", this.onOrientation);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.onended = null;
    this.video.pause();
    this.video.srcObject = null;
    this.video.removeAttribute("src");
    this.batch = [];
    this.demo = null;
    this.worker.postMessage({ type: "stop" });
  }

  beginSession() {
    const { videoWidth: vw, videoHeight: vh } = this.video;
    if (this.demo) {
      this.rig = this.demo.rig;
      this.batch = [];
    } else {
      const scale = TRACK_WIDTH / Math.min(vw, vh);
      const width = Math.round(vw * scale), height = Math.round(vh * scale);
      const angle = screen.orientation?.angle ?? window.orientation ?? 0;
      this.accelSign = this.decideAccelSign();
      this.rig = {
        width, height, ...intrinsics(width, height, this.calibration.focal35),
        distortion: [0, 0, 0, 0],
        imuFromCamera: [...imuFromCamera(angle), ...this.calibration.cameraOffset],
        imuRateHz: Math.max(20, Math.round(this.motionPeriod > 0 ? 1000 / this.motionPeriod : 60)),
        ...IMU_DEFAULT,
        accelNoise: IMU_DEFAULT.accelNoise * this.imuNoise,
        gyroNoise: IMU_DEFAULT.gyroNoise * this.imuNoise,
        frameRateHz: 30,
      };
    }
    this.capture.width = this.rig.width;
    this.capture.height = this.rig.height;
    this.recentSync = [];
    this.latest = null;
    this.inflight = 0;
    this.lastKey = null;
    this.lastFrame = 0;
    this.starting = true;
    this.worker.postMessage({
      type: "start", rig: this.rig, gpu: true, estimateEvery: 1, loops: false,
      watchdog: {
        enabled: true, stillStart: !this.demo, stillHold: true, maxSpeed: this.demo ? 3 : this.maxSpeed,
        ...(!this.demo && { gyroJitterPower: this.gyroJitterPower }),
        ...(!this.demo && this.maxBlind < Infinity && { maxBlindSeconds: this.maxBlind, carryOver: false }),
      },
    });
    if (!this.demo) {
      // The first frame's attitude averages the half second before it.
      const since = (this.lastMotion?.t ?? 0) - 600;
      this.batch = this.history.filter((s) => s.t > since).flatMap((s) => [Math.round(s.t * 1e6), ...s.g, ...s.a]);
      this.flush();
    }
    this.callbacks.onSession(this.rig);
    if (!this.running) {
      this.running = true;
      this.schedule();
    }
  }

  // --- motion sensors

  onOrientation(e) {
    if (e.beta != null) this.orientation = { beta: e.beta * DEG, gamma: e.gamma * DEG };
  }

  /** +1 if the accelerometer reads +g up at rest (W3C), -1 if it reads gravity. */
  decideAccelSign() {
    if (Math.abs(this.calibration.accelSign) === 1) return this.calibration.accelSign;
    const a = this.lastAccel, o = this.orientation;
    let up = Math.abs(a[1]) > Math.abs(a[2]) ? [0, 1, 0] : [0, 0, 1];
    if (o) up = [-Math.cos(o.beta) * Math.sin(o.gamma), Math.sin(o.beta), Math.cos(o.beta) * Math.cos(o.gamma)];
    return a[0] * up[0] + a[1] * up[1] + a[2] * up[2] >= 0 ? 1 : -1;
  }

  onMotion(e) {
    const a = e.accelerationIncludingGravity, r = e.rotationRate;
    if (a?.x == null || r?.alpha == null) return;
    const now = performance.now();
    this.eventClock ??= Math.abs(e.timeStamp - now) < 1000;
    const raw = this.eventClock ? e.timeStamp : now;
    // Smooth the jitter of the times towards the event period.
    let t = raw;
    if (!this.motionPeriod) this.motionPeriod = e.interval > 0 ? (e.interval < 1 ? e.interval * 1000 : e.interval) : 16.67;
    if (this.lastMotion) {
      const gap = raw - this.lastMotion.raw;
      if (gap > 0 && gap < 200) this.motionPeriod += 0.02 * (gap - this.motionPeriod);
      const model = this.lastMotion.t + this.motionPeriod;
      t = model + 0.1 * (raw - model);
      if (Math.abs(t - raw) > 40) t = raw;
      t = Math.max(t, this.lastMotion.t + 0.25 * this.motionPeriod);
    }
    this.lastMotion = { t, raw };
    this.lastAccel = [a.x, a.y, a.z];
    const s = this.accelSign ?? 1;
    const g = apply(GYRO_AXES[this.calibration.gyroAxes], [r.alpha, r.beta, r.gamma]).map((v) => v * DEG);
    this.addImu(t, g, [s * a.x, s * a.y, s * a.z]);
  }

  addImu(t, g, a) {
    this.history.push({ t, g, a });
    if (this.history.length > 240) this.history.shift();
    if (!this.running) return;
    this.batch.push(Math.round(t * 1e6), ...g, ...a);
    if (this.batch.length >= 21) this.flush();
  }

  flush() {
    if (!this.batch.length) return;
    const samples = new Float64Array(this.batch);
    this.batch = [];
    this.worker.postMessage({ type: "imu", samples: samples.buffer }, [samples.buffer]);
  }

  // --- frames

  schedule() {
    if (!this.running) return;
    if (this.video.requestVideoFrameCallback) this.video.requestVideoFrameCallback((now, meta) => this.onVideoFrame(now, meta));
    else requestAnimationFrame((now) => this.onVideoFrame(now, null));
  }

  onVideoFrame(now, meta) {
    if (!this.running) return;
    this.schedule();
    const key = meta && `${meta.presentedFrames}/${meta.mediaTime}`;
    if (key && key === this.lastKey) return;
    this.lastKey = key;
    let t; // ms
    if (this.demo) {
      const { frameTimes, fps, imu } = this.demo;
      const before = this.demoFrame;
      this.demoFrame = Math.min(frameTimes.length - 1, Math.round((meta?.mediaTime ?? this.video.currentTime) * fps));
      t = frameTimes[this.demoFrame] * 1000;
      this.pace(this.demoFrame - before > 1);
      while (this.demo.next < imu.length && imu[this.demo.next][0] * 1000 <= t + 50) {
        const [ts, gx, gy, gz, ax, ay, az] = imu[this.demo.next++];
        this.addImu(ts * 1000, [gx, gy, gz], [ax, ay, az]);
      }
      this.flush();
    } else {
      const near = (v) => Number.isFinite(v) && Math.abs(v - performance.now()) < 1000;
      t = (near(meta?.captureTime) ? meta.captureTime : near(meta?.presentationTime) ? meta.presentationTime : now) + this.calibration.timeOffsetMs;
    }
    if (t <= this.lastFrame) return;
    this.lastFrame = t;
    if (this.inflight >= 2) return; // the VIO is behind
    const { width, height } = this.rig;
    this.context.drawImage(this.video, 0, 0, width, height);
    const rgba = this.context.getImageData(0, 0, width, height).data;
    const gray = new Uint8Array(width * height);
    for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
    this.flush();
    this.inflight++;
    const ns = Math.round(t * 1e6);
    this.worker.postMessage({ type: "frame", t: ns, gray: gray.buffer, width, height }, [gray.buffer]);
    this.callbacks.onFrame(ns);
  }

  /** Plays the demo as fast as this device keeps up with: with frames left
   * out its result would be worse. */
  pace(skipped) {
    const lost = skipped || this.inflight >= 2;
    this.lost += lost;
    const rate = this.video.playbackRate * (lost ? 0.93 : this.inflight ? 0.98 : 1.006);
    this.video.playbackRate = Math.max(0.2, Math.min(this.speed, rate));
  }

  /** The camera's pose `{ q, p }` at the frame on screen: the last result,
   * turned on by the gyroscope and moved on at its velocity. */
  cameraNow() {
    const m = this.latest;
    if (!m || !posed(m.status)) return null;
    let q = Array.from(m.camera.slice(0, 4));
    const from = m.t / 1e6, dt = Math.min(200, Math.max(0, this.lastFrame - from));
    const inverse = [this.rig.imuFromCamera[0], ...this.rig.imuFromCamera.slice(1, 4).map((v) => -v)];
    const cameraFromImu = quatMatrix(inverse);
    let last = from;
    for (const s of this.history) {
      if (s.t <= from || s.t > from + dt) continue;
      const w = apply(cameraFromImu, s.g.map((v, i) => v - m.gyroBias[i])).map((v) => (v * (s.t - last)) / 2000);
      q = quatMul(q, [1, ...w]);
      last = s.t;
    }
    const norm = Math.hypot(...q);
    return { q: q.map((v) => v / norm), p: [0, 1, 2].map((i) => m.camera[4 + i] + (m.velocity[i] * dt) / 1000) };
  }

  // --- calibration from the images (bindings/wasm/src/sync.rs)

  /** Corrects swapped gyroscope axes and the camera's time offset; true if
   * tracking was restarted. */
  onSync(e) {
    const c = this.calibration;
    if (this.gyroSwitches < 2 && e.correlation > 0.9 && e.axisSpread >= 0.3 && e.intervals >= 200 && e.rotationErrorDeg > 45) {
      const other = c.gyroAxes === "w3c" ? "webkit" : "w3c";
      const measured = quatMatrix(Array.from(e.imuFromCamera));
      const turned = matMul(matMul(GYRO_AXES[other], transpose(GYRO_AXES[c.gyroAxes])), measured);
      if (angleDeg(matMul(transpose(quatMatrix(this.rig.imuFromCamera.slice(0, 4))), turned)) <= 30) {
        c.gyroAxes = other;
        this.gyroSwitches++;
        saveCalibration(this.device, c);
        this.history = [];
        this.beginSession();
        return true;
      }
    }
    this.recentSync = [...this.recentSync, e.offsetMs].slice(-3);
    const steady = this.recentSync.length === 3 && Math.max(...this.recentSync) - Math.min(...this.recentSync) < 4;
    const solid = e.correlation > 0.93 && e.intervals >= 250 && e.rateRadS > 0.15 && steady;
    if (!solid || Math.abs(e.offsetMs) < 15 || this.syncs >= 2) return false;
    c.timeOffsetMs = Math.round(c.timeOffsetMs + e.offsetMs);
    this.syncs++;
    saveCalibration(this.device, c);
    this.beginSession();
    return true;
  }
}
