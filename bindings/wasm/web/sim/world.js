// The simulator's motion: the camera's poses on a fixed IMU clock (from a
// scene's scripted path or from the keys) and the IMU readings those poses
// produce, plus the small rotation toolkit the other modules share.
//
// Conventions match the VIO (src/web.rs): the world is gravity-aligned with
// +z up; the camera frame is OpenCV's (x right, y down, z forward); the IMU
// frame is a phone's held upright with the camera out of the back (x right,
// y up, z toward the viewer), so R_imu_cam = diag(1, -1, -1). Rotations are
// row-major 3x3 arrays.

export const GRAVITY = 9.81;

// ------------------------------------------------------------------ math

export const mat = {
  mul(a, b) {
    const r = new Array(9);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    return r;
  },
  t(a) {
    return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
  },
  apply(a, v) {
    return [a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2]];
  },
  /** exp of a rotation vector. */
  exp(w) {
    const th = Math.hypot(w[0], w[1], w[2]);
    const K = [0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0];
    const K2 = mat.mul(K, K);
    const a = th < 1e-8 ? 1 - (th * th) / 6 : Math.sin(th) / th;
    const b = th < 1e-8 ? 0.5 - (th * th) / 24 : (1 - Math.cos(th)) / (th * th);
    return [1, 0, 0, 0, 1, 0, 0, 0, 1].map((v, i) => v + a * K[i] + b * K2[i]);
  },
  /** log of a rotation (a rotation vector). */
  log(R) {
    const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2));
    const th = Math.acos(c);
    const s = th < 1e-8 ? 0.5 * (1 + (th * th) / 6) : th / (2 * Math.sin(th));
    return [(R[7] - R[5]) * s, (R[2] - R[6]) * s, (R[3] - R[1]) * s];
  },
  rz(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [c, -s, 0, s, c, 0, 0, 0, 1];
  },
  ry(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [c, 0, s, 0, 1, 0, -s, 0, c];
  },
  rx(a) {
    const c = Math.cos(a), s = Math.sin(a);
    return [1, 0, 0, 0, c, -s, 0, s, c];
  },
  fromQuat(q) {
    const [w, x, y, z] = q;
    return [
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ];
  },
};

/** Camera axes in a body frame with x forward, y left, z up. */
const BODY_FROM_CAM = [0, 0, 1, -1, 0, 0, 0, -1, 0];
/** R_imu_cam (and R_cam_imu: it is its own inverse). */
export const IMU_FROM_CAM = [1, 0, 0, 0, -1, 0, 0, 0, -1];
/** The same as the rig's `imuFromCamera`, [qw, qx, qy, qz, tx, ty, tz]. */
export const IMU_FROM_CAM_POSE = [0, 1, 0, 0, 0, 0, 0];

/** R_world_cam of a camera looking along yaw (from +x, counter-clockwise),
 * pitch (up positive) and roll (about the optical axis). */
export function cameraRotation(yaw, pitch, roll) {
  return mat.mul(mat.mul(mat.mul(mat.rz(yaw), mat.ry(-pitch)), mat.rx(roll)), BODY_FROM_CAM);
}

/** A seeded random number generator (mulberry32). */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rand) {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// ------------------------------------------------------------------ motion

const smoothstep = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));

export class Motion {
  /** `path`: a scene path ({ pose(s) }), or null to drive by the keys from
   * `manual` ({ p, yaw, min, max }). */
  constructor({ path, manual, imuRate, startStill = 1.0, rampSeconds = 2.0, controls }) {
    this.path = path;
    this.limits = manual;
    this.dt = 1 / imuRate;
    this.startStill = startStill;
    this.ramp = rampSeconds;
    this.controls = controls; // live object: { speed, keys, shake... }
    this.poses = new Map(); // step -> { p, R }
    this.next = 0; // next step to generate
    this.s = 0; // path parameter
    this.speed = 0; // smoothed speed multiplier
    this.shakes = []; // { start, end } in seconds
    this.manual = { p: [...manual.p], v: [0, 0, 0], yaw: manual.yaw, pitch: 0, yawRate: 0, pitchRate: 0 };
  }

  shake(at, seconds = 2) {
    this.shakes.push({ start: at, end: at + seconds });
  }

  /** The pose at `step`, generating up to it. */
  pose(step) {
    while (this.next <= step) this.generate();
    return this.poses.get(step);
  }

  /** The pose at a fractional step: positions interpolated linearly,
   * rotations along the geodesic. */
  poseAt(step) {
    const k = Math.floor(step), f = step - k;
    const a = this.pose(k);
    if (f < 1e-9) return a;
    const b = this.pose(k + 1);
    const w = mat.log(mat.mul(mat.t(a.R), b.R)).map((v) => v * f);
    return { p: a.p.map((v, i) => v + (b.p[i] - v) * f), R: mat.mul(a.R, mat.exp(w)) };
  }

  forget(before) {
    for (const k of this.poses.keys()) if (k < before) this.poses.delete(k);
  }

  generate() {
    const k = this.next++;
    const t = k * this.dt;
    const c = this.controls;
    let p, R;
    if (!this.path) {
      ({ p, R } = this.manualStep());
    } else {
      // Start at rest (Basalt starts its window at zero velocity), then ease in.
      const ramp = smoothstep((t - this.startStill) / this.ramp);
      this.speed += (c.speed - this.speed) * (1 - Math.exp(-this.dt / 0.5));
      this.s += this.dt * ramp * this.speed;
      const q = this.path.pose(this.s);
      p = q.p;
      R = cameraRotation(q.yaw, q.pitch, q.roll);
    }
    // Hand shake: a few seconds of 4-11 Hz tremor, eased in and out.
    let shake = 0;
    for (const s of this.shakes) {
      if (t < s.start || t > s.end) continue;
      const u = (t - s.start) / (s.end - s.start);
      shake = Math.max(shake, Math.sin(Math.PI * u) ** 2);
    }
    if (shake > 0) {
      const a = shake * c.shakeAmp;
      const w = [
        0.020 * Math.sin(2 * Math.PI * 7.3 * t) + 0.012 * Math.sin(2 * Math.PI * 10.7 * t + 1),
        0.018 * Math.sin(2 * Math.PI * 5.1 * t + 2) + 0.010 * Math.sin(2 * Math.PI * 9.4 * t),
        0.015 * Math.sin(2 * Math.PI * 4.3 * t + 0.5),
      ].map((v) => v * a);
      R = mat.mul(R, mat.exp(w));
      p = [p[0] + 0.004 * a * Math.sin(2 * Math.PI * 6.1 * t), p[1] + 0.004 * a * Math.sin(2 * Math.PI * 8.3 * t + 1), p[2] + 0.003 * a * Math.sin(2 * Math.PI * 4.7 * t + 2)];
    }
    this.poses.set(k, { p, R });
  }

  manualStep() {
    const m = this.manual, c = this.controls, dt = this.dt;
    const key = (k) => (c.keys.has(k) ? 1 : 0);
    const fwd = key("forward") - key("back");
    const side = key("left") - key("right");
    const up = key("up") - key("down");
    const vmax = 0.9 * c.speed;
    const cy = Math.cos(m.yaw), sy = Math.sin(m.yaw);
    const vdes = [vmax * (fwd * cy - side * sy), vmax * (fwd * sy + side * cy), 0.6 * vmax * up];
    const a = 1 - Math.exp(-dt / 0.35);
    for (let i = 0; i < 3; i++) m.v[i] += (vdes[i] - m.v[i]) * a;
    const yr = 0.9 * c.speed * (key("turnLeft") - key("turnRight"));
    const pr = 0.6 * c.speed * (key("lookUp") - key("lookDown"));
    m.yawRate += (yr - m.yawRate) * a;
    m.pitchRate += (pr - m.pitchRate) * a;
    m.yaw += m.yawRate * dt;
    m.pitch = Math.max(-0.9, Math.min(0.9, m.pitch + m.pitchRate * dt));
    for (let i = 0; i < 3; i++) m.p[i] += m.v[i] * dt;
    // Soft walls: the camera stops at the scene's limits instead of passing
    // through.
    const { min, max } = this.limits;
    for (let i = 0; i < 3; i++) {
      if (m.p[i] < min[i] || m.p[i] > max[i]) {
        m.p[i] = Math.max(min[i], Math.min(max[i], m.p[i]));
        m.v[i] *= 0.5;
      }
    }
    return { p: [...m.p], R: cameraRotation(m.yaw, m.pitch, 0) };
  }

  /** The true IMU reading at `step`, before noise and bias: gyroscope
   * (rad/s) and specific force (m/s², +g up at rest) in the IMU frame. */
  imuTrue(step) {
    const a = this.pose(step - 1), b = this.pose(step), c = this.pose(step + 1);
    const Ra = mat.mul(a.R, IMU_FROM_CAM), Rb = mat.mul(b.R, IMU_FROM_CAM), Rc = mat.mul(c.R, IMU_FROM_CAM);
    const w = mat.log(mat.mul(mat.t(Ra), Rc)).map((v) => v / (2 * this.dt));
    const acc = [0, 1, 2].map((i) => (a.p[i] - 2 * b.p[i] + c.p[i]) / (this.dt * this.dt));
    acc[2] += GRAVITY;
    return { gyro: w, accel: mat.apply(mat.t(Rb), acc) };
  }
}
