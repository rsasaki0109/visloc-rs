// The synthetic world of the simulator: a textured room, the camera's
// motion through it on a fixed IMU clock, the IMU measurements that motion
// produces, and a WebGL2 renderer that draws what the camera sees.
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

// ------------------------------------------------------------------ scene

/** The room: x in [-5, 5], y in [-4, 4], z in [0, 3]. */
export const ROOM = { x: 5, y: 4, h: 3 };
/** Furniture: [center x, center y, size x, size y, height]. */
export const BOXES = [
  [3.9, 2.9, 1.2, 1.0, 2.2],
  [-3.9, -2.9, 1.0, 1.2, 1.4],
  [4.1, -2.8, 0.8, 0.8, 1.0],
  [-4.2, 2.7, 0.6, 0.6, 3.0],
  [0, 0, 0.9, 0.9, 0.75],
];

/** Quads of the scene: corners (counter-clockwise seen from inside or
 * outside: culling is off), the texture index, metres per texture tile,
 * and a shade. */
export function sceneQuads() {
  const quads = [];
  const { x: X, y: Y, h: H } = ROOM;
  const wall = (a, b, z0, z1, tex, shade) =>
    quads.push({ p: [[...a, z0], [...b, z0], [...b, z1], [...a, z1]], tex, tile: 2.5, shade });
  wall([-X, -Y], [X, -Y], 0, H, 0, 0.95);
  wall([X, -Y], [X, Y], 0, H, 1, 0.88);
  wall([X, Y], [-X, Y], 0, H, 2, 0.95);
  wall([-X, Y], [-X, -Y], 0, H, 3, 0.88);
  quads.push({ p: [[-X, -Y, 0], [X, -Y, 0], [X, Y, 0], [-X, Y, 0]], tex: 4, tile: 2.5, shade: 0.8 });
  quads.push({ p: [[-X, -Y, H], [X, -Y, H], [X, Y, H], [-X, Y, H]], tex: 5, tile: 2.5, shade: 0.7 });
  BOXES.forEach(([cx, cy, sx, sy, h], i) => {
    const x0 = cx - sx / 2, x1 = cx + sx / 2, y0 = cy - sy / 2, y1 = cy + sy / 2;
    const tex = 6 + (i % 2);
    wall([x0, y0], [x1, y0], 0, h, tex, 0.9);
    wall([x1, y0], [x1, y1], 0, h, tex, 0.75);
    wall([x1, y1], [x0, y1], 0, h, tex, 0.9);
    wall([x0, y1], [x0, y0], 0, h, tex, 0.75);
    quads.push({ p: [[x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]], tex, tile: 1, shade: 1 });
  });
  return quads;
}

/** Procedural grey textures. `kind`: "rich" (dense shapes at full
 * contrast), "sparse" (a few shapes on a plain ground) or "faint" (rich at
 * a sixth of the contrast). */
export function makeTextures(kind, count = 8, size = 1024, seed = 7) {
  const out = [];
  for (let n = 0; n < count; n++) {
    const rand = rng(seed * 1000 + n * 17 + 1);
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const g = c.getContext("2d");
    const base = 90 + rand() * 80;
    const grey = (v) => {
      const k = kind === "faint" ? base + (v - base) / 6 : v;
      const q = Math.round(Math.max(0, Math.min(255, k)));
      return `rgb(${q},${q},${q})`;
    };
    g.fillStyle = grey(base);
    g.fillRect(0, 0, size, size);
    const shapes = kind === "sparse" ? 18 : 450;
    for (let i = 0; i < shapes; i++) {
      // Log-uniform sizes: corners at every scale the camera sees.
      const s = Math.exp(Math.log(6) + rand() * (Math.log(kind === "sparse" ? 90 : 160) - Math.log(6)));
      const x = rand() * size, y = rand() * size;
      g.fillStyle = g.strokeStyle = grey(rand() * 255);
      const t = rand();
      // Draw at the wrapped positions as well, so the texture tiles seamlessly.
      for (const dx of [-size, 0, size])
        for (const dy of [-size, 0, size]) {
          if (x + dx < -s * 2 || x + dx > size + s * 2 || y + dy < -s * 2 || y + dy > size + s * 2) continue;
          g.beginPath();
          if (t < 0.4) g.rect(x + dx, y + dy, s, s * (0.3 + rand() * 1.4));
          else if (t < 0.7) g.arc(x + dx, y + dy, s / 2, 0, Math.PI * 2);
          else {
            g.lineWidth = 1 + s / 12;
            g.moveTo(x + dx, y + dy);
            g.lineTo(x + dx + (rand() - 0.5) * 3 * s, y + dy + (rand() - 0.5) * 3 * s);
            g.stroke();
            continue;
          }
          g.fill();
        }
    }
    out.push(c);
  }
  return out;
}

// ------------------------------------------------------------------ renderer

const VS = `#version 300 es
in vec3 a_pos;
in vec2 a_uv;
in float a_shade;
uniform mat4 u_cam_from_world; // column-major
uniform vec4 u_k; // fx, fy, cx, cy
uniform vec2 u_size;
out vec2 v_uv;
out float v_shade;
void main() {
  vec3 c = (u_cam_from_world * vec4(a_pos, 1.0)).xyz; // OpenCV camera frame
  const float n = 0.05, f = 50.0;
  // Pixel (u, v) centres at integers, row v = 0 first in readPixels' order.
  float x = 2.0 * (u_k.x * c.x + (u_k.z + 0.5) * c.z) / u_size.x - c.z;
  float y = 2.0 * (u_k.y * c.y + (u_k.w + 0.5) * c.z) / u_size.y - c.z;
  float z = (f + n) / (f - n) * c.z - 2.0 * f * n / (f - n);
  gl_Position = vec4(x, y, z, c.z);
  v_uv = a_uv;
  v_shade = a_shade;
}`;

const FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;
in vec2 v_uv;
in float v_shade;
uniform sampler2D u_tex;
uniform float u_gain;
out vec4 o;
void main() {
  o = vec4(vec3(texture(u_tex, v_uv).r * v_shade * u_gain), 1.0);
}`;

/** Renders the room as the simulated camera sees it, to 8-bit grey. */
export class CameraRenderer {
  constructor(width, height, k, textures) {
    this.width = width;
    this.height = height;
    this.k = k;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error("this browser has no WebGL2");
    this.gl = gl;
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(prog, s);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    gl.useProgram(prog);
    this.u = Object.fromEntries(["u_cam_from_world", "u_k", "u_size", "u_tex", "u_gain"].map((n) => [n, gl.getUniformLocation(prog, n)]));
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    this.textures = textures.map((c) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      return t;
    });
    // One draw call per texture.
    const byTex = new Map();
    for (const q of sceneQuads()) {
      if (!byTex.has(q.tex)) byTex.set(q.tex, []);
      const [a, b, , d] = q.p;
      const eu = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const ev = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
      const lu = Math.hypot(...eu) / q.tile, lv = Math.hypot(...ev) / q.tile;
      // Offset each quad's texture by its position so repeats do not line up.
      const ou = (a[0] * 0.37 + a[1] * 0.71) % 1, ov = (a[2] * 0.53 + a[0] * 0.19) % 1;
      const uv = [[ou, ov], [ou + lu, ov], [ou + lu, ov + lv], [ou, ov + lv]];
      for (const i of [0, 1, 2, 0, 2, 3]) byTex.get(q.tex).push(...q.p[i], ...uv[i], q.shade);
    }
    this.draws = [...byTex].map(([tex, data]) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const stride = 6 * 4;
      const attr = (name, size, offset) => {
        const loc = gl.getAttribLocation(prog, name);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
      };
      attr("a_pos", 3, 0);
      attr("a_uv", 2, 12);
      attr("a_shade", 1, 20);
      return { vao, tex: this.textures[tex], count: data.length / 6 };
    });
    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.viewport(0, 0, width, height);
    this.rgba = new Uint8Array(width * height * 4);
  }

  /** Draws the view of a camera at `p` with rotation `R` (world from camera)
   * and reads it back into `acc` (Float32Array, one value a pixel), added
   * with weight `w`. */
  renderInto(acc, p, R, w, gain = 1) {
    const gl = this.gl;
    // cam_from_world = [R^T | -R^T p], column-major for GLSL.
    const Rt = mat.t(R);
    const t = mat.apply(Rt, p).map((v) => -v);
    const m = new Float32Array([
      Rt[0], Rt[3], Rt[6], 0,
      Rt[1], Rt[4], Rt[7], 0,
      Rt[2], Rt[5], Rt[8], 0,
      t[0], t[1], t[2], 1,
    ]);
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.u.u_cam_from_world, false, m);
    gl.uniform4f(this.u.u_k, this.k.fx, this.k.fy, this.k.cx, this.k.cy);
    gl.uniform2f(this.u.u_size, this.width, this.height);
    gl.uniform1i(this.u.u_tex, 0);
    gl.uniform1f(this.u.u_gain, gain);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE0);
    for (const d of this.draws) {
      gl.bindVertexArray(d.vao);
      gl.bindTexture(gl.TEXTURE_2D, d.tex);
      gl.drawArrays(gl.TRIANGLES, 0, d.count);
    }
    gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.UNSIGNED_BYTE, this.rgba);
    const px = this.rgba;
    for (let i = 0, j = 0; i < acc.length; i++, j += 4) acc[i] += w * px[j];
  }

  dispose() {
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

// ------------------------------------------------------------------ motion

const smoothstep = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));

/** Scripted paths: the camera pose at path parameter `s` (seconds at speed
 * 1). Each starts and stays clear of the furniture. */
export const PATHS = {
  orbit: {
    label: "Orbit around the table",
    pose(s) {
      const a = 0.42 * s;
      return {
        p: [2.2 * Math.cos(a), 2.2 * Math.sin(a), 1.4 + 0.15 * Math.sin(1.3 * a)],
        yaw: a + Math.PI / 2 - 0.55,
        pitch: -0.05 + 0.12 * Math.sin(0.9 * s),
        roll: 0.05 * Math.sin(0.7 * s),
      };
    },
  },
  figure8: {
    label: "Figure eight, looking to the side",
    pose(s) {
      const w = 0.24;
      const dx = 3 * w * Math.cos(w * s), dy = 1.6 * 2 * w * Math.cos(2 * w * s);
      return {
        p: [3 * Math.sin(w * s), 1.6 * Math.sin(2 * w * s), 1.5 + 0.2 * Math.sin(0.5 * s)],
        // Looking 50° off the direction of travel: straight ahead, a single
        // camera sees little parallax near the centre of the image.
        yaw: Math.atan2(dy, dx) + 0.9,
        pitch: -0.08 + 0.08 * Math.sin(0.6 * s),
        roll: 0.06 * Math.sin(0.8 * s),
      };
    },
  },
  walk: {
    label: "Hand-held walk (steps and sway)",
    pose(s) {
      const step = 2 * Math.PI * 0.95 * s; // two steps a cycle
      return {
        p: [
          2.8 * Math.sin(0.3 * s) + 0.02 * Math.sin(step / 2),
          2.0 * Math.sin(0.47 * s + 0.6) - 0.5,
          1.45 + 0.025 * Math.cos(step),
        ],
        // Looking around while turning slowly (the path's own heading
        // whips round at its corners).
        yaw: 0.6 + 0.22 * s + 0.5 * Math.sin(0.33 * s),
        pitch: -0.12 + 0.05 * Math.sin(0.7 * s) + 0.01 * Math.sin(step + 1),
        roll: 0.03 * Math.sin(step / 2),
      };
    },
  },
  rotate: {
    label: "Pan in place (almost no translation)",
    pose(s) {
      return {
        p: [0.03 * Math.sin(0.5 * s), -1.5 + 0.02 * Math.sin(0.37 * s), 1.4],
        yaw: -Math.PI / 2 + 1.3 * Math.sin(0.3 * s),
        pitch: 0.15 * Math.sin(0.23 * s),
        roll: 0,
      };
    },
  },
  manual: { label: "Drive it yourself (keys / buttons)" },
};

/** The camera's motion sampled on the IMU clock, with the IMU readings it
 * produces. Poses are generated a few steps ahead of what has been read so
 * that central differences (and motion blur) can look forward. */
export class Motion {
  constructor({ path, imuRate, startStill = 1.0, rampSeconds = 2.0, controls }) {
    this.path = path;
    this.dt = 1 / imuRate;
    this.startStill = startStill;
    this.ramp = rampSeconds;
    this.controls = controls; // live object: { speed, keys, shake... }
    this.poses = new Map(); // step -> { p, R }
    this.next = 0; // next step to generate
    this.s = 0; // path parameter
    this.speed = 0; // smoothed speed multiplier
    this.shakes = []; // { start, end } in seconds
    this.manual = { p: [0, -2.4, 1.4], v: [0, 0, 0], yaw: Math.PI / 2, pitch: 0, yawRate: 0, pitchRate: 0 };
  }

  shake(at, seconds = 2) {
    this.shakes.push({ start: at, end: at + seconds });
  }

  /** The pose at `step`, generating up to it. */
  pose(step) {
    while (this.next <= step) this.generate();
    return this.poses.get(step);
  }

  forget(before) {
    for (const k of this.poses.keys()) if (k < before) this.poses.delete(k);
  }

  generate() {
    const k = this.next++;
    const t = k * this.dt;
    const c = this.controls;
    let p, R;
    if (this.path === "manual") {
      ({ p, R } = this.manualStep());
    } else {
      // Start at rest (Basalt starts its window at zero velocity), then ease in.
      const ramp = smoothstep((t - this.startStill) / this.ramp);
      this.speed += (c.speed - this.speed) * (1 - Math.exp(-this.dt / 0.5));
      this.s += this.dt * ramp * this.speed;
      const q = PATHS[this.path].pose(this.s);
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
    // Soft walls: the camera slows down near them instead of passing through.
    const lim = [ROOM.x - 0.5, ROOM.y - 0.5];
    for (let i = 0; i < 2; i++) {
      if (Math.abs(m.p[i]) > lim[i]) {
        m.p[i] = Math.sign(m.p[i]) * lim[i];
        m.v[i] *= 0.5;
      }
    }
    if (m.p[2] < 0.9 || m.p[2] > ROOM.h - 0.4) {
      m.p[2] = Math.max(0.9, Math.min(ROOM.h - 0.4, m.p[2]));
      m.v[2] *= 0.5;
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
