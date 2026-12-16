// What the simulated camera sees: a WebGL2 renderer for a scene (textured,
// lit by its lamps and the sun, with ambient occlusion in the corners and
// people walking through), drawn in horizontal bands so each band can have
// its own pose (rolling shutter), and the lens model that turns the pinhole
// render into the camera's image (radial-tangential distortion, vignetting).

import { Builder, personAt } from "./scenes.js";
import { mat } from "./world.js";

const MAX_LIGHTS = 8;

const VS = `#version 300 es
in vec3 a_pos;
in vec2 a_uv;
in vec3 a_n;
uniform mat4 u_cam_from_world; // column-major
uniform mat4 u_model;
uniform vec4 u_k; // fx, fy, cx, cy
uniform vec2 u_size;
uniform float u_far;
out vec2 v_uv;
out vec3 v_world;
out vec3 v_n;
void main() {
  vec4 w = u_model * vec4(a_pos, 1.0);
  vec3 c = (u_cam_from_world * w).xyz; // OpenCV camera frame
  float n = 0.05, f = u_far;
  // Pixel (u, v) centres at integers, row v = 0 first in readPixels' order.
  float x = 2.0 * (u_k.x * c.x + (u_k.z + 0.5) * c.z) / u_size.x - c.z;
  float y = 2.0 * (u_k.y * c.y + (u_k.w + 0.5) * c.z) / u_size.y - c.z;
  float z = (f + n) / (f - n) * c.z - 2.0 * f * n / (f - n);
  gl_Position = vec4(x, y, z, c.z);
  v_uv = a_uv;
  v_world = w.xyz;
  v_n = mat3(u_model) * a_n;
}`;

const FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_world;
in vec3 v_n;
uniform sampler2D u_tex;
uniform float u_gain;
uniform float u_emissive;
uniform bool u_flat;
uniform vec3 u_campos;
uniform float u_ambient;
uniform int u_nl;
uniform vec3 u_lp[${MAX_LIGHTS}];
uniform float u_li[${MAX_LIGHTS}];
uniform float u_lr[${MAX_LIGHTS}];
uniform vec3 u_sun_dir;
uniform float u_sun_i;
uniform bool u_ao_on;
uniform vec3 u_ao_min;
uniform vec3 u_ao_max;
out vec4 o;
void main() {
  vec3 alb = texture(u_tex, v_uv).rgb;
  vec3 col;
  if (u_emissive > 0.0) {
    col = alb * u_emissive;
  } else if (u_flat) {
    col = alb;
  } else {
    vec3 n = normalize(v_n);
    if (dot(n, u_campos - v_world) < 0.0) n = -n;
    vec3 L = u_ambient * vec3(0.94, 0.97, 1.03);
    for (int i = 0; i < ${MAX_LIGHTS}; i++) {
      if (i >= u_nl) break;
      vec3 d = u_lp[i] - v_world;
      float r = length(d);
      float q = r / u_lr[i];
      L += u_li[i] * vec3(1.0, 0.95, 0.86) * max(dot(n, d / r), 0.0) / (1.0 + q * q);
    }
    L += u_sun_i * vec3(1.0, 0.97, 0.9) * max(dot(n, -u_sun_dir), 0.0);
    float ao = 1.0;
    if (u_ao_on) {
      // Darker where two surfaces meet: the second-nearest of the floor,
      // the ceiling and the nearest wall.
      vec3 a = v_world - u_ao_min, b = u_ao_max - v_world;
      float d1 = a.z, d2 = b.z, d3 = min(min(a.x, b.x), min(a.y, b.y));
      float lo = min(d1, min(d2, d3)), hi = max(d1, max(d2, d3));
      ao = 1.0 - 0.4 * exp(-(d1 + d2 + d3 - lo - hi) / 0.3);
    }
    col = alb * L * ao;
  }
  o = vec4(col * u_gain, 1.0);
}`;

/** Column-major 4x4 of [R | t]. */
function mat4(R, t) {
  return new Float32Array([R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0, t[0], t[1], t[2], 1]);
}

export class SceneRenderer {
  /** `width` x `height` pinhole buffer with intrinsics `k`. */
  constructor(width, height, k, scene, materials) {
    this.width = width;
    this.height = height;
    this.k = k;
    this.scene = scene;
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
    const names = ["u_cam_from_world", "u_model", "u_k", "u_size", "u_far", "u_tex", "u_gain", "u_emissive", "u_flat", "u_campos",
      "u_ambient", "u_nl", "u_lp", "u_li", "u_lr", "u_sun_dir", "u_sun_i", "u_ao_on", "u_ao_min", "u_ao_max"];
    this.u = Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(prog, n)]));

    // Static geometry, then one figure per person.
    const B = new Builder(materials);
    scene.build(B);
    this.outlines = B.outlines;
    this.statics = this.upload(B, materials);
    this.people = scene.people.map((_, i) => {
      const P = new Builder(materials);
      P.box(-0.11, -0.17, 0, 0.11, 0.17, 0.86, `pants#${i}`, 0.5);
      P.box(-0.13, -0.23, 0.86, 0.13, 0.23, 1.48, `shirt#${i}`, 0.5);
      P.box(-0.1, -0.09, 1.5, 0.1, 0.09, 1.74, { side: `skin#${i}`, top: `pants#${i}` }, 0.5);
      return this.upload(P, materials);
    });

    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    this.textures = materials.list.map((m) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, m.canvas);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const wrap = m.tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
      if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      return t;
    });
    this.materials = materials;

    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.viewport(0, 0, width, height);
    this.rgba = new Uint8Array(width * height * 4);
    const f = scene.bounds ? Math.hypot(scene.bounds[3] - scene.bounds[0], scene.bounds[4] - scene.bounds[1]) : 100;
    this.far = Math.max(60, f * 4);
  }

  upload(B, materials) {
    const gl = this.gl;
    return [...B.batches].map(([m, data]) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const stride = 8 * 4;
      const attr = (name, size, offset) => {
        const loc = gl.getAttribLocation(this.prog, name);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
      };
      attr("a_pos", 3, 0);
      attr("a_uv", 2, 12);
      attr("a_n", 3, 20);
      gl.bindVertexArray(null);
      const name = materials.list[m].name;
      return { vao, m, count: data.length / 8, emissive: materials.list[m].emissive, lamp: /^(lamp|sign)/.test(name) };
    });
  }

  /** Draws the scene and adds it into `acc` (Float32Array, RGB per pixel)
   * with weight `w`. `bands`: [{ y0, y1, p, R, t }] rows of the buffer
   * with the camera pose and the time (s) they are exposed at. `light`:
   * { gain, lamps, daylight, people }. */
  renderInto(acc, bands, light, w) {
    const gl = this.gl, u = this.u, sc = this.scene;
    gl.useProgram(this.prog);
    gl.uniform4f(u.u_k, this.k.fx, this.k.fy, this.k.cx, this.k.cy);
    gl.uniform2f(u.u_size, this.width, this.height);
    gl.uniform1f(u.u_far, this.far);
    gl.uniform1i(u.u_tex, 0);
    gl.uniform1f(u.u_gain, light.gain);
    gl.uniform1i(u.u_flat, sc.flat ? 1 : 0);
    gl.uniform1f(u.u_ambient, sc.ambient * (sc.sun ? light.daylight : 0.35 + 0.65 * light.lamps));
    const L = sc.lights.slice(0, MAX_LIGHTS);
    gl.uniform1i(u.u_nl, L.length);
    if (L.length) {
      gl.uniform3fv(u.u_lp, L.flatMap((l) => l.p));
      gl.uniform1fv(u.u_li, L.map((l) => l.i * light.lamps));
      gl.uniform1fv(u.u_lr, L.map((l) => l.r));
    }
    const sun = sc.sun ?? { dir: [0, 0, -1], i: 0 };
    const sd = Math.hypot(...sun.dir);
    gl.uniform3f(u.u_sun_dir, sun.dir[0] / sd, sun.dir[1] / sd, sun.dir[2] / sd);
    gl.uniform1f(u.u_sun_i, sun.i * light.daylight);
    gl.uniform1i(u.u_ao_on, sc.aoBox ? 1 : 0);
    if (sc.aoBox) {
      gl.uniform3fv(u.u_ao_min, sc.aoBox.slice(0, 3));
      gl.uniform3fv(u.u_ao_max, sc.aoBox.slice(3, 6));
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    const identity = mat4([1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]);
    const draw = (batches) => {
      for (const d of batches) {
        gl.uniform1f(u.u_emissive, d.emissive ? d.emissive * (d.lamp ? 0.25 + 0.75 * light.lamps : light.daylight) : 0);
        gl.bindVertexArray(d.vao);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[d.m]);
        gl.drawArrays(gl.TRIANGLES, 0, d.count);
      }
    };
    for (const b of bands) {
      gl.scissor(0, b.y0, this.width, b.y1 - b.y0);
      const Rt = mat.t(b.R);
      const t = mat.apply(Rt, b.p).map((v) => -v);
      gl.uniformMatrix4fv(u.u_cam_from_world, false, mat4(Rt, t));
      gl.uniform3f(u.u_campos, b.p[0], b.p[1], b.p[2]);
      gl.uniformMatrix4fv(u.u_model, false, identity);
      draw(this.statics);
      for (let i = 0; i < Math.min(light.people, this.people.length); i++) {
        const q = personAt(sc.people[i], b.t);
        const bob = 0.03 * Math.abs(Math.sin(q.gait));
        gl.uniformMatrix4fv(u.u_model, false, mat4(mat.rz(q.heading), [q.p[0], q.p[1], q.p[2] + bob]));
        draw(this.people[i]);
      }
    }
    gl.bindVertexArray(null);
    gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.UNSIGNED_BYTE, this.rgba);
    const px = this.rgba;
    for (let i = 0, j = 0; i < acc.length; i += 3, j += 4) {
      acc[i] += w * px[j];
      acc[i + 1] += w * px[j + 1];
      acc[i + 2] += w * px[j + 2];
    }
  }

  dispose() {
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

/** The camera's lens: maps the camera's pixels to where they fall in a
 * pinhole render (inverting radial-tangential distortion), and its
 * vignetting. */
export class Lens {
  constructor(width, height, k, distortion) {
    this.width = width;
    this.height = height;
    this.k = k;
    this.d = distortion;
    this.distorted = distortion.some((v) => v !== 0);
    // Squared distance from the centre, 1 at the corners.
    this.r2 = new Float32Array(width * height);
    const half = Math.hypot(width / 2, height / 2);
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) this.r2[y * width + x] = ((x - k.cx) ** 2 + (y - k.cy) ** 2) / (half * half);
    if (!this.distorted) {
      this.render = { width, height, k };
      return;
    }
    // Where each camera pixel looks, in normalized pinhole coordinates.
    const xs = new Float32Array(width * height), ys = new Float32Array(width * height);
    let xmax = 0, ymax = 0;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const [xu, yu] = this.undistort((x - k.cx) / k.fx, (y - k.cy) / k.fy);
        xs[y * width + x] = xu;
        ys[y * width + x] = yu;
        xmax = Math.max(xmax, Math.abs(xu));
        ymax = Math.max(ymax, Math.abs(yu));
      }
    const rw = Math.ceil(2 * xmax * k.fx) + 4, rh = Math.ceil(2 * ymax * k.fy) + 4;
    const rk = { fx: k.fx, fy: k.fy, cx: (rw - 1) / 2, cy: (rh - 1) / 2 };
    this.render = { width: rw, height: rh, k: rk };
    this.map = new Float32Array(width * height * 2);
    for (let i = 0; i < xs.length; i++) {
      this.map[2 * i] = rk.fx * xs[i] + rk.cx;
      this.map[2 * i + 1] = rk.fy * ys[i] + rk.cy;
    }
  }

  distort(x, y) {
    const [k1, k2, p1, p2] = this.d;
    const r2 = x * x + y * y, radial = 1 + k1 * r2 + k2 * r2 * r2;
    return [x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y];
  }

  undistort(xd, yd) {
    let x = xd, y = yd;
    for (let i = 0; i < 30; i++) {
      const [dx, dy] = this.distort(x, y);
      x += xd - dx;
      y += yd - dy;
    }
    return [x, y];
  }

  /** The camera image (RGB floats) from the pinhole render. */
  apply(src, out) {
    if (!this.distorted) {
      out.set(src);
      return;
    }
    const W = this.render.width, H = this.render.height, m = this.map;
    for (let i = 0; i < this.width * this.height; i++) {
      const fx = m[2 * i], fy = m[2 * i + 1];
      const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
      if (x0 < 0 || y0 < 0 || x0 + 1 >= W || y0 + 1 >= H) {
        out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = 0;
        continue;
      }
      const a = 3 * (y0 * W + x0), b = a + 3, c = a + 3 * W, d = c + 3;
      for (let ch = 0; ch < 3; ch++) {
        const top = src[a + ch] + (src[b + ch] - src[a + ch]) * tx;
        const bot = src[c + ch] + (src[d + ch] - src[c + ch]) * tx;
        out[3 * i + ch] = top + (bot - top) * ty;
      }
    }
  }
}
