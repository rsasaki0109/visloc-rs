// Reads the text on product pictures with PP-OCRv5 (mobile; detection, then
// recognition), on the CPU.
//
// Messages in:  load { det, rec: ArrayBuffer, characters: string },
//               read { id, image: ImageBitmap }.
// Messages out: loaded, lines { id, lines: [{ text, score, size }] },
//               error { message, during }.
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency ?? 2) - 1)) : 1;
ort.env.logLevel = "error";

const HEIGHT = 384, LINE = 48; // px, of a picture and of a line of text
const INK = 0.3, TEXT = 0.6, GROW = 1.5;
let det = null, rec = null, characters = null;
const picture = new OffscreenCanvas(HEIGHT, HEIGHT), strip = new OffscreenCanvas(LINE, LINE);
const from = (canvas) => canvas.getContext("2d", { willReadFrequently: true });

/** The list at the end of the model's inference.yml. */
function readCharacters(yml) {
  const list = yml.slice(yml.indexOf("character_dict:")).split("\n").slice(1).filter((l) => l.startsWith("  - ")).map((l) => l.slice(4).replace(/\r$/, ""));
  const bare = (s) => (/^'.*'$/s.test(s) && s.length > 1 ? s.slice(1, -1).replaceAll("''", "'") : /^".*"$/s.test(s) && s.length > 1 ? JSON.parse(s) : s);
  return ["", ...list.map(bare), " "];
}

function tensor(canvas, w, h, mean, deviation) {
  const { data } = from(canvas).getImageData(0, 0, w, h), n = w * h, out = new Float32Array(3 * n);
  // The models were trained on pictures in blue, green, red order.
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (data[4 * i + 2 - c] / 255 - mean[c]) / deviation[c];
  return new ort.Tensor("float32", out, [1, 3, h, w]);
}

/** The smallest rectangle around points: { x, y, w, h, angle }, w along it. */
function rectangle(points) {
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => {
    const hull = [];
    for (const p of list) {
      while (hull.length > 1) {
        const [a, b] = hull.slice(-2);
        if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0) break;
        hull.pop();
      }
      hull.push(p);
    }
    return hull.slice(0, -1);
  };
  const hull = [...half(points), ...half([...points].reverse())];
  let best = null;
  hull.forEach((a, i) => {
    const b = hull[(i + 1) % hull.length];
    let angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
    angle -= (Math.PI / 2) * Math.round(angle / (Math.PI / 2)); // text runs roughly level
    const c = Math.cos(angle), s = Math.sin(angle);
    let [u0, u1, v0, v1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const [x, y] of hull) {
      const u = c * x + s * y, v = c * y - s * x;
      [u0, u1, v0, v1] = [Math.min(u0, u), Math.max(u1, u), Math.min(v0, v), Math.max(v1, v)];
    }
    const w = u1 - u0 + 1, h = v1 - v0 + 1, u = (u0 + u1) / 2, v = (v0 + v1) / 2;
    if (!best || w * h < best.w * best.h) best = { x: c * u - s * v, y: s * u + c * v, w, h, angle };
  });
  return best;
}

function regions(map, w, h) {
  const seen = new Uint8Array(w * h), found = [];
  for (let first = 0; first < seen.length; first++) {
    if (seen[first] || map[first] <= INK) continue;
    const stack = [first], points = [];
    let sum = 0;
    seen[first] = 1;
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = (i / w) | 0;
      points.push([x, y]);
      sum += map[i];
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy, k = ny * w + nx;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h || seen[k] || map[k] <= INK) continue;
        seen[k] = 1;
        stack.push(k);
      }
    }
    if (points.length < 12 || sum / points.length < TEXT) continue;
    const r = rectangle(points);
    if (!r || Math.min(r.w, r.h) < 3) continue;
    const grow = (r.w * r.h * GROW) / (r.w + r.h);
    found.push({ ...r, w: r.w + grow, h: r.h + grow });
  }
  return found;
}

async function read(image) {
  const w = Math.max(32, Math.round((image.width * HEIGHT) / image.height / 32) * 32);
  picture.width = w;
  from(picture).imageSmoothingQuality = "high";
  from(picture).drawImage(image, 0, 0, w, HEIGHT);
  const shown = (await det.run({ [det.inputNames[0]]: tensor(picture, w, HEIGHT, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) }))[det.outputNames[0]];
  const lines = [];
  for (const r of regions(shown.data, w, HEIGHT)) {
    if (r.h > 1.5 * r.w) continue;
    const long = Math.max(16, Math.min(960, Math.round((LINE * r.w) / r.h))), k = LINE / r.h;
    strip.width = long;
    const c = from(strip), [cos, sin] = [Math.cos(r.angle) * k, Math.sin(r.angle) * k];
    c.setTransform(cos, -sin, sin, cos, long / 2 - cos * r.x - sin * r.y, LINE / 2 + sin * r.x - cos * r.y);
    c.drawImage(picture, 0, 0);
    c.resetTransform();
    const out = (await rec.run({ [rec.inputNames[0]]: tensor(strip, long, LINE, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) }))[rec.outputNames[0]];
    const [, steps, classes] = out.dims;
    let text = "", sum = 0, count = 0, before = 0;
    for (let t = 0; t < steps; t++) {
      let best = 0;
      for (let i = 1, o = t * classes; i < classes; i++) if (out.data[o + i] > out.data[o + best]) best = i;
      if (best && best !== before) {
        text += characters[best] ?? "";
        sum += out.data[t * classes + best];
        count++;
      }
      before = best;
    }
    if (count) lines.push({ text, score: sum / count, size: r.h / HEIGHT });
  }
  return lines;
}

let queue = Promise.resolve();
onmessage = ({ data: m }) => {
  queue = queue.then(async () => {
    try {
      if (m.type === "load") {
        const make = (model) => ort.InferenceSession.create(model, { executionProviders: ["wasm"], logSeverityLevel: 3 });
        det = await make(m.det);
        rec = await make(m.rec);
        characters = readCharacters(m.characters);
        postMessage({ type: "loaded" });
      } else if (m.type === "read") {
        const lines = await read(m.image);
        m.image.close();
        postMessage({ type: "lines", id: m.id, lines });
      }
    } catch (err) {
      postMessage({ type: "error", during: m.type, id: m.id, message: String(err?.message ?? err).slice(0, 300) });
    }
  });
};
