// Disparity from one picture with Depth Anything V2 Small (ONNX, half
// floats) on WebGPU, or with its 8-bit version on the CPU. Pictures and maps are as in
// scripts/floor_plan/estimate_depth.py.
//
// Messages in:  load { model: ArrayBuffer, backend: "gpu" or "cpu" }, depth { t, image: ImageBitmap }.
// Messages out: loaded { ms: a picture's time }, depth { t, width, map: Float32Array, ms },
//               error { message, during }.
import { readDepthFile } from "./depth-file.js";

const SHORT = 252; // px, short side of the network's picture
const MEAN = [0.485, 0.456, 0.406], SPREAD = [0.229, 0.224, 0.225];
const CHECK_FRAME = 172; // of demo/home, which demo/check.jpg shows
let ort = null, session = null, canvas = null, context = null;

async function depth(image) {
  const short = Math.min(image.width, image.height);
  const [w, h] = [image.width, image.height].map((v) => Math.round((v * SHORT) / short / 14) * 14);
  if (!canvas || canvas.width !== w || canvas.height !== h) {
    canvas = new OffscreenCanvas(w, h);
    context = canvas.getContext("2d", { willReadFrequently: true });
    context.imageSmoothingQuality = "high";
  }
  context.drawImage(image, 0, 0, w, h);
  const { data } = context.getImageData(0, 0, w, h);
  const input = new Float32Array(3 * w * h);
  for (let i = 0, j = 0; i < w * h; i++, j += 4)
    for (let c = 0; c < 3; c++) input[i + c * w * h] = (data[j + c] / 255 - MEAN[c]) / SPREAD[c];
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, h, w]) });
  const out = result[session.outputNames[0]].data;
  const width = Math.floor((w + 1) / 4), height = Math.floor((h + 1) / 4), map = new Float32Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) map[y * width + x] = out[(4 * y + 2) * w + 4 * x + 2];
  return { width, map };
}

/** How alike two maps are, whatever their scale and offset (1: the same). */
function correlation(a, b) {
  const n = a.length, mean = (v) => v.reduce((s, x) => s + x, 0) / n, ma = mean(a), mb = mean(b);
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < n; i++) {
    const x = a[i] - ma, y = b[i] - mb;
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  return ab / Math.sqrt(aa * bb);
}

/** The runtime's build for the CPU is half as large as the one for the GPU, and
 * faster on the CPU. A worker loads one of them, once. */
async function load(model, backend) {
  ort = await import(backend === "gpu" ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency ?? 4) - 3)) : 1;
  ort.env.logLevel = "error";
  session = await ort.InferenceSession.create(model, { executionProviders: [backend === "gpu" ? "webgpu" : "wasm"] });
  // Some phones run a model and give wrong numbers: try a picture.
  const get = async (file) => {
    const response = await fetch(new URL(`./demo/${file}`, import.meta.url));
    if (!response.ok) throw new Error(`demo/${file}: ${response.status}`);
    return response;
  };
  const known = readDepthFile(await (await get("home/depth.bin")).arrayBuffer()).maps.get(CHECK_FRAME);
  const picture = await createImageBitmap(await (await get("check.jpg")).blob());
  const started = performance.now(), { map } = await depth(picture);
  picture.close();
  const alike = known?.length === map.length ? correlation(map, known) : 0;
  if (!(alike > 0.97)) throw new Error(`the network's test map is off (${alike.toFixed(2)})`);
  return performance.now() - started;
}

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "load") postMessage({ type: "loaded", ms: await load(m.model, m.backend) });
    else if (m.type === "depth") {
      const started = performance.now();
      const { width, map } = await depth(m.image);
      m.image.close();
      postMessage({ type: "depth", t: m.t, width, map, ms: performance.now() - started }, [map.buffer]);
    }
  } catch (err) {
    postMessage({ type: "error", during: m.type, message: String(err?.message ?? err).slice(0, 300) });
  }
};
