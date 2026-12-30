// Product boxes with a one-class YOLOv8/YOLO11 ONNX model (output [1, 5, N]:
// cx, cy, w, h, score; square input), on WebGPU or on the CPU.
// The same tiles and filters as scripts/store_map/detect_products.py.
//
// Messages in:  load { model: ArrayBuffer, backend: "gpu" or "cpu" },
//               detect { t, image: ImageBitmap }.
// Messages out: loaded { ms: a picture's time }, boxes { t, boxes: Float32Array (0..1 of
//               the image's width and height), ms }, error { message, during }.

const SCORE = 0.3, OVERLAP = 0.5, LARGEST = 0.7, TILES = 2;
const CHECK_BOXES = 20; // demo/check.jpg shows far more products than this
let ort = null, session = null, size = 640, canvas = null, context = null, input = null;

/** The runtime's build for the CPU is half as large as the one for the GPU. A
 * worker loads one of them, once. */
async function load(model, backend) {
  ort = await import(backend === "gpu" ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? 2 : 1;
  ort.env.logLevel = "error";
  // Without the arena a run is no slower, and takes less memory.
  session = await ort.InferenceSession.create(model, backend === "gpu" ? { executionProviders: ["webgpu"] } : { executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: false });
  size = session.inputMetadata?.[0]?.shape?.[2] || 640;
  canvas = new OffscreenCanvas(size, size);
  context = canvas.getContext("2d", { willReadFrequently: true });
  input = new Float32Array(3 * size * size);
  // Compiles the shaders, and shows a backend that cannot run the model.
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, size, size]) });
  const { dims } = out[session.outputNames[0]];
  if (dims.length !== 3 || dims[1] !== 5) throw new Error(`a one-class YOLO model gives [1, 5, N], this one [${dims}]`);
  // Some phones run the model and give wrong numbers: try a picture.
  const picture = await fetch(new URL("./demo/check.jpg", import.meta.url)).then((r) => r.blob()).then(createImageBitmap);
  const started = performance.now(), found = (await detect(picture)).length / 4;
  picture.close();
  if (found < CHECK_BOXES) throw new Error(`it finds ${found} products in the test picture`);
  return performance.now() - started;
}

function overlap(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
}

async function detect(image) {
  const { width, height } = image;
  const side = Math.min(width, height), room = Math.max(width, height) - side;
  const found = [];
  for (let k = 0; k < TILES; k++) {
    const start = Math.round((room * k) / (TILES - 1));
    const x0 = width > height ? start : 0, y0 = width > height ? 0 : start;
    context.drawImage(image, x0, y0, side, side, 0, 0, size, size);
    const { data } = context.getImageData(0, 0, size, size);
    const plane = size * size;
    for (let i = 0, j = 0; i < plane; i++, j += 4) {
      input[i] = data[j] / 255;
      input[i + plane] = data[j + 1] / 255;
      input[i + 2 * plane] = data[j + 2] / 255;
    }
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, size, size]) });
    const out = result[session.outputNames[0]];
    const v = out.data, n = out.dims[2], scale = side / size;
    for (let i = 0; i < n; i++) {
      const score = v[4 * n + i];
      if (score <= SCORE) continue;
      const w = v[2 * n + i], h = v[3 * n + i];
      if (w > LARGEST * size || h > LARGEST * size) continue;
      const x1 = v[i] - w / 2, y1 = v[n + i] - h / 2, x2 = x1 + w, y2 = y1 + h;
      // A box cut by a tile's inner edge is whole in the next tile.
      if ((x0 > 0 && x1 < 3) || (y0 > 0 && y1 < 3) || (x0 + side < width && x2 > size - 3) || (y0 + side < height && y2 > size - 3)) continue;
      found.push([x0 + x1 * scale, y0 + y1 * scale, x0 + x2 * scale, y0 + y2 * scale, score]);
    }
  }
  found.sort((a, b) => b[4] - a[4]);
  const kept = [];
  for (const b of found) if (kept.every((k) => overlap(k, b) <= OVERLAP)) kept.push(b);
  return Float32Array.from(kept.flatMap(([x1, y1, x2, y2]) => [x1 / width, y1 / height, x2 / width, y2 / height]));
}

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "load") {
      postMessage({ type: "loaded", ms: await load(m.model, m.backend) });
    } else if (m.type === "detect") {
      const started = performance.now();
      const boxes = await detect(m.image);
      m.image.close();
      postMessage({ type: "boxes", t: m.t, boxes, ms: performance.now() - started });
    }
  } catch (err) {
    postMessage({ type: "error", during: m.type, message: String(err?.message ?? err).slice(0, 300) });
  }
};
