// Everyday things with D-FINE's ONNX export (outputs `logits` [1, N, classes]
// and `pred_boxes` [1, N, 4]: cx, cy, w, h as shares of the picture), on the
// CPU. The picture is squeezed into the square, as in the network's training.
//
// Messages in:  load { model: ArrayBuffer, classes: for each of the network's
//               classes its number on the page, or -1 },
//               detect { t, image: ImageBitmap }.
// Messages out: loaded { ms: for a blank picture }, boxes { t, boxes: Float32Array of class, score, x0,
//               y0, x1, y1 (0..1 of the picture's width and height), ms },
//               error { message, during }.
import * as ort from "./vendor/ort/ort.wasm.min.mjs";

const SIZE = 640, SCORE = 0.4;
let session = null, classes = null, input = null, context = null;

async function load(model) {
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? 2 : 1;
  ort.env.logLevel = "error";
  // Without the arena a run is no slower, and takes less memory.
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: false });
  context = new OffscreenCanvas(SIZE, SIZE).getContext("2d", { willReadFrequently: true });
  input = new Float32Array(3 * SIZE * SIZE);
}

async function detect(image) {
  context.drawImage(image, 0, 0, SIZE, SIZE);
  const { data } = context.getImageData(0, 0, SIZE, SIZE), plane = SIZE * SIZE;
  for (let i = 0, j = 0; i < plane; i++, j += 4) {
    input[i] = data[j] / 255;
    input[i + plane] = data[j + 1] / 255;
    input[i + 2 * plane] = data[j + 2] / 255;
  }
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const { data: logits, dims: [, count, width] } = out.logits, places = out.pred_boxes.data;
  const least = Math.log(SCORE / (1 - SCORE)), found = [];
  for (let n = 0; n < count; n++) {
    let best = 0;
    for (let c = 1; c < width; c++) if (logits[n * width + c] > logits[n * width + best]) best = c;
    const score = logits[n * width + best], own = classes[best] ?? -1;
    if (score <= least || own < 0) continue;
    const [x, y, w, h] = places.subarray(4 * n, 4 * n + 4);
    found.push(own, 1 / (1 + Math.exp(-score)), x - w / 2, y - h / 2, x + w / 2, y + h / 2);
  }
  return Float32Array.from(found);
}

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "load") {
      classes = m.classes;
      await load(m.model);
      // The first run is slower than the others: the second is timed.
      const blank = new OffscreenCanvas(SIZE, SIZE);
      blank.getContext("2d");
      await detect(blank);
      const started = performance.now();
      await detect(blank);
      postMessage({ type: "loaded", ms: performance.now() - started });
    } else if (m.type === "detect") {
      const started = performance.now(), boxes = await detect(m.image);
      m.image.close();
      postMessage({ type: "boxes", t: m.t, boxes, ms: performance.now() - started });
    }
  } catch (err) {
    postMessage({ type: "error", during: m.type, message: String(err?.message ?? err).slice(0, 300) });
  }
};
