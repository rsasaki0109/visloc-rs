// The disparity maps of scripts/floor_plan/estimate_depth.py.

/** `{ width, height, maps: Map(frame -> Float32Array, 0..1) }` */
export function readDepthFile(buffer) {
  const view = new DataView(buffer);
  if (new TextDecoder().decode(new Uint8Array(buffer, 0, 6)) !== "DEPTH1") throw new Error("not a depth file");
  const [width, height, count] = [8, 12, 16].map((at) => view.getUint32(at, true));
  const size = width * height, maps = new Map();
  for (let i = 0, at = 20; i < count; i++, at += 4 + 2 * size) {
    const values = new Uint16Array(buffer.slice(at + 4, at + 4 + 2 * size));
    maps.set(view.getUint32(at, true), Float32Array.from(values, (v) => v / 65535));
  }
  return { width, height, maps };
}
