// Phones kill a page that takes too much memory, without an error, and open it
// again. So what is heavy leaves a note before it starts and removes it when it
// is over: a note found when the page opens is what killed it.

const kept = (store, act) => {
  try {
    return act(store());
  } catch {
    return null; // no storage: nothing is remembered
  }
};

/** `store()` gives the browser's storage; pages of one site share it, so each
 * has a `name` of its own. */
export function attempts(name = "plan", store = () => localStorage) {
  const NOTE = `${name}-attempt`, NO_GPU = `${name}-no-gpu`;
  return {
    /** Before `stage` ("load" or "film") with `backend` ("gpu" or "cpu"). */
    begin: (backend, stage) => kept(store, (s) => s.setItem(NOTE, JSON.stringify({ backend, stage }))),
    over: () => kept(store, (s) => s.removeItem(NOTE)),
    /** What killed the page before, { backend, stage }, or null. The GPU is
     * not used again after that. */
    died: () => kept(store, (s) => {
      const note = JSON.parse(s.getItem(NOTE));
      s.removeItem(NOTE);
      if (note?.backend === "gpu") s.setItem(NO_GPU, "1");
      return note;
    }),
    gpuDied: () => kept(store, (s) => s.getItem(NO_GPU)) === "1",
    gpuAllowed: () => kept(store, (s) => s.removeItem(NO_GPU)),
  };
}

/** iPhones and iPads (which call themselves Macs). There the runtime's build for
 * the GPU, 28 MB of wasm, takes so much memory that the page is killed. */
export const apple = ({ userAgent, maxTouchPoints }) => /iPhone|iPad|iPod/.test(userAgent) || (/Macintosh/.test(userAgent) && maxTouchPoints > 1);

/** Why this browser's GPU cannot run the network, or null if it may. `half`:
 * the network is in half floats. */
export async function gpuProblem(nav, tries, wanted = false, half = true) {
  if (tries.gpuDied()) return "it stopped the page before";
  if (apple(nav) && !wanted) return "too much memory on iPhones";
  const adapter = nav.gpu && (await nav.gpu.requestAdapter().catch(() => null));
  return !adapter ? "no WebGPU" : !half || adapter.features.has("shader-f16") ? null : "no half floats";
}
