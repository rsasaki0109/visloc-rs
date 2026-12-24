# visloc-plan-web

A home's [floor plan](../../docs/floor_plan.md) on a phone: look around in
every room and walk through the doors, and the plan draws itself, with sizes,
areas and the ceiling's height. No tapping. A page of its own, separate from
the VI-SLAM demo and the store map; everything runs on the phone, and no
picture leaves it.

The site carries it at <https://rsasaki0109.github.io/visloc-rs/plan/>
(`.github/workflows/pages.yml` builds it on every push to `main`).

```bash
../wasm/build.sh   # the VIO, both builds
./build.sh         # web/pkg, web/vio, web/vendor, web/phone.js
python3 ../wasm/serve.py --root web   # http://127.0.0.1:8787
```

A phone needs https, for example through a tunnel (see `../wasm/README.md`).

- `src/lib.rs`: `visloc_objects::FloorPlanner` for JavaScript.
- `web/phone.js`: copied from `../store-web/web`: camera and motion sensors, or
  the demo, into the browser VIO.
- `web/depth-worker.js`: the depth network, with ONNX Runtime Web on WebGPU if
  it has half floats, or on the CPU. On WebGPU it is first tried on
  `web/demo/check.jpg`.
- `web/plan-worker.js`: the planner. `web/draw.js`: the plan's drawing.
  `web/measure.js`: corrects the sizes by walls somebody measured.
  `web/app.js`: the page.
- `tools/make_demo.py`: writes `web/demo`: a real room of ARKitScenes, whose
  result is drawn with the room's walls from a laser scan, and a virtual home
  (`?demo=home`). A demo plays as
  fast as the device keeps up with; `?speed=0.5` limits it.
- `tools/record_result.mjs`: plays a demo to its end and keeps its result in
  `web/demo`, which the start screen's second button, or `?result`, shows at
  once. Run it again when the demo or the method changes.

## The network

[Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small)
(Apache-2.0), 50 MB. The start screen downloads it from Hugging Face when asked
to, checks its SHA-256 and keeps it in the browser. The demo needs no network;
it plays disparity maps made beforehand.

## Checked so far

In headless Chromium emulating a Pixel 7, on a 4-core machine without a GPU,
with the demo's virtual home:

- With the real network on the CPU (about 2 s a picture, the demo at a third of
  its speed) it draws both rooms and the door: 27.0 m² in all (true: 29.2) and
  a ceiling of 2.37 m (2.40).
- With the demo's maps made beforehand, at the speed that machine keeps up with
  (about half): both rooms and the door, 27.2 and 29.8 m² in two runs.
- The real room's demo, at the speed that machine keeps up with: 19.7 m²
  (true: about 19.5) with its recess and a ceiling of 2.59 m (2.65); earlier
  versions gave 20.1 to 21.4 m² in five runs. Its shape changes a little from run
  to run.
- Typing in measured walls (one, then one across it), tapping a wall, undoing it,
  the saved image and data, on both demos' results.
- The camera path with a fake camera and synthetic motion events: starts,
  estimates depth, finishes, goes back.

The method was also run, outside the page, on recordings of 18 real rooms: see
"Real rooms" in [docs/floor_plan.md](../../docs/floor_plan.md).

**The page has not been run on a real phone, in a real home, or with the network
on a GPU yet.**
