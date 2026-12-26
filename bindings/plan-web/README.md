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
  it has half floats, or on the CPU; first tried on `web/demo/check.jpg`.
- `web/attempts.js`: which of the two, and a note while something heavy runs. A
  phone that runs out of memory kills the page without an error and opens it
  again; a note found then says so on the start screen, and rules out the GPU if
  that was in use. iPhones and iPads always use the CPU (`?gpu` tries the GPU).
- `web/plan-worker.js`: the planner. `web/draw.js`: the plan's drawing.
  `web/hints.js`: what to do until floor and ceiling are known, and what a
  recording without a plan lacked. `?debug` shows how long each step takes.
  `web/measure.js`: corrects the sizes by walls somebody measured.
  `web/app.js`: the page.
- `tools/make_demo.py`: writes `web/demo`: a real room of ARKitScenes, whose
  result is drawn with the room's walls from a laser scan, and a virtual home
  (`?demo=home`). A demo plays as
  fast as the device keeps up with; `?speed=0.5` limits it.
- `tools/record_result.mjs`: plays a demo to its end and keeps its result in
  `web/demo`, which **See the result**, or `?result`, shows at
  once. Run it again when the demo or the method changes.

## The network

[Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small)
(Apache-2.0): with half floats on the GPU (50 MB), with 8 bits on the CPU
(27 MB). **Film my own room** opens the page on how to film, which
meanwhile downloads it from Hugging Face, checks its SHA-256 and keeps it in the
browser. The camera needs a second tap there: iPhones ask for the motion sensors
only right after one. The demo needs no network;
it plays disparity maps made beforehand.

## Checked so far

In headless Chromium emulating a Pixel 7, on a 4-core machine without a GPU,
with the demo's virtual home:

- With the real network on the CPU (about 2 s a picture, the demo at a third of
  its speed) it draws both rooms and the door: 27.0 m² in all (true: 29.2) and
  a ceiling of 2.37 m (2.40).
- With the demo's maps made beforehand, at the speed that machine keeps up with
  (about half): both rooms and the door, 27.2 and 29.8 m² in two runs.
- The real room's demo, at the speed that machine keeps up with: 20.9 m²
  (true: about 19.5) with its recess and a ceiling of 2.66 m (2.65). It
  changes from run to run: 18.9 to 21.1 m² in six others lately.
- Typing in measured walls (one, then one across it), tapping a wall, undoing it,
  the saved image and data, on both demos' results.
- The camera path with a fake camera and synthetic motion events: starts,
  estimates depth, finishes without a plan, says what was missing, films again,
  goes back. Also a download that fails and is repeated, and a refused camera or
  motion sensor.

The method was also run, outside the page, on recordings of 18 real rooms: see
"Real rooms" in [docs/floor_plan.md](../../docs/floor_plan.md).

On a real phone it has been started once, on an iPhone: the camera, the VIO
(13 ms a frame) and the floor worked, the ceiling was not found. The network ran
on the CPU, at 1.9 s a picture, because the page looked for its test map in the
wrong place and so never used a GPU; and the phone was pointed at the bare
ceiling. Both are dealt with, but **no real phone has made a plan yet, and the
network has not been seen running on a GPU.** With a map every 2 s instead of three
a second, 26 of 54 plans of the real rooms were badly wrong instead of 11.
