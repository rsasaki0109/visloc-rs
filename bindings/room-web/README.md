# visloc-room-web

The [room map](../../docs/room_map.md) on a phone: walk through a room or an
office, and what stands where, and how many of each, appears in 3D and as a
list. A page of its own; everything runs on the phone, and no picture leaves it.

The site carries it at <https://rsasaki0109.github.io/visloc-rs/room/>
(`.github/workflows/pages.yml` builds it on every push to `main`).

```bash
../wasm/build.sh   # the VIO, both builds
./build.sh         # web/pkg, web/vio, web/vendor
python3 ../wasm/serve.py --root web   # http://127.0.0.1:8787
```

A phone needs https, for example through a tunnel (see `../wasm/README.md`).

- `src/lib.rs`: `visloc_objects::RoomMapper` for JavaScript.
- `web/things.json`: the kinds of things: the detector's classes, names, sizes
  they can have, and which are easily mixed up.
- `web/phone.js` (from `../store-web`) and `web/attempts.js` (from
  `../plan-web`): camera, motion sensors and VIO; what killed the page.
- `web/detect-worker.js`: the detector, on the CPU with ONNX Runtime Web.
- `web/map-worker.js`: the mapper. `web/view.js`: the 3D view.
  `web/app.js`: the page.
- `web/coverage.js`: which things in the picture are on the map, and what to say.
- `web/inventory.js`: the list: names, numbers, "on table 1", the CSV.
- `web/rooms.js`: keeps finished rooms in the browser (IndexedDB), with a small
  picture of every thing; of examples, only the last.
- `web/replay.js`: the example, `web/demo`, written by `tools/make_demo.py`.
  `tools/record_result.mjs` plays it to its end and keeps the result, which
  "See the result", or `?result`, shows at once. Run it again when the mapper
  or `things.json` changes.

`?debug` shows how long each step takes; `?speed=1` sets the example's speed.

## The detector

It is not part of the page. When somebody wants to film, the page downloads
D-FINE-S trained on Objects365, 8-bit
([onnx-community/dfine_s_obj365-ONNX](https://huggingface.co/onnx-community/dfine_s_obj365-ONNX),
Apache-2.0, 11 MB), checks its SHA-256 and keeps it in the browser. The photos
it was trained on have terms of their own: check them before commercial use.

Yellow dots are things found in the picture but not on the map yet, blue frames
those that are. Dots only: walk sideways.

**It has not been run on a real phone yet.**
