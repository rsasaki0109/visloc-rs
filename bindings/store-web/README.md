# visloc-store-web

The [store map](../../docs/store_map.md) on a phone: walk along the shelves,
and they appear in 3D with the products on them. A page of its own, separate
from the VI-SLAM demo; everything runs on the phone, and no picture leaves it.

The site carries it at <https://rsasaki0109.github.io/visloc-rs/store/>
(`.github/workflows/pages.yml` builds it on every push to `main`).

```bash
../wasm/build.sh   # the VIO, both builds
./build.sh         # web/pkg, web/vio, web/vendor
python3 ../wasm/serve.py --root web   # http://127.0.0.1:8787
```

A phone needs https, for example through a tunnel (see `../wasm/README.md`).

- `src/lib.rs`: `visloc_objects::StoreMapper` for JavaScript.
- `web/phone.js`: camera and motion sensors, or the demo, into the VIO of
  `bindings/wasm` (its worker, unchanged). Shares that page's calibration of
  the phone.
- `web/detect-worker.js`: the product detector, with ONNX Runtime Web on WebGPU,
  or on the CPU without it. It gets a frame whenever it is free, at most
  three times a second.
- `web/map-worker.js`: the mapper. `web/view.js`: the 3D view.
  `web/app.js`: the page.
- `web/shelf.js`: the screen "On the shelves", which opens once the walk is
  over: every shelf from the front, its products row by row, possible gaps,
  share of shelf, and a CSV. `web/contents.js` works these out;
  `web/names-worker.js` reads the names off the packages; `web/sales.js` sets
  the store's own sales (a CSV, read on the device) against the shelves.
- `web/walks.js`: keeps every finished walk in the browser (IndexedDB) with its
  products' pictures, names and sales, 2 to 3 MB for the demo's 460 products;
  of demo walks, only the last. `web/shot-worker.js` compresses the pictures.
- `tools/make_demo.py`: writes `web/demo`. The demo plays as
  fast as the device keeps up with; `?speed=0.5` limits it.
- `tools/record_result.mjs`: plays the demo to its end and keeps its result in
  `web/demo`, which the start screen's second button, or `?result`, shows at
  once. Run it again when the demo or the method changes.

## The reader

Also not part of the page: a button downloads PP-OCRv5 mobile
([detection](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx),
[recognition](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx);
PaddleOCR, Apache-2.0, 21 MB, checked by SHA-256 and kept in the browser). It
runs on the phone's CPU.

## The detector

It is not part of the page. The start screen downloads one from Hugging Face
when asked to
([sku110k-yolo11](https://huggingface.co/chistopat/sku110k-yolo11-object-detector),
38 MB, checked by its SHA-256 and kept in the browser), or takes an `.onnx`
file: any one-class YOLOv8 or YOLO11 with output `[1, 5, N]`. That model was
trained on SKU-110K, which is for non-commercial use only. The demo needs no
detector; it plays boxes found beforehand.

On WebGPU the model is first tried on `web/demo/check.jpg`; a GPU that finds
too few products there is passed over for the CPU.

Yellow dots are what the detector finds in the picture, blue outlines the
products already on the map. Dots without outlines: walk sideways. No dots: the
detector sees no product.

## Checked so far

In headless Chromium emulating a Pixel 7, on a 4-core machine without a GPU:

- The demo, which slows itself to about a third of its speed there: 6 shelf
  faces and 464 products (439 natively).
- The demo at a fifth of its speed with the real detector in the browser: 6
  faces and 438 products, 1.2 s per look on the CPU.
- The camera path with a fake camera and synthetic motion events: starts,
  tracks, detects, stops.

**It has not been run on a real phone or in a real store yet.**
