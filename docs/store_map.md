# Store map: shelves and products in 3D from a phone's walk

Walk through a store with a phone and get its shelves and the products on them
in 3D, growing as you walk. The map holds vertical shelf faces and, on each,
the rectangle of every product; both are metric.

```text
phone video + IMU -> mono-inertial VIO -> poses, feature tracks --+
      |                                                           +-> shelf faces -> products
      +-----------> product detector --> boxes per frame ---------+
```

- **Poses**: the browser demo's VIO (`bindings/wasm`), run on a recording.
- **Points**: a feature track is triangulated from the poses as they were when
  its frames came in, and kept if it lies on a product box.
- **Shelf faces** (`visloc_objects::store_map`): lines in the floor plan with
  many such points, facing the phone. Vertical by construction.
- **Products**: each frame's boxes are cast onto the faces and merged over the
  frames that see the same place. Products seen too rarely are left out.

The map is rebuilt from everything seen so far every few frames; nothing uses
later frames.

## Run

`scripts/store_map/make_test_store.py` makes an input with ground truth; for a
real store, record with the browser demo and cut the video into frames.

```bash
# 1. poses and tracks (from bindings/wasm)
cargo run --release --example replay -- phone.vrec --out traj.csv --tracks-out tracks.csv
# 2. product boxes (pip install onnxruntime opencv-python-headless)
python3 scripts/store_map/detect_products.py --frames frames \
    --model sku110k-yolo11-s640.onnx --out boxes.csv
# 3. the map; --camera is that of the recording, half the size of the frames here
cargo run --release --features image-io --example objects_store_map -- \
    --poses traj.csv --tracks tracks.csv --camera 465.5,465.5,179.5,319.5 \
    --frames frames --boxes boxes.csv --box-scale 0.5 --out store_map.json
# 4. the video (Node with Playwright, ffmpeg, three.js)
python3 scripts/store_map/render_store_map.py --map store_map.json --frames frames \
    --boxes boxes.csv --three three.module.js --out store_map.mp4
# against the truth, for a made store
python3 scripts/store_map/evaluate_store_map.py --map store_map.json --truth store/truth.json
```

`objects_store_map --model sparse/0` takes a COLMAP text model instead, for a
video without an IMU. `photos_sfm` (`crates/gsplat-train`) makes one on the
CPU, but shelves of repeated products and blank walls are hard for it: on an
earlier version of the test store it registered 35 of 102 frames.

The detector is not part of this repository. The one used here is
[sku110k-yolo11](https://huggingface.co/chistopat/sku110k-yolo11-object-detector);
SKU-110K is for non-commercial use, so check the terms before using it.

## Measured on the test store

One run: an 18 s, 13.4 m walk around an island shelf, 540 frames at 30 fps,
616 products on five shelf runs. **The store is virtual and its IMU is
simulated**; the products are cut out of real shelf photos
([SKUs_on_shelves_PL](https://huggingface.co/datasets/shelfwise-by-form/SKUs_on_shelves_PL),
CC BY 4.0). No real store has been scored.

| | |
|---|---|
| Camera path, after similarity alignment | 2.3 cm RMSE, 4.6 cm at most |
| Scale | 0.5 % too small |
| Products found, of the 452 well in view | 412 (91 %) |
| Mapped products that are right | 417 of 439 (95 %) |
| Product position | 3.9 cm median, 9.4 cm at 90 % |
| Shelf faces | 6 for the 5 runs (one is in two parts), 0.2 to 5.9 cm off |

Time per step on a 4-core CPU, no GPU: VIO 38 ms per frame, map update 3 ms
(6 ms at most), detection 291 ms per frame. So VIO and map come to about 25 frames
per second and the detector to 3; live use needs a GPU for it, or fewer frames. The steps run one
after the other on a recording; there is no live phone app of it.

## Limits

- Products are flat rectangles on vertical faces: no freezers, tables, baskets
  or curved displays.
- Products are found, not identified.
- A place seen again is not recognised (no loop closure), so drift adds up on
  long walks.
- The video draws shelf depth, boards, the walker and the floor for looks. The
  floor is put 1.45 m below the phone's start (`--camera-height`).
