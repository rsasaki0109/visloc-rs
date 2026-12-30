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
  its frames came in, once it has been seen on a product box. It stays a
  product's in the frames between, so the detector need not look at them.
- **Shelf faces** (`visloc_objects::store_map`): lines in the floor plan with
  many such points, facing the phone. Vertical by construction.
- **Products**: each frame's boxes are cast onto the faces and merged over the
  frames that see the same place. Products seen too rarely are left out.

The map is rebuilt from everything seen so far whenever boxes come in; nothing
uses later frames.

## On a phone

<https://rsasaki0109.github.io/visloc-rs/store/> does all of this in the
browser of a phone, with a demo that needs no camera
([bindings/store-web](../bindings/store-web/README.md)).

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
    --frames frames --boxes boxes.csv --box-scale 0.5 --out store_map.json \
    --every 10 --delay 10 --min-views 2
# 4. the video (Node with Playwright, ffmpeg, three.js)
python3 scripts/store_map/render_store_map.py --map store_map.json --frames frames \
    --three three.module.js --out store_map.mp4
# against the truth, for a made store
python3 scripts/store_map/evaluate_store_map.py --map store_map.json --truth store/truth.json
```

`--every 10 --delay 10` maps as a live run would: the detector looks at every
tenth frame and its boxes come in ten frames later.

`objects_store_map --model sparse/0` takes a COLMAP text model instead, for a
video without an IMU. `photos_sfm` (`crates/gsplat-train`) makes one on the
CPU, but shelves of repeated products and blank walls are hard for it: on an
earlier version of the test store it registered 35 of 102 frames.

The detector is not part of this repository. The one used here is
[sku110k-yolo11](https://huggingface.co/chistopat/sku110k-yolo11-object-detector);
SKU-110K is for non-commercial use, so check the terms before using it.

The page uses the same project's small model where the browser's GPU can run
it, and the nano one on the CPU, which is what iPhones get: the GPU's build of
the runtime takes too much memory there. Measured in Chromium on a 4-core
machine, on the CPU, and on 19 SKU-110K photos:

| | Small (38 MB) | Nano (11 MB) |
|---|---|---|
| Memory at its peak | 384 MB with the GPU's build, 235 with the CPU's | 175 MB |
| Time per tile, two tiles a picture | 465 ms | 160 ms |
| Products found, and right, in the photos | 94 %, 91 % | 92 %, 89 % |
| Products found, and right, on the test store's map | 88 %, 99 % | 83 %, 99 % |

## Measured on the test store

One run: an 18 s, 13.4 m walk around an island shelf, 540 frames at 30 fps,
616 products on five shelf runs. **The store is virtual and its IMU is
simulated**; the products are cut out of real shelf photos
([SKUs_on_shelves_PL](https://huggingface.co/datasets/shelfwise-by-form/SKUs_on_shelves_PL),
CC BY 4.0). No real store has been scored.

With the detector at every tenth frame, its boxes ten frames late, and
products from two detections on (`--every 10 --delay 10 --min-views 2`):

| | |
|---|---|
| Camera path, after similarity alignment | 2.2 cm RMSE, 4.4 cm at most |
| Scale | 0.5 % too small |
| Products found, of the 452 well in view | 417 (92 %) |
| Mapped products that are right | 426 of 439 (97 %) |
| Product position | 4.5 cm median, 8.9 cm at 90 % |
| Shelf faces | 6 for the 5 runs (one is in two parts), 0.5 to 6.4 cm off |

How often the detector looks, and how many detections make a product:

| Every, delay (frames) | Detections | Found | Right |
|---|---|---|---|
| 1, 0 | 3 | 94 % | 95 % |
| 5, 0 | 3 | 90 % | 94 % |
| 10, 10 | 3 | 82 % | 97 % |
| 10, 10 | 2 | 92 % | 97 % |
| 20, 20 | 3 | 43 % | 97 % |

`--min-views 2` was chosen on this same store.

Time on a 4-core CPU without a GPU, the VIO and the detector (two threads)
running at once: 23 ms per frame for the VIO (95 % within 47 ms), 222 ms per
detection, 2 ms per map update (4 ms at most). At 30 fps there are 33 ms per
frame and 333 ms per ten frames, so the work fits in real time on average. The
steps above are separate programs on a recording; the page runs them live, but
has not been timed on a phone.

## Nothing in view

With a blank wall, the floor or a hand before the camera, only the motion
sensors carry the position on. In 11 pieces of real walks with an iPhone
([ADVIO](https://github.com/AaltoVision/ADVIO), motion as a browser gives it),
with the picture blanked after 20 s, the position had moved off by

| Blank for | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|
| Median | 0.2 m | 0.4 m | 0.7 m | 1.3 m |
| Largest | 0.5 m | 1.3 m | 2.0 m | 3.8 m |

against ARKit's path. So nothing is put on the map from such frames, and after
1.5 s the page stops, asks to go back to the last place and to hold still, and
goes on from there. The map so far stays. In the same walks, unblanked, the
page's gyroscope setting (`gyroJitterPower` 1) had a mean path error of 1.2 m
over 38 s, the VIO's default 1.9 m; nearly all of that is one walk that the
default lost.

## What the page says while filming

Yellow dots are products not on the map, blue frames those on it. The page
counts how many products of the last picture are on the map; at 80 % in two
pictures running it says that this part is done. A walk that gave no map says
what was missing. The 80 % is a round number, tried on the demo only.

## What is on the shelves

After a walk, the page shows each shelf from the front, with its products by
row, and for the whole store:

- **Facings**: how often each product stands on the shelves, and where.
- **Possible gaps**: empty spots inside a row, wider than 6 cm and than 3/4 of
  the row's usual product. Sold out, or missed by the detector.
- **Share of shelf**: the width of the products with a given word on the
  package, of the width of all.
- **Eye and hand level**: products 0.85 to 1.5 m over the floor, if the phone
  was held at 1.45 m.

The shelves alone say nothing of sales or profit. For that the page takes a CSV
of the store's sales by product (UTF-8, UTF-16 or Shift_JIS; columns for the
name and for sales, profit or units), reads it on the device, and compares each
product's share of sales with its share of the shelf width:

- 1.5 times as much or more: a candidate for more room. 0.67 times or less, with
  two facings or more: a candidate for less.
- Lines are matched to products by exactly the same name, or by the number in a
  sheet that the page saves for filling in. That sheet fits only the walk it was
  saved from. Shares are among matched products; the page says how much that is.
- By words on the packages (brands, say), names need only have the word.

These are candidates to check. The two limits are round numbers, not fitted to
any store, and the comparison has only been tried with made-up sales.

A finished walk is kept in the browser, on the device only, with its names and
sales, and can be opened again from the start screen or deleted there. A walk
also ends, and is kept, when the page goes to the background. Clearing the
browser's data removes the walks.

Measured on the page's demo (the store above, 457 products listed, 438 of them
matched to true ones):

| | |
|---|---|
| Pairs of the same product put together | 92 % (318 of 345) |
| Products with a name | 57 % (242 of 427) |
| Products with a right word in their name | 52 % (220 of 427) |
| Words that are right | 85 % (310 of 363) |
| Possible gaps with no product there in truth | 11 of 12 |

The 427 are those with text that can be read on the sharp original photo. That
reading, by the same models, is what "right" is judged by, as the photos come
without names. The likeness thresholds were chosen on this same store.

## Limits

- Products are flat rectangles on vertical faces: no freezers, tables, baskets
  or curved displays.
- Products are found and grouped by looks. Their names are only words read off
  the packages, right for about half of the products, and are not matched to a
  product list or barcodes.
- A place seen again is not recognised (no loop closure), so drift adds up on
  long walks.
- The video draws shelf depth, boards, the walker and the floor for looks. The
  floor is put 1.45 m below the phone's start (`--camera-height`).
