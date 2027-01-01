# visloc-sfm-web

visloc-rs's photo SfM in the browser: photos to camera poses and a sparse
point cloud, computed in a Web Worker, so the photos never leave the device.
It runs the pieces `gsplat_photos` runs natively: VLFeat-compatible SIFT,
ratio-tested mutual nearest-neighbour matching, two-view geometric
verification, and the COLMAP-port incremental mapper, which reads its input
from memory (`DatabaseCache::from_memory`). Where the browser has WebGPU,
SIFT and matching run on the GPU (`visloc-sift-gpu`'s `VlfeatSiftGpu` and
`GpuMatcher`, through their non-blocking `extract_async` and
`match_pairs_async`); verification and the mapper run in WebAssembly on the
CPU. Without WebGPU, everything runs on the CPU.

The site carries it at <https://rsasaki0109.github.io/visloc-rs/sfm/>
(`.github/workflows/pages.yml` builds it on every push to `main`). Add
`?cpu` to the address to keep SIFT and matching off the GPU.

```bash
./build.sh                      # web/pkg (the wasm and its glue), web/vendor (three.js)
python3 -m http.server -d web   # then open http://localhost:8000
```

`build.sh` needs the `wasm32-unknown-unknown` target and `wasm-bindgen-cli`
at Cargo.lock's `wasm-bindgen` (the lockfile was seeded from
`bindings/wasm`'s, so one CLI serves all three). It copies three.js from
`bindings/wasm/web/vendor`. One thread, so no COOP/COEP headers are needed.

- `web/app.js`: the page. It runs the sample photos (`web/samples/`) or the
  visitor's: picked files, a picked folder, or files and folders dropped
  anywhere on the page. It shows the cameras and points with three.js as
  they come. It offers the model three ways:
  - a COLMAP dataset (`colmap.zip`) for 3DGS trainers;
  - PLY (the points);
  - JSON (the cameras, intrinsics and points).
- After a model, **Make the Gaussian splat** trains a 3D Gaussian splat of
  the photos on this device: `visloc-gsplat-train`'s trainer on WebGPU, from
  the mapper's points, at 480 px (`?splat=640`), SH degree 1 and at most
  60,000 gaussians (`?splat-max=`). The canvas shows it as it trains.
  - *Length*: as many steps as fit in 60 s on the device (`?splat-seconds=`),
    from its measured speed, between 400 and 3,000; `?splat-steps=600` for
    exactly that many. **Stop here** ends it with what there is. A device too
    slow for 400 steps in the time goes over it.
  - *Saves* `splat.ply` (3DGS PLY) and `splat.splat`.
  - *Result card*: one picture of the splat, the device and the times, to
    share, copy or save (`bindings/wasm/web/result-card.js`, copied by
    `build.sh`).
  - *Quality*: on the courtyard sample, every 8th photo held out, the same
    code natively (`examples/photos.rs --splat 1200`) reaches 23.8 dB with
    50,165 gaussians at 480 x 320. The schedule
    (`TrainConfig::quick_preset`) was tuned on this scene, so expect less
    elsewhere.
  - *Speed*: on an iPhone (390 x 844 screen, so a 12 to 14; January 2027) the
    live splat of `slam/`, the same trainer, took 2,315 steps in 30 s on 58
    photos at 360 x 480, to 59,806 gaussians. This page's own splat has only
    run in headless Chromium on SwiftShader (software), desktop and emulated
    Pixel 7, at 100 to 200 px.
  - *Safari*: the trainer needs no subgroups, so none are asked for, and the
    backward pass avoids `atomicCompareExchangeWeak`, which Safari 26 does not
    compile.
  - *Memory*: replaced GPU buffers are freed at once (`OwnedBuffer`), not when
    the browser collects garbage, which a phone's memory does not last for.
    With that, the live splat of `slam/` also finishes on an iPhone 17, which
    had stopped partway.
  - *Errors*: a shader the browser cannot build stops the training with its
    name and the browser's message (the whole of it in the console), as does
    losing every gaussian.
- After a model, **Make the dense point cloud** runs `visloc-mvs`'s
  PatchMatch multi-view stereo (ACMMP: two scales, a planar prior pass and
  a geometric pass per scale) on 640 px images (`?dense=480` to change it)
  with 6 source views each, then fuses the depth maps into a coloured
  point cloud, drawn in place of the sparse points and saved as
  `dense.ply` (positions, normals, colours). PatchMatch runs on WebGPU,
  awaited so nothing blocks (`Session::densify`, `densify_gpu`); fusion on
  the CPU. Without WebGPU it falls back to the CPU with a light schedule,
  which takes minutes (see `docs/web-wasm-sfm_plan.md` §9).
- After the dense points, **Make a DEM and an orthophoto** (for aerial and
  drone sets) rasters them over the ground plane the photos suggest
  (`Session::rasters`, `visloc_mvs::raster`): `dem.asc` (an ESRI ASCII
  grid, the top surface with trees and buildings), `dem.json` (its frame in
  the model), `relief.png` and `ortho.png`, and the GeoTIFFs `dem.tif` and
  `ortho.tif`. When at least 3 photos, spread over more than a few metres,
  have a GPS fix with an altitude in their EXIF, they are on the UTM grid in
  metres and open in place in QGIS (to the fixes' accuracy: metres); else
  they are in the model's arbitrary units, and the page says why.
- `colmap.zip` holds `images/` and `sparse/0/` (`cameras.txt`, `images.txt`,
  `points3D.txt`, from `colmap_text`).
  - The photos go in at their own size, and the intrinsics and keypoints
    are scaled from the 800 px working size per axis.
  - A photo whose EXIF orientation is not upright is redrawn upright (JPEG,
    quality 0.95), as the SfM saw it, since trainers do not all apply the
    tag.
  - Whitespace in names becomes `_`.
  - The trainers' loader here reads it, for example `colmap_resize`.
- A video (picked, or dropped; on a phone the picker usually offers the
  camera too) becomes
  photos in the page before the worker sees them. It takes up to 40 frames,
  at most two a second, spread over the video. Each is the sharpest of three
  moments in its share of the video (the variance of the Laplacian on a
  200 px grey copy), since a hand-held phone blurs as it moves. They are
  saved as JPEGs at most 1600 px on the long side, and the COLMAP export
  carries those. A video's frames have no EXIF, so the mapper starts from
  27 mm (35 mm equivalent; a phone's main camera) and refines it. In
  headless Chromium emulating a Pixel 7 (CPU), a 19 s VP9 slideshow of the
  courtyard photos gave 38 frames in 11 s and placed all 38, the focal
  length refined from 600 px to 440 px (the sample's given 440 px).
- Photos whose EXIF holds GPS fixes (at least 3 with an altitude, spread
  over more than a few metres) are reconstructed with them: above 40 photos
  each is matched with its 16 nearest as well as the next 8, which ties the
  strips of a flight together, and the bundle adjustment holds the cameras
  to the fixes (`src/gps.rs`; measured in `docs/web-wasm-sfm_plan.md` §9).
- Frames come in order, so a video is not matched every pair against every
  pair: each frame is matched with its next 8, and every 4th frame with
  every other 4th (`Session::plan_sequential`), so a loop back to the start
  still closes. On the run above that is 209 pairs instead of 703;
  matching took 20.5 s instead of 48 s and the whole run 54 s instead of
  80 s, all 38 still placed. The next 8 alone placed 22 of 38; frames at
  640 px with 1500 keypoints placed 30 of 38 in 39 s, so neither is used.
  It is not yet tried on a phone's own video, with its blur and rolling
  shutter.
- On a phone the page scrolls: the panel, then the 3D view below it. Touch
  screens get no folder button.
- `web/worker.js`: decodes each photo with the browser's decoder (which
  applies its EXIF orientation), drives a `Session` (`init_gpu`,
  `add_photo`, `set_focal`, `plan_pairs`, `match_some`, `reconstruct`,
  `colmap`) and posts progress back. It sends the GPU 16 pairs per
  dispatch, so that each dispatch ends well inside the OS's GPU watchdog
  (2 s on Windows) on integrated GPUs too.
- The photos are shrunk to 800 px on the long side, with up to 2000
  keypoints each; each photo is matched with all others up to 40 photos and
  with the next 8 in name order beyond that. All photos must be the same
  size (one camera).
- The mapper's starting focal length comes from the photos' EXIF where it
  can (`read_exif`): the median 35 mm equivalent (tag 0xA405), converted on
  the diagonal (`focal_from_35mm`). Without it, the mapper starts from 1.2
  times the long side. Either way it refines the focal length and the
  principal point, and solves the photos a second time with the lens's
  distortion; the model that explains them better is kept. The splat and the
  dense points then use undistorted photos, and `colmap.zip`, which goes with
  your own photos, has the lens (an `OPENCV` camera).
- The GPU matches f32 descriptors, not the u8 ones `gsplat_photos` matches
  natively: in a browser `dot4U8Packed` can be the slower of the two (2.4
  times on an AMD RDNA 2 iGPU).

On the ETH3D courtyard sample (38 photos), headless Edge placed all 38
photos:

| Device | SIFT | Matching and verification | Mapper | In all |
|---|---|---|---|---|
| An 8 GB NVIDIA laptop GPU (WebGPU) | 2.8 s | 3.9 s | 3.1 s | 10 s |
| An AMD RDNA 2 iGPU (WebGPU) | 5.2 s | 14.1 s | 3.6 s | 23 s |
| CPU (`?cpu`) | 17.3 s | 31.9 s | 3.0 s | 52 s |

On a laptop with both, browsers usually take the integrated GPU; the
operating system's graphics settings can give the browser the other one.

Natively, on one thread and the CPU, SIFT takes 14.9 s, matching 13.1 s and
verification 2.7 s:

```bash
cargo run --release --example photos -- web/samples/courtyard --focal 440
```

`cargo test` runs the mapper on a synthetic scene, checks its COLMAP text,
the pair plan, and the EXIF reader in both byte orders.
