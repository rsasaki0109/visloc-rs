# Web (WASM + WebGPU) in-browser SfM — plan / feasibility record

Status: **parked**. The mapper core was proven to compile and run on
`wasm32-unknown-unknown`, but the product is on hold (the only hard
requirement it adds is a static host that can send `COOP`/`COEP` response
headers; GitHub Pages cannot). This document is the design + evidence record
so the work can be resumed without repeating the spike.

Since then, two pieces of it have landed. The browser VIO (`bindings/wasm`)
runs with wasm threads on GitHub Pages through a service worker that adds
the headers (`web/coi-sw.js`), so the hosting question below has an answer.
And the viewer end of the pipeline runs there: `bindings/splat-web` draws
visloc-rs's 3DGS rasterizer on WebGPU, showing a scene that visloc-rs posed
and trained from photos (natively, for now).

Now W1 and W2 (§6) are done too, on the CPU and on one thread:
`bindings/sfm-web` runs SIFT, matching, two-view verification and the
mapper in a page's worker on GitHub Pages (`sfm/`), and shows the cameras
and points with three.js. On the ETH3D courtyard (38 photos at 800 px) a
headless Edge took 50 s and placed all 38. The mapper reads its input from
memory (`DatabaseCache::from_memory`); the §2 changes are in, with a clock
that stands still on wasm (`visloc-slam`'s `time_compat`) instead of
`web-time`.

And the WebGPU half of W3: where the browser has WebGPU, SIFT and matching
run on the GPU (`visloc-sift-gpu`'s ports, through non-blocking
`extract_async` / `match_pairs_async`). The same 38 photos take 10 s on an
8 GB NVIDIA laptop GPU and 23 s on an AMD RDNA 2 iGPU, which is what
browsers on such a laptop take by default (52 s on the CPU). There
verification and the mapper (CPU, one thread) take 7 s of the 10.

And §0's export: the page writes a COLMAP dataset (`colmap.zip`: `images/`
and `sparse/0/` as text, the photos upright at their own size). It takes a
visitor's photos dropped as files or folders, and starts the mapper from
their EXIF's 35 mm equivalent focal length. Still open: threads, video, and
photos of several sizes (one camera each).

And a dense step after the mapper (W5, §9): `Session::densify` runs
`visloc-mvs`'s PatchMatch (ACMMP: multi-scale, planar prior, geometric
consistency) on WebGPU in the page's worker and fuses the maps into a
coloured point cloud the page draws and exports (`dense.ply`). From it,
`Session::rasters` makes a DEM and an orthophoto. Still open there: a GPU
fusion and colour balancing.

And a Gaussian splat trained in the tab: `Session::splat_start` runs
`visloc-gsplat-train`'s trainer on WebGPU from the mapper's points, with a
schedule fitted to a minute (`bindings/sfm-web/README.md`). Still open there:
its speed on real phones, a readback of two counters every step (indirect
dispatches would save it), and splatting while the camera is still moving,
from the browser VIO's poses instead of the SfM's.

## 0. Product UX (the target)

> No upload, no install, no setup. Drop images or a video, run the pipeline in
> the browser, export, and drop the result into your favourite 3DGS tool.

- 100% client-side: image bytes never leave the machine.
- Input: image set or video (frames extracted in-browser).
- Output: COLMAP text model (`cameras.txt` / `images.txt` / `points3D.txt`)
  that nerfstudio / gsplat / Postshot / etc. can consume directly.
- Scope is deliberately small (tens of images, one scene): browsers cannot
  host the 10k-image / multi-GB native runs.

## 1. What is already proven (spike evidence, 2026-09-16)

Environment: `rustc 1.94.0`, `wasm32-unknown-unknown` target, Node v22.

1. **Compiles**: `visloc-core`, `visloc-vision`, and `visloc-slam` (including
   the whole `colmap_incremental` mapper port) build for
   `wasm32-unknown-unknown` after two small changes (§2).
2. **Runs**: a temporary `#[wasm_bindgen]` cdylib called
   `colmap_incremental::spike::run_synthetic(n)`, which builds the synthetic
   two-camera rig scene (using the crate's `test_support`) and runs the full
   `pipeline::run` (initial-pair search → incremental registration →
   triangulation → local BA → global BA, i.e. GP3P and the native
   Schur-complement solver). Results under Node:

   | frames | registered | wall |
   |---|---|---|
   | 10 | 10 | 370 ms |
   | 20 | 20 | 336 ms |
   | 40 | 40 | 1017 ms |
   | 80 | 80 | 2316 ms |

   Release wasm artifact: ~2.4 MB (before `wasm-opt`).
3. **rayon is not a blocker**: `par_iter()` / `into_par_iter()` degrade to
   single-threaded execution on `wasm32-unknown-unknown` and produce correct
   results. Only a custom `rayon::ThreadPoolBuilder` fails (`build()` returns
   `Err`); the mapper path does not use one. A minimal standalone check
   produced `run_parallel -> 999000`, `run_range -> 999000`,
   `run_threadpool -> -1`.
4. `onnx-inference` is off by default, so no ONNX Runtime / native libraries
   are pulled into the wasm build.
5. `pipeline::run` is filesystem-free: `std::fs` in this crate is confined to
   load/export helpers (`database_cache.rs`, `reconstruction.rs`), so the
   mapper can be driven entirely from in-memory data.

## 2. Required source changes (proven during the spike, reverted when parked)

- **RNG.** `rand`/`getrandom` need the `js` backend on
  `wasm32-unknown-unknown` (uses `crypto.getRandomValues`). Add a
  target-scoped dependency (e.g. in `crates/vision/Cargo.toml`):
  ```toml
  [target.'cfg(target_arch = "wasm32")'.dependencies]
  getrandom = { version = "0.2", features = ["js"] }
  ```
  Feature unification enables it for the whole graph. (RANSAC itself uses
  seeded `StdRng`, so OS entropy is only needed if some path calls it.)
- **Clock.** `std::time::Instant::now()` panics on `wasm32-unknown-unknown`
  with `time not implemented on this platform`. The mapper path has ~11 call
  sites (`bundle_adjustment.rs`, `incremental_triangulator.rs`,
  `pipeline.rs`, `rig_ba_solver.rs`). Add a target-scoped `web-time` dependency
  and a small alias module:
  ```rust
  pub(crate) mod time_compat {
      #[cfg(not(target_arch = "wasm32"))]
      pub(crate) use std::time::{Duration, Instant};
      #[cfg(target_arch = "wasm32")]
      pub(crate) use web_time::{Duration, Instant};
  }
  ```
  and import `Instant` from it instead of `std::time`.
- Do **not** use custom rayon thread pools in the wasm path.

## 3. Hosting: COOP/COEP is mandatory for threads

Prior art `https://offlinetools.io/colmap-landing/` (an unofficial browser
port of COLMAP) is **not** single-threaded: its `app.js` refuses to start
without `window.crossOriginIsolated` and `SharedArrayBuffer`, requires
COOP/COEP headers for "WebAssembly threads", runs the engine in a `Worker`,
derives thread counts from `navigator.hardwareConcurrency`, and uses WebGPU
for SIFT. It is served from Cloudflare with
`cross-origin-opener-policy: same-origin` and
`cross-origin-embedder-policy: require-corp`.

Consequences:

| host | COOP/COEP | wasm threads | verdict |
|---|---|---|---|
| GitHub Pages | no custom headers | no | serial only |
| Cloudflare Pages / Netlify / Vercel | `_headers` / `netlify.toml` / `vercel.json` | yes | **recommended** |
| GitHub Pages + `coi-serviceworker` | injected by a SW | yes (hacky) | fallback |

Parked decision: use a header-capable static host (Cloudflare Pages is the
cheapest equivalent to the prior art). A single-threaded GitHub Pages build
remains possible as a degraded mode but severely limits image count.

## 4. Architecture

```text
browser (cross-origin isolated)
├── UI / viewer (TS + three.js or a wgpu renderer)
├── Web Worker  ── owns the wasm engine (SharedArrayBuffer, threads)
│   ├── feature extraction   (WebGPU compute; fallback: wasm SIFT, serial)
│   ├── matching + ratio + geometric verification (WebGPU / wasm)
│   └── visloc mapper (wasm): DatabaseCache -> pipeline::run -> model
└── main thread ── image decode (createImageBitmap), video frames (WebCodecs),
                   COLMAP text export as strings -> download / File System API
```

- New wasm-facing API (e.g. `crates/visloc-wasm`): `add_image(keypoints,
  descriptors)`, `add_matches(pair, correspondences)`, `run(options)`,
  `export_colmap() -> String` (do **not** go through `std::fs`), plus progress
  callbacks.
- Feature extraction/matching must be built for the browser (the native
  pipeline consumes pre-extracted features + a verified pair graph). Options:
  1. port visloc's own SIFT + matcher to wasm/WebGPU (CPU serial first),
  2. use ONNX Runtime Web (WebGPU EP) with the exported SuperPoint/LightGlue
     models the repo already ships tooling for.
- Export: add a string-returning variant of `Reconstruction::export_colmap_text`
  (the current one writes files) so results can be zipped in-browser.
- Video: `WebCodecs` `VideoDecoder` (or `<video>` + `canvas`) to sample frames
  at a chosen stride.

## 5. Performance hypothesis (to be measured, not assumed)

Claim under test: with wasm threads + WebGPU, the browser can beat
single-threaded native, and can approach multi-threaded native CPU on the
regular stages. It will not beat native + rayon + SIMD + (CUDA) on the
sequential mapper.

Amdahl breakdown of this repo's mapper: feature extraction/matching are
embarrassingly parallel (WebGPU win), BA is parallel/regular (WebGPU win),
but next-image selection + registration + triangulation scheduling are
sequential (native/CPU-bound). Small BAs are launch-overhead-bound and should
stay on the CPU.

Minimum microbenchmarks before any performance claim:

1. One fixed BA problem: native (rayon, all cores) vs wasm serial vs (later)
   WebGPU.
2. Feature extraction + matching: native CPU vs WebGPU, same images.
3. Whole-pipeline wall with a per-stage breakdown (extraction / matching /
   registration / BA) so the sequential floor is known.

## 6. Milestones

- **W1 — engine in a worker.** `crates/visloc-wasm` (wasm-bindgen) + `_headers`
  COOP/COEP on Cloudflare Pages; run the synthetic pipeline in a browser
  worker; threads enabled and thread count reported.
- **W2 — real images, CPU.** In-browser SIFT (wasm) + matcher + verification
  feeding `DatabaseCache`; SfM on ~20–50 images; string-based COLMAP export.
- **W3 — WebGPU.** Move feature extraction/matching to WebGPU compute; measure
  §5.1/§5.2.
- **W4 — UX.** drag-and-drop, video frame extraction, viewer, export to 3DGS
  tools, `wasm-opt` size reduction.

## 7. Open questions / risks

- Feature extraction parity with the COLMAP SIFT the native benchmarks use
  (keypoint space / thresholds) — the native parity work assumes COLMAP-style
  SIFT; a different extractor changes the graph.
- Memory ceiling: the native 10k run peaks ~4.8 GB; browser tabs cannot. Hard
  cap the image count and stream/evict data.
- Determinism: the port claims byte-identical repeats natively; wasm floats
  are IEEE-754 and should match, but thread scheduling must not affect the
  deterministic reductions (the port already restricts to geometry-indexed
  parallel iterators).
- Bundle size and first-load time; `wasm-opt -Oz`, lazy-load the engine.

## 8. Not done (parked)

- No committed wasm scaffolding; the `spike` feature / `test_support`
  exposure / `time_compat` alias and the target-scoped `getrandom`/`web-time`
  changes were reverted when parking. Re-apply per §2 to resume.
- No browser feature extractor/matcher, no string export, no UI, no host
  config. README is intentionally unchanged.

(Both since superseded by `bindings/sfm-web`, except the string export; see
the status at the top.)

## 9. Reference: WebSfM, and the dense step (W5)

F. Dahle, "WebSfM: photogrammetry in a browser tab", arXiv:2612.31255
(December 2026; MIT code at github.com/fdahle/websfm). It is the closest
prior art to this page: Rust kernels compiled to WebAssembly, with WebGPU
shaders, running SfM *and* multi-view stereo in a tab, and producing dense
clouds, DEMs, orthophotos and meshes. It compares against COLMAP, Metashape
and OpenDroneMap on ETH3D, drone (EuroSDR RPAS, UseGeo, Mill19) and
historical film datasets.

| | WebSfM | `bindings/sfm-web` |
|---|---|---|
| Features | SIFT; ALIKED, DISK, SuperPoint (ONNX) | SIFT (VLFeat-compatible, WebGPU or CPU) |
| Matching | NN + ratio, or LightGlue; RANSAC F | ratio-tested mutual NN (WebGPU or CPU); two-view verification |
| Mapper | E seed pair, P3P PnP, LM BA (Huber, Schur) | the COLMAP-port incremental mapper |
| Lenses | Brown-Conrady, Kannala-Brandt | one PINHOLE camera, one photo size |
| Dense | PatchMatch with planar priors, depth fusion | **PatchMatch (ACMMP) on WebGPU, CPU fusion (W5)** |
| Rasters | DEM, orthophoto, mesh | **DEM, orthophoto** (mesh natively only: TSDF) |

What to take from it, in order:

1. **Dense in the tab (done, W5).** `visloc-mvs` already had a wgpu
   PatchMatch; what kept it out of the browser was the blocking readback
   (`device.poll(wait)`), which a page cannot do. Now:
   - `visloc-mvs` reads its model and images from memory
     (`parse_text_model`, `Workspace::from_images`), writes PLY to memory
     (`ply_bytes`), and has a clock that stands still on wasm
     (`time_compat`, as `visloc-slam`'s).
   - The multi-scale pipeline is async at its core
     (`multi_scale_depth_maps_async` over an `AsyncEstimators` trait);
     the existing blocking functions drive the same code with a waker that
     never waits, so native results do not change (the dense PLY of the
     courtyard sample is byte-identical before and after).
   - `GpuPatchMatch` reads back without blocking (`estimate_async` and
     friends) and implements `AsyncEstimators`. Natively the readback still
     polls the device to completion, so its blocking API is unchanged.
   - `sfm-web` keeps each photo at its working size and, after the model,
     `Session::densify(max_size, sources, on_log)` runs the passes on a
     second WebGPU device (SIFT's stays as it is), then fusion on the CPU.
     Without WebGPU it falls back to the CPU with a light schedule (one
     scale, two iterations, no planar prior), which is slow (below).
2. **DEM and orthophoto rasters (done).** `visloc_mvs::raster`, on the
   CPU, natively (`examples/photos.rs --raster <dir>`) and in the page:
   - *Ground frame* (without GPS): up is against the mean viewing direction when the
     photos mostly look one way (a nadir set), else against their mean
     image-down direction. It is a guess from the photos, not a levelled
     frame: a set tilted as a whole gives a tilted DEM.
   - *DEM*: per cell, the 90% quantile of the points' heights; cells far
     off their neighbours' median take it; holes within 4 cells are filled.
     It is a surface model (DSM): trees and buildings are in it, the ground
     below them is not.
   - *Orthophoto*: each pixel's surface point takes its colour from the
     view most directly above it whose fused depth there does not
     disagree (which would mean an occluder).
   - *Files*: `dem.asc` (ESRI ASCII grid), `dem.json` (the ground frame in
     the model), `relief.png`, `ortho.png`.
   - *Georeferencing*: from the photos' GPS fixes when they allow it (see
     below), as GeoTIFFs; else units are the model's (arbitrary scale).
   - *Colours* are evened out between photos (below, "Colour balance").
3. **Its benchmarks.** Run the page (headless, as §1 and the README do) on
   ETH3D and a small drone set and report against native COLMAP, so the
   page's numbers sit next to WebSfM's.
4. Later: other lens models (needs undistortion before MVS, which assumes
   PINHOLE), photos of several sizes, wasm threads for the CPU paths.

### Measurements (ETH3D courtyard sample, 38 photos at 800 px)

Native, one thread (`RAYON_NUM_THREADS=1`, the page's CPU fallback), with
`examples/photos.rs --dense`:

| schedule | images | time | points |
|---|---|---|---|
| default (2 scales, planar prior, 1 geometric pass, 6 sources) | 640 px | > 8 min (stopped after the first scale's photometric and prior passes: 230 s + 250 s) | – |
| light (1 scale, 2 iterations, no prior, 1 geometric pass, 4 sources) | 400 px | 455 s | 164,624 |

So the CPU path is a fallback only; the page is meant to densify on
WebGPU.

In headless Chromium with WebGPU on SwiftShader (a software Vulkan, so
far slower than any real GPU; SfM with `?cpu`), the page's whole path, from
picking photos to the drawn dense cloud and `dense.ply`:

| photos | dense images | PatchMatch on | dense time | points |
|---|---|---|---|---|
| 10 | 240 px (default schedule) | WebGPU (SwiftShader) | 187 s | 40,453 |
| 10 | 240 px (same) | native CPU, 4 threads | 43 s | 40,152 |
| 8 | 160 px (same) | WebGPU (SwiftShader) | 71 s | 10,380 |

The GPU and CPU passes agree (planar priors cover 91.4% / 94.8% of pixels
at the two scales on WebGPU, 91.3% / 94.8% on the CPU; fused point counts
within 1%). Times on a real GPU are still to be measured (§5).

### Rasters on a drone set

The first 20 photos of OpenDroneMap's `odm_data_toledo` (DJI FC300X, nadir;
not in this repository), SfM at 800 px, 20 of 20 placed. No reference DEM
was compared; the results were checked by eye.

| photos | dense images | where | points | dense time | DEM | covered | orthophoto coloured | raster time |
|---|---|---|---|---|---|---|---|---|
| 20 | 320 px | native CPU, 4 threads | 245,735 | 159 s | 363 x 339 | 94% | 95% | 0.2 s |
| 20 | 640 px | native CPU, 4 threads | 1,019,074 | 822 s | 740 x 690 | 93% | 89% (before views without a depth were used as a second choice) | 0.9 s |
| 8 | 160 px | headless Chromium, WebGPU on SwiftShader | 19,019 | 61 s | 103 x 94 | 95% | 97% | < 0.1 s |

The 8-photo DEM slopes across the whole scene, which the 20-photo one does
not: its refined focal length is 530.7 px against 459.0 px with 20 photos.
A few nadir photos at one height hardly constrain the focal length, so
small sets need a known one, or GNSS, before their heights can be trusted.

### Georeferencing

`visloc_mvs::georef` fits the model to the photos' EXIF GPS fixes: each is
taken to UTM (WGS84, the first fix's zone; within 1 mm of PROJ on four test
points), and a similarity with outlier rejection maps the camera centres
onto them. The rasters are then on the UTM grid in metres, and `dem.tif` and
`ortho.tif` are GeoTIFFs with the EPSG code.

- Fixes near one line (under 10 m standard deviation across it) do not say
  how the model rolls about that line: that one angle comes from the photos'
  mean viewing direction, the rest from the fixes.
- With fewer than 3 fixes with an altitude, or under 5 m of spread, the
  rasters stay in the model's units, and the page says why.
- The fixes also take part in the SfM itself (next section).
- Heights are as good as the EXIF altitude, which can be off by a large
  constant: Toledo's puts the ground at about 5 to 10 m. Differences in
  height do not suffer from that.

On the Toledo photos:

| photos | dense images | fit RMS (horizontal, vertical) | check |
|---|---|---|---|
| 20 | 320 px | 0.8 m, 0.4 m | ground slope 0.1% or less along either axis |
| 12, one strip | 160 px | 0.4 m, 0.3 m | vertical was 1.3 m (page run) with both level angles from the photos |

These are residuals on the fixes used, not errors against survey points.
Against the orthophoto OpenDroneMap publishes with the set (a picture
without coordinates), matched by SIFT, ours is turned by 0.09 degrees and
its two axes' scales differ by 0.4%; that checks north, handedness and
shape, not position or scale. `rasterio` reads both files as EPSG:32617.

### GPS in the SfM

With the same minimum of fixes (3, over 5 m of spread), they are used twice
before the rasters:

- **Which photos to match.** Above 40 photos the page matches each photo
  with the next 8 only, which misses the neighbouring strips of a flight.
  With GPS each is also matched with its 16 nearest
  (`photo_pairs`). Videos have no fixes and are matched as before.
- **In the mapper's global bundle adjustments.** The COLMAP port gained
  `PipelineOptions::position_priors` (COLMAP's `use_prior_position`): each
  global BA first moves the model onto the fixes, then holds the camera
  centres to them, sigma 1 m horizontal and 2 m vertical, under a Cauchy
  loss that lets go of bad ones. Off without fixes: the courtyard sample's
  model is byte for byte what it was.

All 87 photos of the Toledo set (strips in two directions, 800 px, 2,000
keypoints), every fifth photo's GPS withheld from the run; RMS distance of
those 17 cameras from their own fixes after a similarity on the other 70:

| pairs | BA priors | pairs matched | withheld, horizontal | withheld, vertical |
|---|---|---:|---:|---:|
| next 8 | no | 660 | 3.55 m | 1.87 m |
| next 8 | yes | 660 | 3.32 m | 1.83 m |
| **next 8 and 16 nearest** | **yes** | 1,098 | **1.48 m** | 2.61 m |
| every pair | no | 3,741 | 1.48 m | 2.63 m |
| every pair | yes | 3,741 | 1.47 m | 2.63 m |

- **Here the pairs are the gain**: as good as matching everything, for 29%
  of the pairs. The priors add little once the block is well tied.
- **The vertical figure gets worse, by 0.7 m.** Against the
  well-tied models the first 34 photos' altitudes are about 2 m off one way
  and most of the others' a few metres the other; there is no reference
  that says which is right.
- **The priors matter for long, weakly tied captures.** On a synthetic 1 km
  road flight (two strips of 40 photos, few and noisy keypoints), they take
  the error of the camera positions from 6.1 m (after the best similarity)
  to 1.2 m.
- **Poor fixes do not bend a good model.** The courtyard photos with 5 m of
  noise (10 m vertical) and two 30 m jumps: 0.07 m from the model without
  GPS, over a 10 m spread, the same as with 1 m of noise. The model's own
  scale was 23% off its true value there; `rasters` fits its scale anew.

In the page (headless Chromium, CPU), 45 of these photos matched 519 pairs
instead of 324 and all were placed, in 152 s.

### Colour balance

Each orthophoto pixel shows one photo, so a change of exposure between
photos shows as a seam. `crates/mvs/src/balance.rs` evens them out in two
steps (`RasterOptions::balance_colours`, on by default):

1. one gain per photo and channel, a robust least-squares fit of the log
   colours of about 20,000 ground points in every photo that sees them;
2. the coarse colours (means over a 24th of a photo) are blended over all
   the photos that see a pixel, for what one gain cannot fix, such as darker
   corners. The detail stays one photo's, so nothing doubles or blurs.

`Orthophoto::seam_step` measures it: the brightness step (0 to 255) across
each border between two photos' areas, averaged along the border, RMS over
the borders. "Shaken" multiplies each photo and channel by a made-up gain
(within about 0.74 to 1.35) before the rasters are made:

| set | off | on | shaken, off | shaken, on |
|---|---:|---:|---:|---:|
| Toledo, 20 photos at 400 px | 10.2 | **3.0** | 23.1 | **2.7** |
| courtyard, 38 photos at 320 px | 20.6 | **8.3** | 32.7 | **8.4** |

The balanced orthophotos of the shaken and the original photos differ by
3.9 (Toledo) and 1.5 (courtyard) RMS. On Toledo it is 7.5 where the shaking
clipped the photo shown (15% of the pixels) and 2.9 elsewhere: a clipped
colour cannot be recovered, and bright ground keeps a tint. It costs 0.3 s
on the Toledo set (0.26 to 0.57 s, native). The colours suit looking at the map;
they are not calibrated reflectances.

### Splats on the live VIO's poses

Could a splat grow while the phone films, on the browser VIO's poses
(`bindings/wasm`) in place of the SfM's? Measured natively on two ADVIO
stretches: advio-15, a cafe corner (1.5 to 46 s, 128 frames, the sharpest of
every 0.35 s), and advio-23, a path past a statue (34 to 53 s, 95 frames, one
per 0.2 s). The same undistorted frames went through the page's SfM (450x800,
every pair) and got the VIO's live poses and landmarks
(`examples/advio.rs --landmarks-out`). Each splat: `gsplat_train --quick
--steps 1200 --max-gaussians 60000 --align-held-out 40`, 270x480, every 8th
frame held out. PSNR in dB, before / after fitting the held-out poses to the
finished splat; one run each.

| Poses | advio-15 | advio-23 |
| --- | ---: | ---: |
| SfM | 20.17 / 20.27 | 18.07 / 18.12 (its path jumps) |
| VIO | 16.85 / 17.25 | 18.01 / 18.10 |
| VIO, `--pose-lr 1e-3` | 16.10 / 17.85 | 17.44 / 18.02 |
| VIO, `--pose-lr 3e-3` | 15.22 / 18.48 | not run |
| VIO, focal x1.07 | 17.74 / 18.19 | |
| VIO, time offset -317 ms (from -300) | 16.74 / 17.25 | |
| VIO, focal x1.07 and -317 ms | 18.20 / 18.89 | |
| the same, `--pose-lr 3e-3` | 17.30 / 19.75 | |
| VIO, refined by `visloc_sfm_web::live` | **20.15 / 20.28** | 18.36 / 18.38 |

- On advio-15 the VIO's poses as they come cost 3 dB. The right focal length
  and time offset with pose refinement leave 0.5 dB of it.
- The focal factor is the SfM's own estimate (on advio-23 it said x1.038,
  which with -303 ms gave 17.73 / 17.84, no gain). A focal of x1.035 on
  advio-15 gained nothing (16.76 / 17.12). A live page has to find the focal
  length itself; the VIO's own estimate (`src/sync.rs`) read x0.86 to x1.09
  there, too loose for this.
- Pose refinement moves the scene off the frame of the held-out poses, so
  only the second number compares those rows.
- advio-23 decides nothing: the SfM it is compared with failed.
- Refining one focal factor with the splat (Adam on `log f`, 1e-3 a step,
  through the means' gradient as in `pose_opt`; tried, not kept) moved it to
  x1.03 from the calibrated value and gained nothing: 18.53 against 18.64
  with `--pose-lr 3e-3` alone (offset -317 ms, held-out poses fitted).
- What the VIO lacks there is the way back round the room. Against the SfM's
  positions (rms after a similarity), a prototype bundle adjustment of the
  keyframe poses and the focal length: 9.1 cm as the VIO leaves them; 8.7 cm
  on the VIO's own tracks (they last a few seconds; x1.04); 2.7 cm with
  matches of 1000 ORB corners too, 2.2 cm with 2000 SIFT ones, over the 1,277
  pairs of frames that the VIO's map says overlap (every pair: 8,128). The
  focal length came to x1.06 and x1.09, with no SfM.
- That is now `visloc_sfm_web::live` (`examples/live.rs`), at the VIO's
  360x640: 2.0 cm, focal x1.063, and a splat as good as on the SfM's poses.
  Natively on one thread, for the 128 keyframes: corners 0.8 s, 1,277 pairs
  6.1 s, bundle adjustment 1.8 s. Pairs planned as each keyframe arrives
  (`--online`, as the page does) give 2.0 cm too.

**The page** (`slam/`, **Splat**; `bindings/wasm/README.md`) films with a
preview and then trains afresh on the refined path. The preview's splat has to
show a place the camera has only just reached. Played natively on advio-15
(`examples/live.rs --preview 6`: six steps per keyframe at 180x320, the
newest keyframe's PSNR at every tenth, mean of twelve; the window's landmarks
are approximated by those that project onto a tracked point):

| Preview | mean dB | at 10 keyframes |
| --- | ---: | ---: |
| gaussians on the VIO's landmarks only | 10.6 | 12.1 |
| and on corners matched to earlier keyframes, no larger than 4% of their distance; every other step on the 6 newest views | 14.9 | 9.4 |
| and coarse ones where the image shows none, at the depth of the nearest | 15.5 | 15.7 |

The page itself ran only on Chromium's software WebGPU, at about one step a
second, with the ADVIO demo slowed to a quarter: filming, preview, refinement,
final training, looking round.

On an iPhone SE (3rd generation, A15, Safari) the final training ran 1,237
steps in 30.4 s, but ended with 309 gaussians and a blurred picture. The
training had started from the refined path's points alone, and grows by a
bounded factor (about 6 here), so few photos or plain surfaces leave it with
hundreds. Cutting advio-15 to its first keyframes gives the same kind of
result (how many photos the phone had was not shown). The final training now
also starts with coarse gaussians in the image cells (24 across) that show no
point, as the preview does. `examples/live.rs --preview 0 --keyframes N
--final 1200` (800 for all 128) at 180x320, every eighth keyframe held out:

| Keyframes | gaussians before | after | dB before | after |
| --- | ---: | ---: | ---: | ---: |
| 5 | 2,168 | 9,375 | 24.88 | 24.90 |
| 10 | 6,860 | 17,985 | 34.91 | 37.70 |
| 30 | 18,541 | 43,589 | 29.76 | 32.32 |
| 128 | 59,932 | 59,999 | 23.20 | 23.26 |

With 5 or 10 keyframes a single one is held out, so those differences are
noisy; with 5 the picture is visibly sharper but no more accurate from a new
viewpoint, which takes more photos. The page therefore asks once for at
least 20 before it finishes, starts over by itself when tracking is lost
before that, and shows the number of photos with the result.

Would larger images or a longer training look better? advio-15's first 30
keyframes (`--keyframes 30 --final STEPS --size SIZE`), 4 held out, all scored
at 360x640, the 480 px results enlarged to it. Sharpness is the variance of
the Laplacian relative to the photo's:

| Images | steps | PSNR | SSIM | sharpness |
| --- | ---: | ---: | ---: | ---: |
| 480 px | 600 | 29.38 | 0.937 | 0.40 |
| 480 px | 1,200 | 31.13 | 0.955 | 0.47 |
| 480 px | 2,400 | 32.28 | 0.963 | 0.50 |
| 640 px | 600 | 29.19 | 0.942 | 0.61 |
| 640 px | 1,200 | 30.81 | 0.956 | 0.74 |
| 640 px | 2,400 | 32.16 | 0.966 | 0.80 |

At equal steps 640 px keeps more fine texture (a printed wall) but is no
closer to the photo, and a step costs more; twice the steps give 1.2 to 1.8 dB.
Of 60,000 allowed gaussians these runs end with under 50,000. All 128
keyframes reach the limit: 120,000 give 24.69 dB instead of 24.50 there
(1,600 steps, 180x320). The defaults stay at 480 px and 30 s.

So the page offers **Train more**: the finished run goes on for as long again.
At 480 px (`--final 1200 --more N`) 1,200 steps give 31.41 dB, one more round
32.07 and two 32.43; a single run of 2,400 gives 32.75, of 3,600 32.95.

With many photos 30 s is too short: a phone (the browser says iPhone SE, 2nd
or 3rd generation, or an older one) did 658 steps on 89 photos of a room, 7 a
photo, and the picture was smeared. The same
number of keyframes of the page's demo (advio-02, from two places; tracked
natively, landmarks triangulated from its tracks), 480 px, 11 held out, one
run each:

| Steps | most gaussians | from frame 130 | from frame 900 |
| ---: | ---: | ---: | ---: |
| 650 | 60,000 | 26.07 | 23.18 |
| 1,300 | 60,000 | 27.12 | 23.86 |
| 1,780 | 60,000 | 27.36 | 24.22 |
| 2,600 | 60,000 | 28.15 | not run |
| 650 | 120,000 | 26.18 | not run |
| 1,300 | 120,000 | 27.43 | 23.95 |
| 2,600 | 120,000 | 28.10 | 24.76 |

Steps count, more gaussians hardly. A colour transform per photo
(`TrainConfig::appearance`) lowered the first to 25.50 dB at 650 steps. So the
page now aims at 20 steps a photo, in 30 to 90 s; at that phone's speed 89
photos take about 80 s.

These tables give the images as the lens took them, with an OPENCV camera
as the page has. A first version used images undistorted beforehand, whose
black borders were trained as if they were things: black streaks on the floor,
notches in the table's edge, and scores up to 9 dB lower. The page leaves
those pixels out. The path and preview comparisons above still use such
images, the same ones for each row. An iPhone SE (3rd
generation) also completed a run at 640 px and 60 s; its speed was not noted.
