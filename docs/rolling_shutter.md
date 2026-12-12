# Rolling-shutter bundle adjustment

Status: experimental. Opt-in: the `rolling_shutter` example, run after
`georeference`. No other pipeline step uses it.

Most consumer drone cameras use a rolling shutter: the sensor is read out
row by row over 20–60 ms. A drone at 8–10 m/s moves 0.2–0.6 m during the
readout of one image. A global-shutter camera model cannot represent that,
so the error goes into the block geometry instead: heights and scale come
out wrong, by more than the GSD. Photogrammetry suites therefore model the
motion during readout.

## Model

`visloc_slam::rolling_shutter` gives each image a linear motion during
readout. An observation in row `v` of an image of height `h` was exposed
at `τ = (v − h/2) / h ∈ [−½, ½]`, when the camera had:

- centre `C + τ d`, with `d` the displacement over the whole readout
  (metres);
- rotation `Exp(τ ω) R`, with `ω` the rotation over the readout, in the
  camera frame.

The observed row stands in for the exposure time, the usual first-order
approximation.

`adjust` solves for the poses, the tie points, optionally the intrinsics,
and the motion:
- **Per image:** `d` and `ω` free for every image (6 extra parameters per
  image, weak zero-mean priors).
- **Shared (default in the example):** `d_i = k u_i`. Here `u_i` is the
  image's spacing to its neighbours along the strip, in capture (name)
  order, and `k` is a single number for the block: the readout time over
  the frame interval. No rotation during readout. This is right for a
  constant speed and frame interval, and it has 1 parameter where the
  per-image model has 6 per image.

The solver details:
- Levenberg–Marquardt, with the points eliminated by a Schur complement.
- A dense reduced camera system of 12 N + k unknowns (about 5 s per
  iteration for 158 images on 4 cores).
- A Huber loss on the reprojection error.
- Control points held at their survey, as in `georeference`; check points
  triangulated afterwards with the same model.
- With the motion held at zero, the same solver is the global-shutter
  baseline.

## Results

### Synthetic block (unit tests)

The block (`cargo test -p visloc-slam rolling_shutter`):
- 4 serpentine strips × 10 images at 60 m, flown at 8 m/s with a 40 ms
  readout (0.32 m displacement per image, reversing each strip), plus a
  small rotation during readout;
- 9 control points, 0.3 px of noise.

| BA model | Check RMSE (3D) | Reprojection RMS |
|---|---:|---:|
| Global shutter | 13.9 cm | 0.36 px |
| Rolling shutter, per image | 1.7 cm | 0.11 px (noise 0.12) |
| Rolling shutter, shared (no rotation in the data) | < 2 cm, `k` to 3 % | |

A global-shutter BA absorbs most of the row-dependent shift into each
image's yaw. The reprojection error looks almost normal, but the block is
bent. Displacement and rotation during readout are nearly interchangeable
over flat ground, so the tests check the image motion during readout, not
`d` itself.

### Gravel-mine block: a global-shutter camera (null test)

The block's camera is a CCD (Allied Vision Prosilica GE4900C): there is no
rolling shutter to find. This checks that the model does no harm.
`geo_gps_c8_ba` (8 control points, 101 check points):

| BA model | Check RMSE XY / Z / 3D | Estimate |
|---|---:|---|
| Global shutter | 0.50 / 1.25 / 1.35 cm | |
| Rolling shutter, shared | 0.54 / 1.20 / 1.31 cm | `k` = 0.0002 (2 mm displacement) |
| Rolling shutter, per image | 2.59 / 4.14 / 4.89 cm | mean \|d\| 7.9 cm, \|ω\| 0.04° |

- **Shared model.** It finds no motion and leaves the check points as
  they were.
- **Per-image model (negative result).** It overfits. The reprojection
  error is the same (0.314 px), but the extra 948 parameters drift into
  weakly determined directions and cost 3.5 cm at the check points. Use
  it only when the speed or the frame interval varies, and expect to need
  tighter priors (`--displacement-sigma`, `--rotation-sigma`).

### Gravel-mine block with a simulated rolling shutter

`--simulate-readout 0.3` treats the solved model as the truth and gives
each image a displacement along its spacing vector, with a median of
0.3 m: a constant readout time of 3 % of the frame interval. It then
regenerates every tie and GCP observation at the moment its row was read,
with 0.3 px Gaussian noise. Both solvers start from the static poses.

| BA model | Check RMSE XY / Z / 3D | Reprojection RMS | Estimate |
|---|---:|---:|---|
| Global shutter | 19.0 / 40.3 / 44.6 cm | 0.461 px | |
| Rolling shutter, shared | 0.96 / 2.28 / 2.48 cm | 0.342 px | `k` = 0.03017 (true 0.03009) |
| Rolling shutter, per image | 2.65 / 5.15 / 5.79 cm | 0.342 px | mean \|d\| 0.299 m |

- A 0.3 m readout displacement, about 5 GSD, costs a global-shutter BA
  45 cm at the check points, most of it in height. This happens even
  though 8 control points are held fixed.
- The shared model recovers `k` to 0.3 % and brings the check points back
  to 2.5 cm (static block: 1.35 cm).
- The per-image model also fixes most of the error, but it ends at more
  than twice the shared model's check-point error.

Commands (in the data directory):

```bash
rolling_shutter --sparse geo_gps_c8_ba --gcps prep/gcps_c8.txt \
  --marks prep/gcp_marks.txt --out rs_null                       # null test
rolling_shutter --sparse geo_gps_c8_ba --gcps prep/gcps_c8.txt \
  --marks prep/gcp_marks.txt --simulate-readout 0.3 --out rs_sim  # simulation
```

(`rolling_shutter` is `cargo run --release --example rolling_shutter --`;
add `--motion per-image` for the per-image model.)

### Real rolling-shutter block: DJI Phantom 3 (`sheffield_cross`)

The `sheffield_cross` set of the OpenDroneMap test data has 172 images
from a DJI Phantom 3 (FC300S, a rolling-shutter CMOS camera), flown
56 m above the ground in a cross pattern. The images were taken every
6 s, 8.1 m apart (median), so the drone averaged 1.35 m/s. They were
run here at half size, 2000 × 1500 px (GSD 5.3 cm).
`unordered_sfm_demo` (EXIF GNSS priors, refined intrinsics and
distortion) registers all 172 images in 40 min on 4 cores, at 0.55 px.
The 5 control points have no real heights (every Z is 3 m), so they
cannot score a 3D check. The gauge comes instead from the EXIF positions
(`--camera-priors`, 1 m horizontal and 2 m vertical σ). The SfM model's
height sits 12.2 m below the PIL-read EXIF altitude, a constant offset
that was removed from the priors.

| BA model | Reprojection RMS | Estimate |
|---|---:|---|
| Global shutter | 0.741 px | |
| Rolling shutter, shared | 0.741 px | `k` = 0.00031: mean \|d\| 2 mm |
| Rolling shutter, per image | 0.717 px | median \|d\| 0.31 m, 54 % of it vertical |
| Sensitivity: simulated 5 cm readout, GS | 0.613 px | |
| Sensitivity: simulated 5 cm readout, shared | 0.598 px | `k` = 0.00620 (true 0.00615), mean \|d\| 4.8 cm |

- **No rolling-shutter motion is detectable in this block.** The shared
  model's `k` of 0.0003 means 2–3 mm of motion during the readout, far
  below the 5.3 cm GSD, and the reprojection error does not move.
- The same pipeline on the same geometry recovers a simulated 5 cm
  readout displacement (1 GSD) to within 1 % of `k`. So a displacement of
  that size would have been found. The likely reason it is absent: the
  drone slows down or hovers for each shot of this 6-s-interval survey.
  This could not be checked against a flight log.
- **The per-image model overfits again (negative result).** It finds
  0.31 m per image, mostly vertical. A drone flying level at 1.35 m/s
  cannot move that far in one readout, and the shared model sees nothing.
  The 0.024 px it gains is absorbed model error, as on the gravel block.

Commands (in the data directory; `scripts/rolling_shutter/exif_enu_priors.py IMAGES sfm/enu_origin.txt OUT` writes `NAME X Y Z`
from EXIF in the frame of `sfm/enu_origin.txt`):

```bash
unordered_sfm_demo --feature-extractor sift --images-dir images \
  --image-suffix .JPG --width 2000 --height 1500 --fx 1170 --fy 1170 \
  --cx 1000 --cy 750 --pair-source spatial --sift-max-keypoints 8192 \
  --verification-mode full --min-matches 15 --min-pnp-inliers 10 \
  --gps-priors-from-exif --gps-prior-std 3 --gps-prior-std-vertical 5 \
  --refine-intrinsics --refine-distortion --out-colmap sfm/
rolling_shutter --sparse sfm --camera-priors priors_model.txt \
  --camera-prior-std 1 2 --out rs_both
rolling_shutter --sparse sfm --camera-priors priors_model.txt \
  --camera-prior-std 1 2 --simulate-readout 0.05 --noise 0.5 --out rs_sim5
```

## Limits

- One real rolling-shutter block has been run (Phantom 3, slow survey).
  It showed no measurable readout motion, so the correction itself is
  shown only on simulations on real geometry. A fast flight
  (≥ 5 m/s, no stop for each shot) with 3D check points is still to do.
- The model runs after SfM and georeferencing, not inside them. A strong
  rolling shutter can also hurt the incremental SfM before this step
  runs.
- The shared model assumes that name order is capture order and that the
  speed and frame interval are constant. Strip ends use the one-sided
  spacing.
- The dense reduced system limits blocks to a few hundred images.
