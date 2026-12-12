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

## Limits

- No real rolling-shutter dataset has been run. The real-data evidence is
  the null test, plus a simulation on real geometry.
- The model runs after SfM and georeferencing, not inside them. A strong
  rolling shutter can also hurt the incremental SfM before this step
  runs.
- The shared model assumes that name order is capture order and that the
  speed and frame interval are constant. Strip ends use the one-sided
  spacing.
- The dense reduced system limits blocks to a few hundred images.
