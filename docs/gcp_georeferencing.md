# Ground control points (GCPs)

Survey-grade georeferencing of a finished SfM model: surveyed points
marked in the images move the model into the survey's frame, and held-out
check points measure how accurate it is there. This is the indirect
georeferencing step of photogrammetry suites for drone mapping, the step
that GPS priors alone cannot do ([GPS priors](gps_prior_sfm.md) leave a
receiver's constant bias in the model).

Status: **experimental**. The georeferencing works on any COLMAP text
model, from this repository's mappers or from COLMAP.

## How it works

`visloc_slam::georef::georeference` (the `georeference` example is its CLI):

1. **Triangulate** every GCP from its marks with the model's poses: linear
   N-view triangulation around the first camera, then Gauss-Newton on the
   reprojection error. A mark more than `--max-mark-error-px` (4 px) off
   the others is dropped, worst first, and the point retriangulated.
2. **Align** the model to the control points with a robust similarity:
   the deterministic RANSAC + inlier refit that also aligns GPS priors
   (`estimate_robust_similarity`). A control point farther than
   `--alignment-max-error` (1 m) from its survey after the fit is reported
   and left out. This removes the model's frame, scale and GPS bias.
3. **Bundle-adjust**: every pose and tie point free, the inlier control
   points added as landmarks **held at their surveyed coordinates**, with
   their marks as ordinary reprojection observations (Huber, 3 px). The
   control points fix the gauge, so no pose is held and they can also
   straighten a bent model, which no similarity can.
   `--refine-intrinsics` / `--refine-distortion` self-calibrate the camera
   in the same solve; `--camera-priors` adds RTK / PPK camera centres.

Check points never enter steps 2 and 3. They are triangulated from the
final poses and compared with their survey.

Deviations and limits:

- Control points are **hard constraints**: their survey (millimetres with
  RTK or a total station) is taken as exact. A soft prior with each point's
  σ is not implemented.
- One shared camera; COLMAP **text** models (`colmap model_converter
  --output_type TXT` converts a binary one).
- Coordinates must be metric Cartesian: a projected CRS (UTM, a national
  grid) or a local frame. Geodetic coordinates and geoid heights are not
  converted.
- Everything runs around the control points' centroid, so projected
  coordinates (10⁶ m) do not cost precision.

## Inputs

GCP file, one surveyed point per line, `#` comments, whitespace or commas:

```text
# ID   X            Y             Z        [STD_H STD_V] [control|check]
gcp1   193153.307   5025156.675   299.630  0.01  0.02    control
gcp2   193126.758   5025163.661   304.067                check
```

The kind defaults to `control`. `--control ID,ID,...` on the command line
overrides the file (the listed points control, the rest check);
`--check ID,...` turns points into check points.

Mark file, one image observation per line:

```text
# IMAGE        GCP_ID  U         V
img_036.jpg    gcp1    754.221   135.824
```

`U V` are pixels in the image as the model's camera sees it (undistorted
for a pinhole camera), COLMAP's convention (the image's top-left corner is
`(0, 0)`). `IMAGE` matches an image's name, a path ending in it, or its
stem.

## Use

```bash
cargo run --release --example georeference -- \
  --sparse sparse/ --gcps gcps.txt --marks gcp_marks.txt --out georef/
```

`georef/` holds the georeferenced model (the input's files with poses,
points and, when refined, the camera rewritten; names, colours and tracks
kept), `gcp_report.md` (RMSE per axis, horizontal and 3D for check and
control points, and a table per point) and `gcp_residuals.csv`.

## Measured: gravel-mine UAV block

The open-pit gravel-mine set of Shahbazi et al. (*Data in Brief* 25,
2019, CC BY 4.0), also used for [GPS priors](gps_prior_sfm.md#measured-real-onboard-gnss-gravel-mine-uav):
158 nadir images from about 70 m, processed at 1/4 resolution
(1218×812, a ground pixel of about 6 cm). The supplement has **109
surveyed points** (RTK and a total station, 2–5 mm) and their **1,461
marks** in the images.

- `scripts/gps_prior/gravel_gcp_prepare.py` maps the marks through the
  dataset's lens model into the undistorted images. Projected through the
  dataset's reference orientations, they land 0.08 px (median) from the
  surveyed points.
- The control points are chosen by farthest-point sampling in plan over
  the points seen in at least three images, so they spread over the block
  the way a survey crew places them (`gcps_c3/5/8/12.txt`). Every other
  point is a check point.
- Errors are check-point RMSE against the survey. "Cameras" is the
  camera-centre RMSE against the dataset's reference orientations
  (bundle-adjusted on all 109 points).

**From a GPS-prior model** (onboard GNSS at σ 1 / 2 m, as in the GPS
notes). Before the GCPs, its cameras are 2.98 m off: the receiver's
constant bias.

| Control points | Step | Check XY | Check Z | Check 3D | Cameras |
|---:|---|---:|---:|---:|---:|
| 3 | similarity | 0.006 | 0.023 | 0.024 | 0.031 |
| 3 | + BA | 0.005 | 0.030 | 0.030 | 0.030 |
| 5 | similarity | 0.006 | 0.016 | 0.018 | 0.030 |
| 5 | + BA | 0.005 | 0.014 | 0.015 | 0.029 |
| 8 | similarity | 0.005 | 0.016 | 0.017 | 0.029 |
| 8 | + BA | 0.005 | 0.013 | 0.014 | 0.028 |
| 8 | + BA, self-calibration | 0.005 | **0.010** | **0.011** | 0.028 |
| 12 | + BA, self-calibration | 0.005 | 0.010 | 0.011 | 0.026 |

**From a model without any GPS** (VLAD pairs, an arbitrary frame and
scale):

| Control points | Step | Check XY | Check Z | Check 3D | Cameras |
|---:|---|---:|---:|---:|---:|
| 3 | similarity | 0.018 | 0.068 | 0.070 | 0.115 |
| 3 | + BA | 0.005 | 0.027 | 0.028 | 0.029 |
| 5 | similarity | 0.013 | 0.035 | 0.038 | 0.110 |
| 5 | + BA | 0.005 | 0.014 | 0.014 | 0.028 |
| 8 | similarity | 0.013 | 0.037 | 0.040 | 0.108 |
| 8 | + BA | 0.005 | 0.012 | 0.013 | 0.027 |
| 8 | + BA, self-calibration | 0.005 | **0.009** | **0.011** | 0.027 |
| 12 | + BA, self-calibration | 0.005 | 0.011 | 0.011 | 0.026 |

Metres throughout. "Self-calibration" is `--refine-distortion` (focal,
principal point, k1, k2).

- **GCPs remove the GNSS bias:** the cameras go from 2.98 m to 3 cm
  absolute, the check points to 1–3 cm.
- **Horizontal error is about 5 mm** (a tenth of a pixel) with any number
  of control points. The height is the hard axis, as in any nadir block.
- **Without GPS the BA is what makes it work.** A model without priors is
  bent (the GPS notes measure 0.47 m of bending), which no similarity can
  undo: 3.8–7.0 cm on the check points, 11 cm on the cameras. Holding the
  control points in the BA straightens it to 1.1–2.9 cm, the same as with
  GPS. With a GPS-prior model the similarity is already within 2.4 cm and
  the BA adds little.
- **Three control points are not enough for the height.** With three, the
  BA can tilt the block about them (Z 2.7–3.0 cm); from five on, Z is
  0.9–1.5 cm.
- **Self-calibration helps the height** with eight or more control
  points (Z 1.2–1.3 → 0.9–1.1 cm). With three or five it makes Z
  slightly worse (by 1–2 mm): too few points to pin the lens.
- The images were undistorted with the dataset's own calibration, so the
  lens starts out nearly right. That is kinder than a real job, where the
  self-calibration has more to do.

Reproduce (needs numpy and Pillow; `mmc2.zip` from the article's
supplement and `Part3-RawImages.zip` from its Google Drive link):

```bash
python3 scripts/gps_prior/gravel_prepare.py supp/ Part3-RawImages.zip gravel/ 4
python3 scripts/gps_prior/gravel_gcp_prepare.py supp/ gravel/ 4
# a model, with GPS priors as in docs/gps_prior_sfm.md or without:
cargo run --release --features image-io --example unordered_sfm_demo -- \
  --feature-extractor sift --images-dir gravel/images --image-suffix .jpg \
  --width 1218 --height 812 --fx 1216.5643 --fy 1216.5643 --cx 609 --cy 406 \
  --sift-max-keypoints 8192 --verification-mode full \
  --min-matches 15 --min-pnp-inliers 10 --out-colmap out_nogps/
cargo run --release --example georeference -- \
  --sparse out_nogps --gcps gravel/gcps_c8.txt --marks gravel/gcp_marks.txt \
  --refine-distortion --out georef_c8/
python3 scripts/gps_prior/eval_metric.py gravel/truth.csv georef_c8
```
