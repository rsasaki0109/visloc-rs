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

Measurements pending (in progress).
