# Point clouds (LAS / LAZ) and the quality report

The last two deliverables of a drone survey, after the
[georeferenced model](gcp_georeferencing.md), its [CRS](crs.md) and the
[DSM and orthomosaic](orthomosaic_dsm.md): the point cloud in the format
survey software exchanges, and a report that says whether the job can be
trusted.

Status: **experimental**. LAZ needs the opt-in `laz` feature of
`visloc-mvs` (the pure-Rust `laz` crate, Apache-2.0); everything else has
no new dependency.

## LAS / LAZ

`visloc_mvs::las::write_las` (the `las` example is its CLI) writes LAS 1.2,
point data record format 2: position as 32-bit integers at 1 mm
(`--scale`), with an offset chosen from the data, and RGB colour. With an
EPSG code the file carries the GeoTIFF key directory VLR
(`LASF_Projection` / 34735) that LAS 1.2 readers take the CRS from. Every
point is a single return, classification 0 (never classified). A `.laz`
output is the same file compressed with LASzip.

```bash
# dense points of the mvs example; CRS and offset from the model's crs.txt
cargo run --release -p visloc-mvs --features laz --example las -- \
  --sparse georef/ --points dense/fused.ply --out cloud.laz
# the sparse points, with their colours
cargo run --release -p visloc-mvs --example las -- --sparse georef/ --out sparse.las
```

Checked on the gravel-mine block's dense cloud (8,977,971 points, NAD83 /
MTM zone 7): read back with laspy through both its LAZ back ends, LASzip
(the C++ reference) and lazrs, every point is within 0.5 mm of the PLY plus
the offset (the 1 mm grid), every colour is exact, and pyproj reads the CRS
as EPSG:32187. The LAZ is 37.7 MB against 233 MB of LAS (8.9 s and 0.9 s to
write).

Limits: LAS 1.2 only (no 1.4 WKT CRS, no extended point formats), no
classification (ground / vegetation), at most 2³² − 1 points.

## Quality report

The `quality_report` example writes `report.html` (with `overlap.png`,
`dsm.png`, `ortho.png`) and `report.json` for a COLMAP text model, in the
spirit of a photogrammetry suite's processing report:

- **Quality check**, one traffic light each, on the thresholds a
  photogrammetry suite uses: median keypoints per image (≥ 10,000 good,
  ≥ 1,000 fair), share of images calibrated in one block (≥ 95 %, ≥ 60 %),
  largest focal-length change from the initial value (≤ 5 %, ≤ 20 %),
  median matches per image (≥ 1,000, ≥ 100), and the check-point (else
  control-point) RMSE against the GSD (≤ 1 GSD, ≤ 2 GSD).
- **Summary**: images, points, observations and track length,
  reprojection error (every observation reprojected through its camera,
  distortion included), GSD (camera height above the ground at its nadir
  over the focal length), area seen by two or more images, CRS.
- **Overlap**: the number of images whose frame contains each patch of
  ground (on the sparse points' surface; occlusion not considered), with
  the camera positions.
- **Camera calibration**: every parameter, and with `--initial-cameras`
  its starting value and change (matched by name, so a pinhole start
  compares with an OpenCV result).
- **Bundle block**: keypoints and matches per image, the images with the
  largest reprojection error.
- **Georeferencing**: control and check RMSE and every point, from the
  `gcp_residuals.csv` that `georeference` leaves in the model; with
  `--camera-priors`, solved minus given camera positions (e.g. RTK).
- **DSM and orthomosaic**: size, coverage, height range, and previews
  (hillshaded DSM) from `--ortho`.

```bash
cargo run --release -p visloc-mvs --example quality_report -- \
  --sparse georef/ --out report/ --ortho ortho/ --images images/ \
  --initial-cameras sfm/cameras.txt --camera-priors rtk.txt --title "Site A"
```

### On the gravel-mine block

The block georeferenced with 8 GCPs and self-calibration (`georeference
--crs mtm:7 --heights ellipsoidal --refine-distortion`), with the dense
DSM / orthomosaic and the onboard GNSS as given camera positions; 3 s to
write. Every figure agrees with the tool that produced it:

| Report | Value | Cross-check |
|---|---|---|
| Images calibrated | 158 of 158 | SfM log: 158 / 158 registered |
| Reprojection error | mean 0.201 px, RMS 0.314 px | SfM log of the input model (before GCP adjustment): mean 0.201 px |
| GSD | 5.47 cm | `ortho`'s median GSD: 5.4–5.6 cm |
| Check points (101) | RMSE 0.33 / 0.43 / 0.96 cm (X / Y / Z), 1.10 cm 3D | `georeference`: 0.54 cm XY, 0.96 cm Z, 1.10 cm 3D |
| Solved − onboard GNSS | 3.43 m 3D | GNSS vs reference positions: 3.44 m |
| Focal length change | +0.03 % from the initial value | `cameras.txt` before and after |
| Quality check | Images fair (8,523 keypoints: images at 1/4 resolution, 8,192-keypoint cap); the rest good | – |

86 % of the covered ground is seen by five images or more; the low-overlap
fringe is the block's edge. A GNSS-only model of the same block (`geo_export`,
no GCPs) gets a fair (yellow) georeferencing light: "EPSG:32187 without
ground control points".

Limits: overlap ignores occlusion; the keypoint count is the model's
(`images.txt`), which may hold only the keypoints a mapper kept; the GSD
uses the sparse surface; one camera model per camera ID.
