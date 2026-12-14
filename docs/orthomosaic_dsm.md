# DSM and orthomosaic

The two raster deliverables of drone mapping, as GeoTIFFs any GIS reads:
a **digital surface model** (one height per cell) and a **true
orthomosaic** (the images draped over that surface and seen from straight
above). They come from a georeferenced model, typically one moved into a
survey's frame with [ground control points](gcp_georeferencing.md), and
its dense point cloud from [`visloc-mvs`](mvs.md).

Status: **experimental**. CPU only; no extra dependency (the GeoTIFF
writer is built in).

## How it works

`visloc_mvs::ortho` (the `ortho` example is its CLI):

1. **DSM.** The points are gridded at `--dsm-gsd` (default twice the
   images' ground sampling distance): each cell takes the median height
   of its points (`--statistic max` for the classic top surface). Cells
   more than `--spike` (default 10 cells' size) from their 5×5
   neighbourhood's median are dropped. Gaps up to `--max-gap` (5 m) from
   data are interpolated by pull-push (averaging down a pyramid, then
   filling each level's holes from the coarser one); farther cells stay
   no-data.
2. **Orthomosaic.** The DSM is resampled to `--gsd` (default the images'
   GSD) and the images are draped over it one at a time. Each image only
   touches the cells its border rays can reach. A cell is kept where the
   image sees it: the DSM is rendered into the image as a z-buffer, its
   steps drawn as walls, and a cell farther than the z-buffer is hidden
   (a "true ortho": no leaning walls or ghosting behind stockpiles).
   Visible images are blended with weight `(1 − r²)^4`, `r` the
   normalised distance from the principal point (`--power`), or the single
   most central image with `--blend best`.
3. **GeoTIFF.** `dsm.tif` is one `float32` band with `NaN` no-data;
   `ortho.tif` is 8-bit grey or RGB with an alpha band. Both carry the
   pixel scale, the tie point and, with `--epsg`, the projected CRS.

Limits:

- The world frame must be metric with `+Z` up (a projected CRS or local
  ENU). The cameras must be pinhole: undistort first.
- Dense points are `float32`, so keep the model near the origin and give
  the shift to `--offset`; it is added to every coordinate written.
- Uncompressed classic TIFF (4 GiB at most), not a cloud-optimised
  GeoTIFF; no overviews.

## Use

```bash
# dense points of the georeferenced (pinhole) model
cargo run --release -p visloc-mvs --example mvs -- \
  --sparse georef/ --images images/ --out dense/
cargo run --release -p visloc-mvs --example ortho -- \
  --sparse georef/ --images images/ --points dense/fused.ply --out ortho/ \
  --epsg 32187 --offset 193000,5025000,0
```

Without `--points` the sparse points are used: a coarser DSM, but often
an orthomosaic already good enough to check a flight.

## Measured: gravel-mine UAV block

The gravel-mine block of the [GCP notes](gcp_georeferencing.md) (158
images at 1/4 scale, 1218×812), georeferenced with 8 control points
(bundle adjustment, no self-calibration), coordinates in NAD83 / MTM
zone 7 with ellipsoidal heights. The set comes with a terrestrial laser
scan (8.3 M points) and 101 check points; the scan is compared cell by
cell with the DSM (median of the scan points in a cell, cells with at
least three), and each check point's marks are cast onto the DSM to see
where the orthomosaic puts it.

| Points | DSM | DSM − laser scan: median / NMAD / RMSE | DSM at check points: RMSE (n) | Ortho position of check points: XY RMSE / max | Time |
|---|---|---|---|---|---|
| Sparse (SfM tracks) | 0.107 m, 92 % with data | −1.1 / 3.9 / 7.1 cm | 5.2 cm (101) | 0.75 / 3.6 cm (101) | 68 s |
| Dense (`mvs`, 609 px, 1 scale) | 0.112 m, 94 % with data | −1.0 / **2.8** / **3.7** cm | 14.5 cm (101); 5.8 cm (100) | 8.1 / 81 cm (101); **0.65** / 2.5 cm (100) | 32 s (+ 68 min MVS) |
| Dense, `--max-normal-tilt 60` | 0.112 m, 94 % with data | −1.0 / 2.8 / 3.7 cm | **6.4 cm** (101) | 6.5 / 65 cm (101) | 42 s |
| Dense, `--close-cliffs 3,1.0` | 0.112 m, 94 % with data | −1.0 / 2.8 / 3.7 cm | **6.0 cm** (101) | **0.69 / 2.5 cm** (101) | 36 s |

- The dense surface halves the scatter against the laser scan; the
  sparse one is already within a few centimetres on open ground and is
  produced in about a minute.
- One check point (`gcp99947`) sits on the crest of a ~3 m step. The
  half-resolution MVS (about 11 cm per pixel) puts the edge a few tens of
  centimetres off, so the DSM there is 1.34 m low and the point's rays
  land 0.8 m away. It is not spike removal (`--spike 100` gives the
  same). Without it, the dense DSM and orthomosaic are on a par with or
  better than the sparse ones. Full-resolution MVS may resolve such
  edges, but on this CPU it was too slow to finish here: a run at
  1218 px with two scales spent 23 min on its coarse photometric pass
  alone and was stopped.
- `--max-normal-tilt 60` drops the 1.2 % of dense points whose normal is
  tilted more than 60° from vertical before gridding. At a step, MVS
  leaves a ramp of points between the two levels ("edge bleed"), and the
  cell median slides down it. Without them, gcp99947 is 0.43 m low
  instead of 1.86 m (nearest cell), and the DSM's RMSE at the check
  points drops from 14.5 to 6.4 cm; the scan comparison does not change.
  The stockpile's 35° faces stay. 45° gives the same heights and a
  slightly better orthomosaic (5.2 cm XY RMSE). Opt-in, because the
  points it drops are real on vertical structures.
- The orthomosaic's planimetric error is below the GSD (5.4–5.6 cm) and
  close to the georeferencing's own 0.5 cm check-point RMSE.
- `--close-cliffs 3,1.0` raises every DSM cell more than 1 m below the
  highest cell within 3 cells to that height (a DSM is the top surface).
  gcp99947's crest is then right, and so is the orthomosaic there: the
  check points' worst position error falls from 81 to 2.5 cm. The scan
  comparison does not change. Opt-in; `run_survey.sh` uses it
  ([odm_baseline.md](odm_baseline.md#cliff-tops)).
- `--hole-points PLY` measures the cells the `--points` cloud leaves
  empty from a second cloud, before gaps are interpolated. With the
  looser fusion `mvs --loose-fusion` writes, the full-resolution gravel
  DSM reaches a boulder under one check point, and the check points'
  RMSE drops from 5.2 to 3.9 cm
  ([odm_baseline.md](odm_baseline.md#holes-on-small-raised-objects)).
- `--blend best` is visibly sharper than the default weighted blend on
  the sparse DSM, where small height errors misalign overlapping images;
  on the dense DSM the two are hard to tell apart. Weighted stays the
  default for its smoother seams.
- 7 % of the dense DSM's cells (on steep faces) are seen occluded by
  every image and filled from the most central one.
- `EPSG:32187` (NAD83 / MTM zone 7) was given for the GIS; the
  `--epsg` code is only written, not checked against the data.

Commands (in the data directory; the evaluation script needs Pillow and NumPy):

```bash
mvs --sparse geo_gps_c8_ba --images prep/images --out mvs_c8 \
  --max-image-size 609 --scales 1 --geom-passes 1 --sources 8
ortho --sparse geo_gps_c8_ba --images prep/images --points mvs_c8/fused.ply \
  --out ortho_dense --offset 193000,5025000,0 --epsg 32187
python3 scripts/gps_prior/gravel_dsm_eval.py ortho_dense geo_gps_c8_ba \
  prep/gcps_c8.txt prep/gcp_marks.txt tls/LaserScan.xyz
```
