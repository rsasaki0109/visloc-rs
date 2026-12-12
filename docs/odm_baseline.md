# OpenDroneMap baseline on the gravel-mine block

Status: one exploratory comparison on one dataset.

[OpenDroneMap](https://opendronemap.org) (ODM) is the open-source
photogrammetry suite closest to what the survey examples of this repository
do: OpenSfM, then OpenMVS dense matching, then PDAL ground filtering, then
DEM and orthophoto. This page runs ODM on the same block as the visloc-rs
survey notes, with the same 8 control points, and scores its outputs with
the same references.

The visloc-rs side is in these notes:
- [GCP georeferencing](gcp_georeferencing.md);
- [DSM and orthomosaic](orthomosaic_dsm.md);
- [ground classification and DTM](ground_dtm.md).

## Setup

The data:
- the Shahbazi et al. 2019 gravel mine: 158 images at 1/4 scale (1218 ×
  812), greyscale;
- 8 control points with their 93 marks, the rest of the 109 surveyed points
  used as check points;
- a terrestrial laser scan of one stockpile.

The ODM run:
- Version: `opendronemap/odm:latest` of 12 Dec 2026, OpenSfM, OpenMVS
  2.2.0. CPU only, 4 cores.
- Options: `--feature-quality ultra --pc-quality high --dsm --dtm
  --orthophoto-resolution 5.6 --dem-resolution 11.2`. These match the
  visloc-rs grids: 5.6 cm orthomosaic, 11.2 cm DEMs. Everything else was
  left at the defaults, including the DTM's SMRF slope of 0.15.
- Input (`scripts/odm/gravel_odm_prepare.py`): the same images with EXIF
  focal length and the onboard GNSS. The images are re-saved as 3-channel
  JPEG at quality 95, because OpenMVS 2.2 in this image crashes
  (segmentation fault) on the single-channel originals.
- `gcp_list.txt` holds the control points in EPSG:32187 with OpenSfM pixel
  coordinates (COLMAP − 0.5).

ODM writes UTM zone 19N (WGS 84). `scripts/odm/gravel_odm_eval.py` moves
the laser scan and check points into that frame with pyproj, which
reproduces ODM's own `gcp_list_utm.txt` to the millimetre. It then scores
ODM with the same methods as the visloc-rs evaluation scripts.

## Results

| | visloc-rs | ODM |
|---|---:|---:|
| Check points, triangulated from the final cameras: RMSE XY / Z / 3D (n = 101) | **0.50 / 1.25 / 1.35 cm** (`geo_gps_c8_ba`: `georeference` BA with the control points) | 1.58 / 1.51 / 2.19 cm |
| DSM vs laser scan (11.2 cm grid): NMAD / RMSE | 2.75 / 3.73 cm | **2.31 / 3.35 cm** |
| DSM at the check points − surveyed Z: NMAD / RMSE | 3.5 / 19.5 cm; **3.2 / 6.2 cm** with `--max-normal-tilt 60` | 3.3 / **5.2 cm** |
| DTM vs laser scan: NMAD / RMSE; share of cells > 0.5 m low | 2.7 / 3.9 cm; 0.03 % (`--slope 0.4`) · 3.0 / 31.9 cm; 6.2 % (default slope 0.15) | 2.4 / 8.6 cm; 0.68 % (default slope 0.15) |
| Dense matching time (4 CPU cores, depth maps at 609 px) | 68 min (`mvs`) | 56 min (OpenMVS) |
| Sparse reconstruction (4 CPU cores) | **4.8 min** with the speed flags below (16.2 min with the defaults) | 7.3 min (OpenSfM) |
| Whole run | not timed end to end | 73 min |

- **Geometry.** visloc-rs's cameras place the check points three times
  closer horizontally. Both rest on the same control points. ODM holds its
  control points to 0.2 mm in its own BA (`stats.json`), so the difference
  lies in the tie points and the lens model, not in how the GCPs are used.
- **Surface.** ODM's DSM is slightly closer to the scan: 2.3 cm NMAD
  against 2.75 cm. It is much more robust at the check points: its RMSE is
  5 cm where visloc-rs has 19.5 cm. The visloc-rs DSM's large errors sit
  on step edges and in the plant area (the same few points that
  [ground_dtm.md](ground_dtm.md) lists): MVS leaves points at
  intermediate heights across a step edge, and the cell median follows
  them. `ortho --max-normal-tilt 60` drops those near-vertical-normal
  points and brings the RMSE to 6.2 cm, close to ODM's
  ([orthomosaic_dsm.md](orthomosaic_dsm.md)).
- **DTM.** ODM's default pipeline keeps more of the stockpile than the
  visloc-rs `ground` example does at the same SMRF slope: 0.68 % of the
  cells more than 0.5 m low, against 6.2 %. Its gap interpolation differs.
  With `--slope 0.4`, visloc-rs's DTM is the closer of the two to the scan.
- **Time.** Dense matching takes the same order of time on this CPU.
  With its defaults the visloc-rs SfM takes 16.2 min against OpenSfM's
  7.3 min. With three opt-in levers (next section) it takes 4.8 min and
  the check points stay the same or better.

Not compared: orthomosaic planimetry (visloc-rs: 0.65 cm XY at the check
points, see [orthomosaic_dsm.md](orthomosaic_dsm.md)), and ODM with its own
GNSS-only georeferencing.

## Speeding up the sparse reconstruction

The default run spends its time in three stages (4 cores, 158 images):
SIFT about 0.8 min, matching 8.2 min (4 632 GPS-neighbour pairs; 97 % of
it is descriptor matching, not the geometric checks), and incremental
mapping about 7 min. In the 20-neighbour run, 5.6 of the 6.5 min of mapping
are the global BA that runs after every 5 registered images (31 solves, up
to 19 s each).

| Run | Pairs | Matching | Mapping | Total | Check points XY / Z / 3D |
|---|---:|---:|---:|---:|---:|
| Defaults (50 neighbours) | 4 632 | 8.2 min | ≈ 7 min | 16.2 min | 0.51 / 1.26 / 1.36 cm |
| `--spatial-max-neighbors 20` | 1 827 | 3.6 min | 6.5 min | 11.2 min | 0.52 / 0.95 / 1.09 cm |
| + `--periodic-ba-growth-ratio 1.5` | 1 827 | 3.3 min | 1.8 min | 6.1 min | 0.52 / 0.95 / 1.08 cm |
| + `--features simd-avx512` | 1 827 | 2.1 min | 1.8 min | **4.8 min** | 0.52 / 0.95 / 1.08 cm |
| OpenSfM (ODM) | 1 779 | | | 7.3 min | 1.58 / 1.51 / 2.19 cm |

Check points are scored after the same `georeference` BA with the 8
control points. Mapping is the `sfm-timing` total (`VISLOC_SFM_TIMING=1`).

- **Fewer pairs.** 20 GPS neighbours instead of 50 give about as many
  pairs as OpenSfM matched, and lose no accuracy here (Z even improves).
  It is an existing flag; the right count depends on the overlap.
- **Geometric BA schedule.** `--periodic-ba-growth-ratio R`
  (`IncrementalSfmConfig::periodic_ba_growth_ratio`, new, default off) also
  requires the model to have grown by `R` since the last periodic BA. With
  1.5 the growth runs 11 global solves instead of 31; 1.25 runs 15 (mapping
  2.6 min). The final BA and the check points are unchanged. The existing
  `--colmap-style` schedule (local BA after every image) is slower here
  (16.2 min of mapping) for the same check points.
- **AVX-512 VNNI matching.** The cross-checked SIFT matcher already used
  an exact integer kernel. `--features simd-avx512` (new crate
  `visloc-simd-kernels`, Rust ≥ 1.89) adds a run-time-dispatched AVX-512
  VNNI version of it, and both versions now work through the train
  descriptors in cache-sized blocks. The reconstruction is bit-identical
  with and without the feature (same `images.txt` and `points3D.txt`).
  On CPUs without VNNI the portable kernel runs.

These levers are opt-in; the defaults and their outputs are unchanged.
Timings are from one run each on a shared 4-core VM (Xeon, 2.1 GHz) and
vary by about 5 %.

## Commands

```bash
python3 scripts/odm/gravel_odm_prepare.py prep odm_project    # needs piexif, Pillow
docker run --rm -v $PWD/odm_project:/datasets/gravel opendronemap/odm:latest \
  --project-path /datasets gravel --feature-quality ultra --pc-quality high \
  --dsm --dtm --orthophoto-resolution 5.6 --dem-resolution 11.2 --max-concurrency 4
python3 scripts/odm/gravel_odm_eval.py odm_project prep tls/LaserScan.xyz  # numpy, Pillow, pyproj
```

The fast visloc-rs sparse run (then `georeference` as in
[gcp_georeferencing.md](gcp_georeferencing.md)):

```bash
cargo run --release --features image-io,simd-avx512 --example unordered_sfm_demo -- \
  --feature-extractor sift --images-dir prep/images --image-suffix .jpg \
  --width 1218 --height 812 --fx 1216.5643 --fy 1216.5643 --cx 609 --cy 406 \
  --pair-source spatial --spatial-max-neighbors 20 --sift-max-keypoints 8192 \
  --verification-mode full --min-matches 15 --min-pnp-inliers 10 \
  --gps-priors prep/gps_priors_wgs84_msl.txt --gps-priors-format wgs84 \
  --gps-prior-std 1 --gps-prior-std-vertical 2 \
  --periodic-ba-growth-ratio 1.5 --out-colmap out_fast/
```
