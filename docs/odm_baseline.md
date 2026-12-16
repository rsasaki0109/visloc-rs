# OpenDroneMap baseline on the gravel-mine block

Status: exploratory comparisons on two datasets: the gravel mine below, and
an RTK block ([second block](#second-block-helenenschacht-rtk-only)).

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
| DSM vs laser scan (11.2 cm grid): NMAD / RMSE | 2.75 / 3.73 cm; **2.14 / 2.79 cm** with the full-resolution dense run below | 2.31 / 3.35 cm |
| DSM at the check points − surveyed Z: NMAD / RMSE | 3.5 / 19.5 cm; 3.2 / 6.2 cm with `--max-normal-tilt 60`; full-resolution run: **2.6** / 24.6 cm (5.0 cm without gcp99947); end-to-end run with holes measured from a looser fusion and cliff tops closed: **2.4 / 3.9 cm** bilinear, **3.0 / 4.5 cm** nearest cell | 3.2 / 4.7 cm bilinear, 3.3 / 5.2 cm nearest cell |
| DTM vs laser scan: NMAD / RMSE; share of cells > 0.5 m low | 2.7 / 3.9 cm; 0.03 % (`--slope 0.4`) · 3.0 / 31.9 cm; 6.2 % (default slope 0.15); **2.0 / 2.9 cm; 0.02 %** from the full-resolution cloud with `--min-quantile 0.05` (end-to-end run below) | 2.4 / 8.6 cm; 0.68 % (default slope 0.15) |
| Dense matching time (4 CPU cores) | 68 min (`mvs`, 609 px); 46 min at 1218 px with the lighter schedule below; 39.9 min (dense and mesh stage) with the faster cost evaluation; **15.8 min** with AVX-512 PatchMatch ([rematch](#rematch-latest-build-each-block-on-one-host-16-dec-2026)) | 56 min (OpenMVS, 609 px); 55.2 min in the rematch |
| Sparse reconstruction (4 CPU cores) | **4.8 min** with the speed flags below (16.2 min with the defaults) | 7.3 min (OpenSfM) |
| Texturing ODM's own mesh (394,558 triangles), 4 CPU cores | **9.0 s** (`texture_mesh`); seam step **1.40**, per-edge 3.30 grey levels | 42.0 s (`texrecon`); 1.54, **3.26** |
| Whole run, photos to DSM, orthomosaic, DTM, textured mesh, LAZ and report (4 CPU cores) | 47.1 min with the faster cost evaluation (62.2 min before; `scripts/survey/run_survey.sh`, below); **21.6 min** in the [rematch](#rematch-latest-build-each-block-on-one-host-16-dec-2026) | 73.5 min; 71.9 min in the rematch |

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
- **Full-resolution dense run.** Depth maps at the full 1218 px with
  one photometric pass instead of three take 46 min, against OpenMVS's
  56 min, and fit the laser scan better than ODM (next section). One
  check points still favour ODM in RMSE (4.7 against 5.0 cm without the
  one step-edge crest point that this run misses by 2.4 m).
- **Time.** Dense matching takes the same order of time on this CPU.
  With its defaults the visloc-rs SfM takes 16.2 min against OpenSfM's
  7.3 min. With three opt-in levers (next section) it takes 4.8 min and
  the check points stay the same or better.

Not compared: orthomosaic planimetry (visloc-rs: 0.65 cm XY at the check
points, see [orthomosaic_dsm.md](orthomosaic_dsm.md)), and ODM with its own
GNSS-only georeferencing.

## Rematch: latest build, each block on one host (16 Dec 2026)

Both blocks again with `run_survey.sh` at commit `eb5157e` (the faster
matcher and AVX-512 PatchMatch) and ODM (`opendronemap/odm:latest`,
image `sha256:c0d9a0c5…`), one after the other on one host, with
nothing else running. ODM's time is the sum of its `benchmark.txt`
stages. The host rebooted between the blocks, so compare within a
block, not across them.

| Helenenschacht (15 Dec) | visloc-rs | ODM |
|---|---:|---:|
| Whole run | **746.1 s (12.4 min)** | 2164.8 s (36.1 min) |
| SfM (ODM: OpenSfM, undistortion included) | 303.5 s (+ undistort 7.4) | **301.8 s** |
| Dense (ODM: OpenMVS) | **353.6 s** | 1354.3 s |
| Check points: RMSE XY / Z | **12.5 / 20.1 cm** | 14.7 / 100.2 cm |
| DSM at the points: RMSE (mean, std) | **20.4 cm** (+19.5, **5.91**) | 90.3 cm (−90.1, 5.93) |
| DTM at the points: RMSE (mean, std) | **21.3 cm** (+20.0, 7.1) | 94.3 cm (−94.2, **5.7**) |

| Gravel block (16 Dec) | visloc-rs | ODM |
|---|---:|---:|
| Whole run | **1293.8 s (21.6 min)** | 4314.8 s (71.9 min) |
| SfM (visloc-rs: then `georeference`, 30.3 s) | **243.5 s** | 388.1 s |
| Dense (ODM: OpenMVS) | **947.8 s** | 3312.2 s |
| Check points: RMSE XY / Z (n = 101) | **0.49 / 1.23 cm** | 1.58 / 1.42 cm |
| DSM vs laser scan: NMAD / RMSE | **2.15 / 2.81 cm** | 2.33 / 3.37 cm |
| DSM at the check points: NMAD / RMSE | **2.4 / 3.9 cm** | 3.4 / 4.9 cm |
| DTM vs laser scan: NMAD / RMSE | **2.0 / 2.9 cm** | 2.4 / 7.3 cm |

- visloc-rs's outputs (model, clouds, DSM, orthomosaic, DTM) are
  byte-identical to the earlier runs on each block (`helen_v6`,
  `survey_v4`). Only the times changed.
- ODM's own numbers moved a little from its earlier runs (Helenenschacht
  check-point Z 99.7 → 100.2 cm; gravel Z 1.51 → 1.42 cm).
- Where ODM still leads: Helenenschacht's SfM by 1.7 s (0.6 %), and its
  DTM's spread at the five points (5.7 against 7.1 cm). ODM's DTM sits
  94 cm low there, which visloc-rs's does not. Everything else in the two
  tables goes to visloc-rs.
- Scope: two blocks, five check points on the second. One host per
  block.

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
- **Faster matcher, same matches (15 Dec 2026).** Two exact changes:
  - The top-2 scan after the dot products was a closure call per eight
    products, with a copy of the reverse seconds. It is now inlined.
  - SIFT bytes in quads take AVX-512 VNNI's byte multiply-add
    (`vpdpbusd`, 64 products per instruction against 32). Train values
    are stored minus 128 as `i8`, and each sum starts at 128 Σ q, so
    every dot product is the same integer.

  On the 15 Dec host, this block's SfM takes 196.8 s instead of
  329.7 s, with matching at 51.6 s. `images.txt` and `points3D.txt` are
  byte-identical to the end-to-end run below.

These levers are opt-in; the defaults and their outputs are unchanged.
Timings are from one run each on a shared 4-core VM (Xeon, 2.1 GHz) and
vary by about 5 %.

## Dense matching at full resolution

The documented dense run (`--max-image-size 609 --scales 1 --geom-passes
1 --sources 8`) spends its 68 min in three passes of about 22 min each:
photometric, planar prior and geometric. 94 % of the CPU time is the
bilateral NCC of the 36-sample window (`perf`). Two exact rewrites did not
make it faster: projecting and interpolating the samples eight at a time,
and computing a repeated candidate plane once (2 %). The time is the
arithmetic of the samples themselves.

The pass schedule was swept on the 20 images around the laser scan
(`--max-image-size 609` unless noted; MVS time on 4 cores; DSM − scan on
that sub-block):

| Run | MVS | DSM − scan NMAD / RMSE |
|---|---:|---:|
| Documented run | 507 s | 2.78 / 3.70 cm |
| `--no-planar-prior` | 328 s | 2.99 / 3.74 cm |
| `--sources 6` | 402 s | 2.78 / 3.70 cm |
| `--iterations 2` | 344 s | 2.82 / 3.78 cm |
| `--scales 2` | 646 s | 2.77 / 3.69 cm |
| `--sources 6 --iterations 2` | 277 s | 2.83 / 3.78 cm |
| 1218 px, `--sources 6 --iterations 2` | 1080 s | **1.99 / 2.64 cm** |
| 1218 px, same, `--no-planar-prior` | 721 s | 2.00 / 2.63 cm |
| 1218 px, `--sources 4 --iterations 2 --no-planar-prior` | 517 s | 2.05 / 2.74 cm |
| 1218 px, `--sources 6 --iterations 1 --no-planar-prior` | 377 s | 2.37 / 3.42 cm |
| 1218 px, `--sources 6 --iterations 2 --no-planar-prior --geom-passes 0` | 345 s | 2.20 / 2.88 cm |

Stricter fusion (`--min-consistent 2` or 3, `--max-normal-angle 5`), a
`--statistic max` DSM, a finer DSM grid and a 3×3 or 5×5 median filter on
the DSM did not reduce the error at 609 px. Resolution is what does: the
error falls at every slope, from 2.31 to 1.72 cm NMAD on ground under 10°
(ODM 1.89 cm).

The last row on the whole block (158 images, 4 cores):

| | 609 px, documented | 1218 px, light schedule | ODM |
|---|---:|---:|---:|
| Dense matching | 68 min | **46.0 min** | 56 min |
| Fused points | 9.0 M | 18.4 M | |
| DSM − scan: NMAD / RMSE | 2.75 / 3.73 cm | **2.14 / 2.79 cm** | 2.31 / 3.35 cm |
| DSM at the check points: NMAD / RMSE (n = 101) | 3.2 / 14.5 cm | **2.6** / 24.6 cm | 3.2 / **4.7 cm** |
| RMSE without gcp99947 (n = 100) | 5.8 cm | 5.0 cm | **4.7 cm** |

- The 609 px column is the `ortho` DSM of
  [orthomosaic_dsm.md](orthomosaic_dsm.md) (14.5 cm there), rescored.
- All three DSMs are sampled the same way here, bilinearly between cell
  centres as `gravel_dsm_eval.py` does. `gravel_odm_eval.py` takes the
  nearest cell instead, which gives ODM's 3.3 / 5.2 cm in the first table
  (the visloc-rs entries there are bilinear). With nearest cells for both,
  this run gives 3.0 / 22.4 cm and ODM 3.3 / 5.2 cm.
- So at the check points this run wins on NMAD but not on RMSE, even
  without gcp99947.
- gcp99947 sits on the crest of a 3 m step. The full-resolution DSM puts
  the step about one 11.2 cm cell into the higher side, so the crest point
  reads 2.42 m low (ODM: 0.05 m low; the 609 px DSM with
  `--max-normal-tilt 60`: 0.22 m). With `--max-normal-tilt 60` it is still
  2.75 m low, and `--statistic max` gives 2.02 m. Its cells hold no points
  of the upper surface. On step-edge crests this run is worse than ODM.
  A smaller matching window does not fix it. On the 16 images around the
  point (a temporary `--window` flag, not kept), the crest reads 1.23 m
  low with the default 11×11 window at stride 2, 2.24 m with 9×9 at
  stride 2 and 0.74 m with 7×7 at stride 1. The other check points of
  that sub-block get worse with both smaller windows, and 7×7 at stride 1
  is 21 % slower.
  On the same 16 images, the passes the light schedule leaves out do help,
  but at too high a cost:
  - one geometric pass: 0.62 m low, with 2.1× the matching time;
  - the planar prior: 0.33 m low, with 2.0× the matching time;
  - two scales: 2.02 m low, with 1.4× the matching time.

  The planar prior would make the whole run slower than ODM's (about
  95 min against 73.5), so the end-to-end run keeps the light schedule.
- The flags already exist; nothing changed in the code or the defaults.
  The documented 609 px run stays the reference of the other notes.

## End to end

`scripts/survey/run_survey.sh` runs the whole chain as one command, with
each stage an existing visloc-rs command:
1. SfM with the speed flags;
2. `georeference` to the 8 control points;
3. `mvs` at 1218 px with the light schedule, plus a TSDF mesh at 4 px
   voxels and a looser second fusion (`--loose-fusion`);
4. `texture_mesh`;
5. `ortho --hole-points fused_loose.ply --close-cliffs 3,1.0`, `ground --slope 0.4 --min-quantile 0.05 --laz`, `las` and
   `quality_report`.

The binaries are built beforehand and not timed. ODM's stage times are
from its `benchmark.txt` for the run above.

| Stage | visloc-rs | ODM |
|---|---|---|
| Sparse reconstruction and control points | **305.1 s** (SfM 275.1, `georeference` 30.0) | 439.8 s (OpenSfM) |
| Dense cloud and mesh | **3340.6 s** (photometric pass 3261.7; 18.4 M points, 23.6 M in the loose fusion, 1.64 M-triangle mesh) | 3753.0 s (OpenMVS 3379.0, point filtering 49.8, meshing 324.2) |
| Textured mesh | **19.0 s** | 73.3 s (3D and 2.5D meshes) |
| DSM, orthomosaic, DTM, LAZ | **62.9 s** (`ortho` 44.0, `ground` 12.8, `las` 6.1) | 108.7 s (georeferencing 68.0, DEM 35.8, orthophoto 4.9) |
| Report | **1.7 s** | 34.2 s |
| **Total** | **3729.3 s = 62.2 min** | 4409.2 s = 73.5 min |

The previous run, without the loose fusion and the two `ortho` options,
took 3568.2 s (59.5 min): the same commands otherwise, the same cloud,
DTM and check points (the files are byte-identical). Of the 161 s
between them, the loose fusion takes 39 s, the main fusion 8 s more and
`ortho` 7.5 s more. The rest is the photometric pass: 3261.7 s against
3145.4 s, with the same code and the same maps.

Correction (15 Dec 2026): `run_survey.sh` looked for `avx512vnni` in
`/proc/cpuinfo`, which spells it `avx512_vnni`. So every run above built
SfM without `simd-avx512`, and its matching ran the AVX2 kernel. The
matches are the same either way, so only the SfM times change. An
earlier note here said this host no longer had VNNI; that came from the
same check and was wrong.

With the faster CPU cost evaluation
([mvs.md](mvs.md#cpu-cost-evaluation)), the same command takes 2827.2 s
= 47.1 min against ODM's 73.5 min:

| sfm | georef | dense | texture | ortho | ground | las | report | total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 329.7 | 29.6 | 2395.5 (photometric pass 2319.2) | 19.6 | 36.6 | 9.0 | 5.6 | 1.5 | **2827.2 s** |

- The model, clouds, DSM, orthomosaic, DTM and LAZ are byte-identical to
  the run above.
- The mesh holds the same triangles in another order, because the TSDF
  keeps its blocks in a randomly seeded hash map. So the texture's charts
  differ slightly (30,425 against 30,454), with the same seam difference
  in its log (1.2 grey levels).
- SfM took 54.6 s longer for the same output. The same dense command,
  rerun alone, took 2575.6 s. On this host, stage times vary by 7–20 %
  from run to run.

The outputs of that run, scored as in the sections above:

| | visloc-rs, one command | ODM |
|---|---|---|
| Check points from the cameras: RMSE XY / Z (n = 101) | **0.49 / 1.23 cm** | 1.58 / 1.51 cm |
| DSM vs laser scan: NMAD / RMSE | **2.15 / 2.80 cm** | 2.31 / 3.35 cm |
| DSM at the check points, bilinear: NMAD / RMSE | **2.4 / 3.9 cm** (24.4 cm in the previous run) | 3.2 / 4.7 cm |
| Same, nearest cell | **3.0 / 4.5 cm** (22.4 cm) | 3.3 / 5.2 cm |
| Orthomosaic position of the check points: XY RMSE / max | **0.59 / 2.5 cm** (7.5 / 75 cm) | not measured |
| DTM vs laser scan: NMAD / RMSE; cells > 0.5 m low | **2.0 / 2.9 cm; 0.02 %** | 2.4 / 8.6 cm; 0.68 % |
| Textured mesh: triangles; seam step / per-edge (`obj_seams.py`) | 1.64 M; 1.24 / 2.54 grey levels | 0.39 M; 1.54 / 3.26 grey levels |

What the run shows:
- visloc-rs is 11.3 min faster end to end, and faster at every stage.
  Dense matching is most of both totals.
- Geometry, the DSM (against the scan and at the check points) and the
  DTM are better.
- The DTM needed one change, `ground --min-quantile 0.05`
  ([ground_dtm.md](ground_dtm.md#low-outliers-in-dense-clouds)).
  - With SMRF's lowest point per cell, the low outliers of this
    full-resolution light-schedule cloud cut the stockpile: 2.1 / 15.5 cm
    with 0.74 % of cells more than 0.5 m low.
  - A first run without the option measured that, in 59.0 min.
- The DSM at the check points needed two `ortho` options, below:
  [cliff tops](#cliff-tops) and [holes on small raised
  objects](#holes-on-small-raised-objects).
- The two meshes differ, so the texture scores only indicate quality. On
  ODM's own mesh the comparison is like for like:
  [textured_mesh.md](textured_mesh.md).

```bash
scripts/survey/run_survey.sh --images prep/images --camera "1218 812 1216.5643 1216.5643 609 406" \
  --gps-priors prep/gps_priors_wgs84_msl.txt --gcps prep/gcps_c8.txt --marks prep/gcp_marks.txt \
  --epsg 32187 --offset 193000,5025000,0 --out survey
```

## Cliff tops

The full-resolution light-schedule cloud has no points on the rim of a
few near-vertical faces, and `ortho` filled those gaps from the foot. A
DSM is the top surface, so `ortho --close-cliffs R,M` raises every cell
more than M below the highest cell within R cells (a disc) to that
height. With 3 cells (34 cm) and 1 m, on the end-to-end run's cloud
(`ortho` rerun alone, 40.4 s):

| | without | `--close-cliffs 3,1.0` | ODM |
|---|---:|---:|---:|
| DSM vs laser scan: NMAD / RMSE | 2.15 / 2.80 cm | 2.15 / 2.80 cm | 2.31 / 3.35 cm |
| DSM at the check points, bilinear: NMAD / RMSE | 2.4 / 24.4 cm | **2.4** / 5.2 cm | 3.2 / **4.7 cm** |
| Same, nearest cell | 3.0 / 22.4 cm | **2.9** / 5.8 cm | 3.3 / **5.2 cm** |
| gcp99947 (crest of a 3 m step) | 2.4 m low | 0.7 cm low | 0.05 m low |
| Orthomosaic position of the check points: XY RMSE / max | 7.5 / 75 cm | **0.54 / 1.7 cm** | not measured |
| Cells raised | | 2.85 % (mean 2.3 m) | |

- The scan comparison does not move: the raised cells are on faces the
  scan's cell medians do not hold.
- The orthomosaic gains the most. Each check point's marks are cast onto
  the DSM, and on a crest that was too low the ray landed up to 75 cm
  away.
- The documented 609 px cloud, not used to choose the values, gains the
  same way: 14.5 to 6.0 cm RMSE at the check points, 8.1 / 81 to
  0.69 / 2.5 cm in orthomosaic position, the scan unchanged.
- Other values on the end-to-end cloud (RMSE in cm):

  | R, M | 1, 1.0 | 2, 1.0 | 3, 1.0 | 4, 1.0 | 5, 1.0 | 3, 0.5 | 4, 0.5 | 3, 0.3 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Check points, bilinear | 17.5 | 6.3 | 5.2 | 5.2 | 5.2 | 5.3 | 9.3 | 9.4 |
  | Laser scan | 2.80 | 2.80 | 2.80 | 2.80 | 2.87 | 3.62 | 4.73 | 5.25 |

  At 1 m, 3 to 5 cells give the same result. Lower thresholds lift
  slopes, and the scan error grows.
- After this, one point separated the two. gcp99951 is on a bright
  boulder about 0.6 m above the ground around it. The cloud has no point
  within 0.4 m of it, and the DSM reads 39 cm low (ODM: 13 cm). That
  step is under the 1 m threshold. Without that point the RMSE is 3.4 cm,
  against about 4.5 cm for ODM (from its 4.7 cm and its 13 cm at that
  point). The next section deals with it.
- Also tried, no better:
  - `--statistic max`: the scan RMSE rises to 3.5 cm, and the check
    points read 22.5 cm (6.1 cm with closed cliffs);
  - a 5.7 cm DSM grid: 25.9 cm, 5.7 cm with closed cliffs;
  - the dense mesh in place of the cloud: it has holes at the same
    points.

## Holes on small raised objects

The depth maps do see the boulder under gcp99951. On the 16 images
around it, 3 of the 8 views that see the point hold its depth within
12 cm; the other 5 see past it to the ground. Fusion drops those depths:
its mean-consistency check, `exp(-(e + 200 d + 10 a))` averaged over the
agreeing views (`e` in pixels, `d` relative depth, `a` normal angle in
radians) must reach 0.15, and the normals on a boulder about 20 px wide
disagree by more than that allows.

Loosening fusion everywhere does not pay. On the 20 images over the
laser scan, the scan fit is unchanged, and the other check points there
get worse (2.6 cm RMSE becomes 3.1 to 3.4 cm). So the loose fusion only
fills holes:
- `mvs --loose-fusion` fuses the same depth maps a second time, with
  30° normals and 0.05 mean consistency, into `fused_loose.ply`;
- `ortho --hole-points fused_loose.ply` grids that cloud as well, and
  uses it only in the cells the main cloud leaves empty, before
  interpolation.

On the whole block's saved maps (the end-to-end cloud, six sources;
`--close-cliffs 3,1.0` in every row):

| Loose fusion: normals, mean consistency | gcp99951 | Check points, bilinear: NMAD / RMSE | Nearest cell: RMSE | Orthomosaic XY RMSE / max |
|---|---:|---:|---:|---:|
| none | -39 cm | 2.4 / 5.2 cm | 5.8 cm | 0.54 / 1.7 cm |
| **30°, 0.05** | -21 cm | **2.4 / 3.9 cm** | **4.5 cm** | 0.59 / 2.5 cm |
| 30°, 0 | -26 cm | 2.6 / 4.7 cm | 4.6 cm | 0.81 / 3.9 cm |
| 20°, 0.05 | -21 cm | 2.6 / 3.9 cm | 4.5 cm | 0.66 / 3.9 cm |
| 30°, 0.10 | -20 cm | 2.4 / 4.0 cm | 4.5 cm | 0.57 / 2.0 cm |
| ODM | -13 cm | 3.2 / 4.7 cm | 5.2 cm | not measured |

- The DSM against the laser scan stays at 2.15 / 2.80–2.81 cm in every row:
  the cells filled (230,000, 7 % of the grid) lie off the scan's cells
  with data.
- All four settings beat ODM at the check points in both samplings;
  30° and 0.05 are the defaults. The end-to-end run above gives the same
  numbers as the table.
- gcp99951 is still 21 cm low against ODM's 13 cm. The other points
  more than make up for it.
- Also measured on the 16 images around gcp99951 (light schedule
  287.8 s, point -63 cm there): the planar prior gives -19 cm with 2.3×
  the time, one geometric pass -15 cm with 2.2×, and `--deformable`
  changes nothing at one scale.
- The 609 px cloud of the other notes has no saved depth maps, so it was
  not rerun.

## Textured mesh

ODM textures its mesh with `texrecon` (Waechter et al. 2014). visloc-rs's
`texture_mesh` textured the same `odm_mesh.ply` from the same 158
undistorted images, after `scripts/odm/gravel_mesh_to_model.py` moved the
mesh into the model frame.

Both OBJs were scored by `scripts/odm/obj_seams.py`:
- time: 9.0 s against 42.0 s;
- unseen triangles: 68,398 against 74,317;
- charts: 3,146 against 3,331;
- seam step between charts: 1.40 against 1.54 grey levels;
- per-edge difference at the seams: 3.30 against 3.26.

ODM's texture is slightly sharper in places, because its data term
favours sharp views. Details and an ablation:
[textured_mesh.md](textured_mesh.md).

## Second block: Helenenschacht, RTK only

The OpenDroneMap test set `odm_data_helenenschacht`: 176 nadir images of a
forest roadway from an Autel Evo II Pro RTK (20 MP, used at 1/4 scale:
1368 × 912), RTK camera positions in the EXIF, and five points surveyed
with an Emlid Reach RS2 (NTRIP, 1–2 cm stated), each marked in seven
images. This tests direct georeferencing: no point is used as control,
all five are check points, and the frame comes from the RTK positions
alone.

Both tools get the same downsampled images with their EXIF
(`scripts/odm/helen_prepare.py`). Each point is triangulated from its
marks with each tool's final cameras and compared in UTM 33N
(`scripts/odm/helen_eval.py`). Both models' camera centres agree with the
EXIF positions to 5–7 cm, which checks the frame conversions.

- visloc-rs: `unordered_sfm_demo` with the RTK positions as GPS priors
  (σ 0.1 m horizontal, 0.2 m vertical), `--refine-intrinsics
  --refine-distortion`, 20 GPS neighbours and the BA growth ratio 1.5,
  built with `simd-avx512`.
- ODM: `--feature-quality ultra --end-with opensfm`, with its default GPS
  accuracy and with `--gps-accuracy 0.1`. ODM's time includes its
  container start and dataset stage.

| Run | Sparse time | Check points RMSE XY / Z | Mean dZ (std) |
|---|---:|---:|---:|
| visloc-rs, 8192 keypoints | 399 s | 12.5 / 20.1 cm | +17.7 (9.6) cm |
| visloc-rs, `--sift-max-keypoints 4096` | **223 s** | **13.6 / 11.2 cm** | +5.4 (9.8) cm |
| visloc-rs, 8192 keypoints, 12 neighbours | 316 s | 12.9 / 21.8 cm | +19.7 (9.4) cm |
| visloc-rs, 4096 keypoints, 12 neighbours | 198 s | 16.3 / 15.7 cm | +11.9 (10.3) cm |
| ODM, `--gps-accuracy 0.1` | 290 s | 15.2 / 102.6 cm | −102.0 (11.6) cm |
| ODM, default GPS accuracy | 321 s | 47.0 / 191.2 cm | −190.5 (16.2) cm |

- With 4096 keypoints visloc-rs is faster than ODM's sparse stage and
  closer at the check points in both XY and Z. In ODM 47 % of that stage
  is feature detection and 17 % matching (`profile.log`); the visloc-rs
  8192-keypoint run spends 191 s matching 1 982 pairs.
- ODM's points sit about 1 m low with RTK-weighted GPS (2 m with its
  default) while its camera centres match the EXIF heights: the error is
  in the camera model or the scale along the viewing direction, not in
  the GNSS. Both tools see the same EXIF heights and the same survey
  heights, so a datum offset between them would show in both alike.
- Five points over about 30 × 40 m, at one end of a longer block: a
  thin check. The scatter about the mean (10 cm in Z, 13 cm in XY for
  both tools) is larger than the survey's 1–2 cm, so it measures the
  reconstruction. `gcp_list.txt`'s coordinates differ from the set's
  projected CSV by up to 3.5 cm; the evaluation uses `gcp_list.txt`,
  which is what ODM reads.
- 4096 keypoints helped here; on the gravel block 8192 is what was
  measured. The best count depends on the images.
### End to end on Helenenschacht

The whole chain on this block, `run_survey.sh` against ODM's full run:
- visloc-rs: `--gps-std 0.1,0.2` (the RTK priors) and
  `--refine-intrinsics`. SfM fits focal length, principal point and
  distortion; the new `undistort` stage writes pinhole images and model.
  Defaults otherwise, 8192 keypoints included. There is no control point
  and no `--epsg`: the outputs stay in SfM's local ENU frame.
  `scripts/odm/helen_dsm_eval.py` moves the surveyed points into it.
- ODM: `--feature-quality ultra --pc-quality high --dsm --dtm
  --orthophoto-resolution 4.5 --dem-resolution 9 --gps-accuracy 0.1`,
  its better GPS setting above. `--pc-quality high` runs OpenMVS at half
  the image size, 684 px.
- Both from the same 1368 × 912 images, one at a time on 4 cores.
  ODM's stage times are from its `benchmark.txt`.

| | visloc-rs, 684 px dense (as ODM) | visloc-rs, 1368 px dense | ODM |
|---|---:|---:|---:|
| SfM (+ undistort) | 494.0 s | 489.0 s | **313.2 s** |
| Dense cloud and mesh | **1245.3 s** (2.9 M points) | 5338.1 s (2.2 M points) | 1688.9 s (OpenMVS 1324.9, filtering 17.0, meshing 346.9; 9.0 M points) |
| Texture, DSM, orthomosaic, DTM, LAZ, report | **86.5 s** | 110.6 s | 169.6 s (texturing 109.5) |
| **Total** | **1825.8 s = 30.4 min** | 5937.6 s = 99.0 min | 2171.6 s = 36.2 min |
| Check points from the cameras: RMSE XY / Z | **12.5 / 20.1 cm** | 12.5 / 20.1 cm | 15.7 / 102.8 cm |
| DSM at the check points: RMSE (mean, std) | **20.4 cm** (+19.5, 5.9) | 14.5 cm (+10.4, 10.1) | 92.3 cm (−92.2, **4.8**) |
| DTM at the check points: RMSE (mean, std) | **21.3 cm** (+20.0, 7.1) | 17.8 cm (+17.1, 5.2) | 96.3 cm (−96.1, 5.3) |
| Textured mesh: triangles; seam step / per-edge | 112 k; **3.50 / 5.28** | | 231 k; 5.65 / 8.25 |

- With the faster CPU cost evaluation
  ([mvs.md](mvs.md#cpu-cost-evaluation)), the 684 px run takes 1423.6 s
  = 23.7 min against ODM's 36.2 min.
  - Its stages: SfM 447.0, undistort 6.5, dense 893.0 (ODM 1688.9),
    texture 5.0, ortho 67.9, ground 1.5, las 1.0, report 1.7 s.
  - The model, clouds, DSM, orthomosaic, DTM and LAZ are byte-identical.
    The mesh has the same triangles in another order, with the same seam
    difference in the texture log (3.5 grey levels).
- At ODM's dense resolution, visloc-rs is 5.8 min faster end to end. Its
  SfM is 3 min slower: 8192 keypoints, where 4096 was faster and closer
  (above), and the matcher ran without VNNI (the check fixed below).
- At the full 1368 px, dense matching takes four times as long, and the
  run loses to ODM by 63 min. On this block that buys nothing: the DSM
  scatter at the points is larger (10.1 against 5.9 cm). On the gravel
  block the full resolution was what fitted the laser scan better.
  So the resolution that pays depends on the block; `--dense-size`
  sets it.
- The heights at the points follow each tool's cameras. visloc-rs's
  cameras put the points 18 cm high, ODM's 1 m low, and both DSMs carry
  that bias. About its mean, ODM's DSM scatters slightly less (4.8
  against 5.9 cm). With five points that difference is not measurable.
- Forest and grass give thin clouds on both sides. At 684 px the
  visloc-rs DSM measures 40 % of its cells from the main cloud and 10 %
  from the loose one. The rest is interpolated, and `--close-cliffs`
  raises 28 % to the tree tops.
- The two meshes differ, so the texture scores only indicate quality.
- No laser scan here: the five points are the only reference.

#### Both again on one host (15 Dec 2026)

Hosts differ from day to day, so both tools ran again on the same one,
one after the other, with nothing else running:
- `run_survey.sh` as above, with the fixed VNNI check, at 8192 keypoints
  (the default) and with `--keypoints 4096` (new);
- ODM with the same options as above, its times from `benchmark.txt`.

| | visloc-rs, 8192 keypoints | visloc-rs, `--keypoints 4096` | ODM |
|---|---:|---:|---:|
| SfM | 337.2 s (matching 163.2 s) | **185.3 s** (matching 54.4 s) | 265.6 s |
| Undistort | 5.8 s | 4.8 s | |
| Dense cloud and mesh | 674.5 s | 672.2 s | 1376.4 s (OpenMVS 1035.1) |
| Texture, DSM, orthomosaic, DTM, LAZ, report (ODM: and its dataset stage) | 66.5 s | 60.7 s | 153.6 s |
| **Total** | 1083.9 s = 18.1 min | **923.1 s = 15.4 min** | 1795.6 s = 29.9 min |
| Check points from the cameras: RMSE XY / Z | **12.5** / 20.1 cm | 13.6 / **11.2** cm | 15.1 / 99.7 cm |
| DSM at the check points: RMSE (mean, std) | 20.4 cm (+19.5, **5.9**) | **12.6 cm** (+9.6, 8.1) | 89.3 cm (−89.1, 5.8) |
| DTM at the check points: RMSE (mean, std) | 21.3 cm (+20.0, 7.1) | **11.3 cm** (+8.7, 7.2) | 93.0 cm (−92.8, 6.0) |

- On this host both tools ran faster than before: ODM's sum was 36.2 min
  before.
- The 8192-keypoint outputs are byte-identical to the run above, except
  for the mesh order.
- The fixed check builds the VNNI matcher. On its own, SfM's matching
  then takes 158.6 s instead of 171.1 s on this host, with the same model
  (`cameras.txt`, `images.txt`, `points3D.txt` identical): about 5 % of
  SfM.
- At the default 8192 keypoints, visloc-rs's SfM was still 72 s slower
  than ODM's; with 4096 it was 80 s faster. 4096 also moves the heights
  closer, but scatters slightly more about the mean. With five points
  neither difference is significant. On the gravel block 8192 was the
  better count, so the default stays and `--keypoints` sets it.
- ODM's own scores moved between its two runs: DSM 92.3 → 89.3 cm RMSE
  and std 4.8 → 5.8 cm, with the same options and images.

With the faster matcher ([above](#speeding-up-the-sparse-reconstruction)), the same
8192-keypoint command, rerun on that host, takes 999.5 s = 16.7 min
against ODM's 29.9 min. Its stages:

| SfM | undistort | dense | texture | ortho | ground | las | report |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **250.2 s** (ODM 265.6; matching 80.4) | 5.3 | 681.4 | 3.8 | 55.3 | 1.3 | 0.8 | 1.4 |

- Every output but the mesh order is byte-identical to the
  8192-keypoint run above. So the check points and the DSM and DTM
  scores are that run's.
- visloc-rs's SfM is now 15 s faster than ODM's at its default
  keypoint count. Run alone it took 243.0 s, with matching 73.9 s.
- Since then, [AVX-512 gathers and batched cost
  sums](mvs.md#avx-512-gathers-and-side-by-side-sums-15-dec-2026) cut
  the dense stage from 949.9 to 411.0 s on a later, slower host, with
  the same outputs. The whole chain has not been rerun against ODM since.

Tried and not kept: `unordered_sfm_demo --ba-relative-cost-tolerance T`
(new, opt-in) stops each bundle adjustment once a step lowers the cost by
less than `T`.
- At 1e-6 with `--ba-linear-solver sparse`, reconstruction takes 52 s
  instead of 107 s on this block. Its check points are unchanged, and so
  are the gravel block's (101 points, same RMSE to 0.1 mm).
- But the gravel block's DSM at the check points went from 3.9 to 7.3 cm
  RMSE. Nearly all of that is the crest point gcp99947, which moved from
  −0.7 to −57 cm: a camera change too small to show at the check points
  moved it across the cliff edge. So that point makes the 3.9 cm
  fragile, and `run_survey.sh` keeps the default BA.

- No other `odm_data` set with a GCP file gives a usable check (searched
  13 Dec 2026): `copr` has every height at 0, `bellus` marks each point in
  one image only, `boruszyn` (kite photos, no GNSS) gives heights to
  0.5 m with one point listed at two heights, and `sheffield_cross` has
  five points with a placeholder height of 3 m.

## Commands

```bash
python3 scripts/odm/gravel_odm_prepare.py prep odm_project    # needs piexif, Pillow
docker run --rm -v $PWD/odm_project:/datasets/gravel opendronemap/odm:latest \
  --project-path /datasets gravel --feature-quality ultra --pc-quality high \
  --dsm --dtm --orthophoto-resolution 5.6 --dem-resolution 11.2 --max-concurrency 4
python3 scripts/odm/gravel_odm_eval.py odm_project prep tls/LaserScan.xyz  # numpy, Pillow, pyproj
```

Helenenschacht (a checkout of `OpenDroneMap/odm_data_helenenschacht`):

```bash
python3 scripts/odm/helen_prepare.py odm_data_helenenschacht helen 4   # Pillow, pyproj
# visloc-rs: unordered_sfm_demo as in the table, then
python3 scripts/odm/helen_eval.py helen colmap helen/sfm_k4096
# ODM, with helen/images copied to odm_project/helen/images:
docker run --rm -v $PWD/odm_project:/datasets opendronemap/odm:latest \
  --project-path /datasets helen --feature-quality ultra --end-with opensfm \
  --max-concurrency 4 --gps-accuracy 0.1
python3 scripts/odm/helen_eval.py helen odm odm_project/helen
```

The full-resolution dense run (in the data directory; then `ortho` as in
[orthomosaic_dsm.md](orthomosaic_dsm.md)):

```bash
mvs --sparse geo_gps_c8_ba --images prep/images --out mvs_fast_full \
  --max-image-size 1218 --scales 1 --geom-passes 0 --sources 6 --iterations 2 --no-planar-prior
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
