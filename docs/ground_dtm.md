# Ground classification and the DTM

Status: experimental. Opt-in: nothing else in the pipeline uses it.

A DSM is the top of whatever was seen: roofs, machinery, conveyors, tree
crowns. Volumes, contours and drainage need the bare earth instead, the
digital terrain model (DTM). `visloc_mvs::ground::classify_ground` sorts a
point cloud into ground and non-ground, and the `ground` example writes the
DTM GeoTIFF and a classified LAS / LAZ, as photogrammetry suites do after
the DSM.

## Method

The Simple Morphological Filter (SMRF; Pingel, Clarke & McBride 2013, the
algorithm of PDAL's `filters.smrf`, which OpenDroneMap uses for its DTM):

1. The lowest point in each `cell` (1 m) forms a minimum surface; empty
   cells are filled from their neighbours (pull-push, `ortho::fill_all`).
2. Morphological openings with windows growing one cell at a time up to
   `window` (18 m): a cell whose opened height drops by more than
   `slope × window size` from one step to the next is an object. The
   windows are squares rather than SMRF's disks, so each opening is two
   separable passes with a moving min / max (linear time).
3. Object cells are removed and the gaps filled: the provisional DTM.
4. A point is ground when it lies at most `elevation_threshold +
   elevation_scalar × local DTM slope` (0.5 m + 1.25 × slope) above the
   provisional DTM.

The `ground` example then grids the ground points alone (median per
`--resolution` cell, 0.25 m by default), fills gaps under removed objects
up to `--max-gap` (20 m), and writes `dtm.tif` with the model's CRS. In
`classified.las` / `.laz` every point gets ASPRS class 2 (ground) or 1
(unclassified); `visloc_mvs::las::write_las_classified` takes any class
0–31.

`slope` is the one parameter that matters, and it depends on the site. The
default 0.15 (8.5°, PDAL's default) is meant for built-up areas. Mines,
quarries and stockpiles have faces near the angle of repose (about 35°,
slope 0.7). On terrain that steep a small `slope` cuts the terrain as if it
were an object.

## Results: gravel-mine block

The same data as the [DSM and orthomosaic](orthomosaic_dsm.md) notes:
- the dense cloud (8.98 M points) of the 8-GCP model;
- the terrestrial laser scan of one stockpile (44,742 cells of 0.25 m with
  at least 3 scan points; the scan surveys the terrain, so it is all ground);
- 109 surveyed points on bare ground.

Classification runs in 1.2 s; the whole run (read PLY, classify, grid,
write LAS) takes 3.8 s.

| `--slope` | Ground points | Stockpile cells kept as ground | DTM − scan, NMAD / RMSE | DTM > 0.5 m below the scan | Area removed (DSM − DTM > 0.5 m) |
|---:|---:|---:|---:|---:|---:|
| 0.15 (default) | 93.1 % | 92.5 % | 3.0 cm / 31.9 cm | 6.19 % | 11.5 % |
| 0.4 | 97.9 % | 99.9 % | 2.7 cm / 3.9 cm | 0.03 % | 7.1 % |
| 0.8 | 98.5 % | 100.0 % | 2.7 cm / 3.7 cm | 0.01 % | 6.2 % |
| 1.2 | 98.7 % | 100.0 % | 2.7 cm / 3.7 cm | 0.01 % | 5.3 % |

"Kept as ground" means the DTM is within 0.10 m of the DSM. The DSM
itself is 2.8 cm NMAD / 3.7 cm RMSE from the scan.

- **Default slope (0.15).** The stockpile's faces count as objects: in
  6.2 % of the scan's cells the DTM lies more than 0.5 m below the real
  terrain, and the RMSE grows from 3.7 cm to 32 cm.
- **Slope 0.4 and above.** The stockpile stays intact, and the DTM matches
  the scan as well as the DSM does.
- **What is removed.** A map of DSM − DTM shows what each run takes out:
  - the conveyors and the crushing plant (north-west);
  - the trees (south-east);
  - a band along the block edge, where the dense cloud is thin and the
    DSM is extrapolated.

  Between slope 0.4 and 1.2 the conveyors stay removed. What disappears
  from the removed area is mostly bench edges and the boundary band.
- **At the surveyed points (slope 0.4).** DTM minus surveyed height has
  a median of +0.6 cm and an NMAD of 3.7 cm (n = 109). Three points lie
  north-west, in the plant area:
  - gcp99929: DTM 9.3 m low, but the DSM matches the survey (0.01 m), so
    the point is on a raised structure that was removed as an object;
  - gcp99947: on a 3 m step;
  - gcp99992: the DSM disagrees by the same 3.9 m, so this is not a
    classification error.

  These three raise the RMSE to 1.1 m.

Use `--slope 0.4`–`0.8` for mines and stockpiles; keep the default for
flat built-up sites.

## Low outliers in dense clouds

SMRF's minimum surface takes the lowest point of each cell. A cloud with
scattered low outliers, as dense matching produces without its
geometric-consistency pass, drags that surface down. The morphological
openings then see the real terrain around each outlier as an object
standing above it. The terrain is cut, the gap is filled from the low
cells, and the DTM drops.

`--min-quantile Q` takes each cell's Q height quantile instead. `--max-below
M` also keeps points more than M below the provisional DTM out of the
ground class (SMRF counts every point below it as ground). Both are
opt-in.

The cloud is the end-to-end run's in [odm_baseline.md](odm_baseline.md#end-to-end):
- 1218 px, light schedule, 18.4 M points;
- `--slope 0.4`.

| Cloud, options | DTM − scan, NMAD / RMSE | DTM > 0.5 m below the scan | Area removed |
|---|---|---|---|
| Full resolution, lowest point (SMRF) | 2.1 / 15.5 cm | 0.74 % | 25.4 % |
| Full resolution, `--max-below 0.3` | 2.1 / 9.7 cm | 0.50 % | 24.2 % |
| Full resolution, `--min-quantile 0.05` | **2.0 / 2.9 cm** | **0.02 %** | 11.5 % |
| Full resolution, `--min-quantile 0.1` | 2.0 / 2.9 cm | 0.02 % | 10.4 % |
| 609 px (documented), lowest point | 2.7 / 3.9 cm | 0.03 % | 7.1 % |
| 609 px, `--min-quantile 0.05` | 2.7 / 3.9 cm | 0.03 % | 7.0 % |

- The low quantile fixes the cut. The removed area falls from 25 % to
  12 %, because the stockpile is no longer taken out.
- The conveyors, the plant and the trees are still removed (DSM − DTM
  maps compared).
- On the cleaner 609 px cloud the option changes nothing measurable.
- `--max-below` alone helps little: the cut comes from the minimum
  surface, not from the low points' own class.
- `scripts/survey/run_survey.sh` uses `--min-quantile 0.05`.

Commands (in the data directory; the evaluation needs NumPy and Pillow):

```bash
ground --sparse geo_gps_c8_ba --points mvs_c8/fused.ply --out ground_s0.4 \
  --slope 0.4 --offset 193000,5025000,0 --epsg 32187
python3 scripts/ground/gravel_ground_eval.py ground_s0.4 \
  ortho_dense_weighted/dsm.tif prep/gcps_c8.txt tls/LaserScan.xyz diff.png
```

(`ground` is `cargo run --release -p visloc-mvs --features laz --example
ground --`; add `--laz` for `classified.laz`.)

## Limits

- Square windows remove slightly more around corners than SMRF's disks
  do. The PDAL parameters are a starting point, not an exact match.
- The filter is morphological: it cannot tell a pile of gravel that should
  count as terrain from a truck of the same size. Large flat roofs wider
  than `window` stay ground. `window` must exceed the largest object.
- Not compared with PDAL on the same cloud. ODM's DTM (PDAL SMRF
  defaults, ODM's own gridding) on the same block is in the
  [ODM baseline](odm_baseline.md): 2.4 cm NMAD / 8.6 cm RMSE against the
  scan, 0.68 % of cells more than 0.5 m low.
