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
| Sparse reconstruction (4 CPU cores) | 16.2 min (`unordered_sfm_demo`; pair verification 8.2 min) | 7.3 min (OpenSfM) |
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
  The visloc-rs SfM is the slower stage: 16.2 min for 158 images
  against 7.3 min for OpenSfM. Half of it is the full geometric
  verification of 4 632 GPS-neighbour pairs (50 neighbours within 100 m);
  OpenSfM matches fewer neighbours per image. Other jobs shared the CPU in
  the first minutes of the timed run, so 16.2 min is an upper bound.

Not compared: orthomosaic planimetry (visloc-rs: 0.65 cm XY at the check
points, see [orthomosaic_dsm.md](orthomosaic_dsm.md)), and ODM with its own
GNSS-only georeferencing.

## Commands

```bash
python3 scripts/odm/gravel_odm_prepare.py prep odm_project    # needs piexif, Pillow
docker run --rm -v $PWD/odm_project:/datasets/gravel opendronemap/odm:latest \
  --project-path /datasets gravel --feature-quality ultra --pc-quality high \
  --dsm --dtm --orthophoto-resolution 5.6 --dem-resolution 11.2 --max-concurrency 4
python3 scripts/odm/gravel_odm_eval.py odm_project prep tls/LaserScan.xyz  # numpy, Pillow, pyproj
```
