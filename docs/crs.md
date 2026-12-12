# Coordinate reference systems and geoids

Survey deliverables are expected in a map grid with heights above sea
level: JGD2011 plane rectangular IX and GSIGEO2011 heights in Tokyo, UTM
and EGM96 for a drone's default, an MTM zone in Québec. `visloc_io` reads
and writes those frames:

- **`crs`**: geographic latitude/longitude and transverse Mercator grids
  (Krüger's series to sixth order, as in Karney 2011), with EPSG presets.
- **`geoid`**: geoid undulation grids, to turn ellipsoidal heights (GNSS)
  into orthometric ones (above the geoid) and back.
- **`geo_frame`**: the frame of a georeferenced model, kept in `crs.txt`
  next to it (CRS, height reference, offset), and the move of an SfM model
  from its local ENU frame into a CRS.

Status: **experimental**. No new dependency (`flate2`, already in the
workspace, inflates GeoTIFF grids).

## Supported systems

| Family | EPSG codes | Short form |
|---|---|---|
| Geographic | 4326 (WGS 84), 6668 (JGD2011), 4612 (JGD2000), 4269 (NAD83), 4617 (NAD83(CSRS)), 4258 (ETRS89) | `EPSG:6668` |
| WGS 84 / UTM | 32601–32660 (N), 32701–32760 (S) | `utm:54n`, `utm:19s` |
| JGD2011 / Japan plane rectangular I–XIX | 6669–6687 | `jgd2011:9` |
| JGD2000 / Japan plane rectangular I–XIX | 2443–2461 | |
| JGD2011 / UTM 51N–55N, JGD2000 / UTM 51N–55N | 6688–6692, 3097–3101 | |
| NAD83 / UTM 1N–23N, ETRS89 / UTM 28N–38N | 26901–26923, 25828–25838 | |
| NAD83 / MTM 1–10 | 32181–32190 | `mtm:7` |
| Any transverse Mercator on GRS80 | – | `tmerc:LAT0,LON0,K0,FE,FN` |

Projected coordinates are always easting, northing (GIS order), also for
Japan's systems, whose EPSG definitions list northing (`X`) first.

**No datum transformation.** WGS 84 (GNSS), JGD2011, NAD83 and ETRS89 are
taken as one frame. Today they differ by up to about 1–2 m (plate motion
since their reference epochs): the level of a drone's GNSS fix, so harmless
for camera priors, but not survey grade. For centimetres, use [ground
control points](gcp_georeferencing.md) surveyed in the target CRS.

## Geoid grids

`GeoidGrid::read` takes:

- **PROJ GeoTIFF**, as on <https://cdn.proj.org>: `us_nga_egm96_15.tif`
  (EGM96, global), `jp_gsi_gsigeo2011.tif` (GSIGEO2011, Japan),
  `ca_nrc_CGG2013an83.tif` (CGG2013a, Canada), and the others there
  (float32 or scaled integers, deflate, tiled or stripped).
- **ISG** (`.isg`, formats 1.0 and 2.0), as the International Service for
  the Geoid and GSI distribute geoid models.
- **GSI ASCII** (`gsigeo2011_ver2_*.asc`).

Interpolation is bilinear; no-data nodes drop out with the remaining
weights renormalised, as in PROJ's `vgridshift`.

## Use

Coordinates in a file (GCP lists, prior files): every non-comment line has
its three coordinate fields converted and the rest kept.

```bash
# GCPs surveyed in JGD2011 latitude/longitude and ellipsoidal height,
# wanted in plane rectangular IX with GSIGEO2011 heights
cargo run --release --example crs -- --from EPSG:6668 --to jgd2011:9 \
  --from-heights ellipsoidal --to-heights orthometric \
  --geoid jp_gsi_gsigeo2011.tif --input gcps_latlon.txt --output gcps.txt
```

A model from GPS priors in WGS 84 (EXIF, or a `wgs84` prior file) is in a
local ENU frame (`enu_origin.txt`). `geo_export` moves it into a CRS:

```bash
cargo run --release --example geo_export -- --sparse sfm/ --out sfm_crs/ \
  --crs utm:54n --input-heights orthometric --heights orthometric
# then the GeoTIFFs pick up the CRS and offset from sfm_crs/crs.txt
cargo run --release -p visloc-mvs --example ortho -- \
  --sparse sfm_crs/ --images images/ --out ortho/
```

`--input-heights` states what the priors' altitudes were: EXIF
`GPSAltitude` is above sea level (`orthometric`); raw GNSS and most PPK
output are ellipsoidal. A geoid (`--geoid`) is needed when `--heights`
differs from it. The move is one similarity fitted to the exact conversion
over the model's extent, and `geo_export` prints how far they disagree:
mostly Earth curvature, `d² / 2R` for a distance `d` from the extent's
centre (2 cm at 500 m, 8 cm at 1 km), plus `(k − 1)·Δh` for the grid scale
`k`.

With ground control points, `georeference --crs EPSG:6677 --heights
orthometric` writes the model in that CRS minus an offset (`--offset auto`:
the control points' centroid rounded to 1 km) and its `crs.txt`.

## Checks

Against PROJ 9.8 (pyproj 3.8), `scripts/crs/check_against_proj.py`, 200
random points per CRS within 3.5° of the central meridian, and 20,000 per
geoid grid. The errors are at the printed precision (1 µm).

| CRS family | CRSs | Points | Max forward error | Max round-trip error |
|---|---|---|---|---|
| WGS 84 / UTM north, south | 8 | 1,600 | 0.74 µm | 0.76 µm |
| ETRS89 / UTM, NAD83 / UTM | 7 | 1,400 | 0.74 µm | 0.73 µm |
| JGD2011 / UTM, JGD2000 / UTM | 5 | 1,000 | 0.72 µm | 0.74 µm |
| JGD2011 and JGD2000 plane rectangular I–XIX | 38 | 7,600 | 0.75 µm | 0.74 µm |
| NAD83 / MTM 1–10 | 10 | 2,000 | 0.72 µm | 0.77 µm |

| Geoid grid | Points with data | Max difference from `vgridshift` |
|---|---|---|
| EGM96 15′ (`us_nga_egm96_15.tif`) | 20,000 | 0.5 µm |
| GSIGEO2011 (`jp_gsi_gsigeo2011.tif`, land only) | 1,524 | 0.5 µm |
| CGG2013a (`ca_nrc_CGG2013an83.tif`, int16 + scale) | 20,000 | 0.5 µm |

```bash
pip install pyproj tifffile
cargo build --release --example crs
python3 scripts/crs/check_against_proj.py target/release/examples/crs \
  us_nga_egm96_15.tif jp_gsi_gsigeo2011.tif ca_nrc_CGG2013an83.tif
```

## Measured: gravel-mine UAV block

An end-to-end check on the block of the [GPS-prior notes](gps_prior_sfm.md)
(158 images, onboard GNSS, reference camera positions in NAD83 / MTM zone 7
with ellipsoidal heights). The images carry no EXIF GPS, so the set's
GNSS positions were turned into what a drone's EXIF holds, with pyproj:
latitude / longitude (NAD83, taken as WGS 84) and altitude above the EGM96
geoid (`N` = −27.9 m here). The SfM ran on those in a local ENU frame
(`--gps-priors FILE --gps-priors-format wgs84`, otherwise the flags of the
earlier run), and `geo_export` moved it into MTM zone 7 with ellipsoidal
heights. The cameras are compared with the reference positions as they are,
with no alignment.

| Model | Absolute camera RMSE | Bias removed | Shape (Sim3) |
|---|---|---|---|
| Earlier run: priors given directly in MTM 7 | 2.982 m | 0.178 m | 0.025 m |
| WGS 84 / EGM96 priors → ENU SfM → `geo_export --crs mtm:7 --input-heights orthometric --heights ellipsoidal --geoid us_nga_egm96_15.tif` | **2.982 m** | 0.178 m | 0.025 m |
| Same, altitudes taken as ellipsoidal (no geoid) | 30.361 m | 0.179 m | 0.025 m |
| The onboard GNSS itself | 3.439 m | 1.719 m | – |

- The route through WGS 84, a local ENU frame and back lands on the same
  cameras as working in the map grid from the start: what is left is the
  GNSS's own bias.
- Mixing up the height reference costs the geoid undulation, 28 m here,
  invisible in the shape: hence `--input-heights` is required.
- Over the 238 × 149 × 74 m extent the fitted similarity reproduces the
  exact conversion to 0.7 mm RMS (1.4 mm max). Its scale, 0.9999965, is the
  grid scale there (1.0000534, 1.4° from the zone's central meridian)
  times the reduction from about 400 m altitude to the ellipsoid
  (`1 − h / R`).
- With 8 GCPs given in full MTM 7 coordinates, `georeference --crs mtm:7
  --heights ellipsoidal` picks the offset (193000, 5025000, 0) itself and
  reproduces the earlier check-point RMSE exactly (0.51 cm horizontal,
  1.26 cm vertical); `ortho` then needs no `--epsg` / `--offset`.

```bash
unordered_sfm_demo --feature-extractor sift --images-dir prep/images --image-suffix .jpg \
  --width 1218 --height 812 --fx 1216.5643 --fy 1216.5643 --cx 609 --cy 406 \
  --pair-source spatial --sift-max-keypoints 8192 --verification-mode full \
  --min-matches 15 --min-pnp-inliers 10 \
  --gps-priors prep/gps_priors_wgs84_msl.txt --gps-priors-format wgs84 \
  --gps-prior-std 1 --gps-prior-std-vertical 2 --out-colmap out_wgs84/
geo_export --sparse out_wgs84 --out exp_ell --crs mtm:7 --input-heights orthometric \
  --heights ellipsoidal --geoid us_nga_egm96_15.tif --offset 193000,5025000,0
python3 scripts/gps_prior/eval_metric.py prep/truth.csv exp_ell
```
