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

Measurements in progress.
