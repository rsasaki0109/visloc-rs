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

Measurements in progress.
