# Oblique imagery

Status: experimental, validated on a synthetic scene only.

Oblique views, cameras tilted 30–45° off nadir and often four of them
around a nadir camera, are flown for façades and 3D city models. SfM and
MVS take them as they are, since nothing in either assumes nadir views.
The orthomosaic does need care. Its blend weights favour each image's
centre, and for an oblique image the centre is a distant, grazing view of
the ground. Mixed in with the nadir images it blurs the mosaic and leans
tall objects into it.

## What changes

- `OrthoOptions::resolution_weight` (`ortho --resolution-weight Q`):
  each sample's weight is multiplied by the image's resolution on the
  surface, raised to the power Q. The resolution is pixels per cell area,
  `fx fy cos θ / depth²`, where θ is the angle between the viewing ray and
  the DSM's normal at the cell. For each cell, the views that see it
  sharpest win: nadir views on flat ground, the facing oblique on a steep
  slope. The default, 0, leaves the existing weighting unchanged.
- `ortho` reports how many images are tilted more than 20°.
- `quality_report` lists the oblique images when there are any, and says
  that its GSD is the nadir-equivalent one: the camera height over the
  focal length. Nadir-only reports are unchanged.
- The GSD that `ortho` picks by default already uses the camera height,
  not the depth along the optical axis, so oblique images do not coarsen
  it.

## Synthetic validation

`cargo run --release -p visloc-mvs --example ortho_oblique_synthetic`.

The scene and cameras:
- a 120 m × 120 m textured ground with six box buildings, 8–22 m tall;
- 25 nadir images at 80 m (8 cm GSD);
- 9 stations of four 45° obliques each (north, east, south, west);
- 1000 × 750 px images, f = 1000 px, each pixel integrated over 2 × 2 rays.

The mosaic is draped over the exact DSM and compared with the true
top-view texture, averaged over each 8 cm cell. RMSE is in grey levels.
Sharpness is the mean |Laplacian| of the mosaic over that of the truth:
1 means no detail lost. "Near buildings" is the ground within 8 m of a
building.

| Images | `resolution_weight` | RMSE | Sharpness | RMSE near buildings | Sharpness near buildings |
|---|---:|---:|---:|---:|---:|
| 25 nadir | 0 | 3.3 | 0.84 | 4.1 | 0.81 |
| 25 nadir + 36 oblique | 0 (default) | 6.1 | 0.68 | 5.5 | 0.72 |
| 25 nadir + 36 oblique | 1 | 4.7 | 0.75 | 4.8 | 0.76 |
| 25 nadir + 36 oblique | 2 | 3.9 | 0.79 | 4.4 | 0.78 |
| 25 nadir + 36 oblique | 4 | 3.4 | 0.83 | 4.2 | 0.80 |
| 36 oblique | 0 | 9.2 | 0.56 | 9.4 | 0.60 |
| 36 oblique | 4 | 7.5 | 0.64 | 8.7 | 0.64 |

(Every configuration covers 100 % of the grid. The full table, with
weights 1 and 2 for the oblique-only set too, is the example's output.)

- **Default weighting.** Adding the obliques almost doubles the error
  (3.3 → 6.1). The oblique images contribute blurred, stretched samples
  wherever their centres fall.
- **With `--resolution-weight 4`.** The mixed block is as good as nadir
  alone (3.4 against 3.3). Use 2–4 for blocks that mix nadir and oblique
  images.
- **Oblique-only blocks.** No weighting makes an oblique-only mosaic as
  good as a nadir one. The weight helps (9.2 → 7.5), but the texture was
  only ever seen at a slant.

## Limits

- One synthetic scene, exact poses and an exact DSM. On real data the DSM
  near façades is the weak point: the z-buffer occlusion test depends on
  it, and oblique rays are long.
- Façade texturing (true 3D texturing of walls) is not part of this; the
  mosaic is 2.5D.
- No real oblique dataset has been run yet. The gravel-mine block is
  nadir only. Of the OpenDroneMap test sets searched (`odm_data`), none
  combines oblique views with surveyed check points; a mixed
  nadir/oblique block with an independent orthophoto or check points is
  still needed.
