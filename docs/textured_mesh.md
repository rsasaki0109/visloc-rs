# Textured mesh

Status: experimental, one dataset (the gravel-mine block of the
[ODM baseline](odm_baseline.md)).

`texture_mesh` (an example of `visloc-mvs`, module
`visloc_mvs::texture`) textures a triangle mesh from a COLMAP model's
images. The mesh can be `mvs --mesh`'s `mesh.ply`, or any triangle PLY in
the model's frame. The output is a Wavefront OBJ with an MTL file and PNG
atlas pages.

```text
cargo run --release -p visloc-mvs --example mvs -- \
    --sparse <model> --images <undistorted images> --out dense --mesh
cargo run --release -p visloc-mvs --example texture_mesh -- \
    --sparse <model> --images <undistorted images> --mesh dense/mesh.ply --out textured \
    [--max-image-size 3200] [--offset X,Y,Z]
```

`--offset` is added to the written vertices, for example to go back to
projected coordinates from a shifted model frame. The images must be the
undistorted (pinhole) ones the model describes, as for `mvs`.

## Method

The steps follow Waechter et al., "Let There Be Color!" (ECCV 2014), which
ODM's `texrecon` implements. Each step here is simpler.

1. **Visibility.** Every view rasterises the mesh into a depth buffer. A
   triangle counts as seen from a view when all of these hold:
   - it faces the camera within 75°;
   - its corners project at least 2 px inside the image;
   - it owns at least half of the buffer pixels it covers.

   A triangle covering less than two pixels is tested at its centroid's
   depth instead.
2. **View selection.** A view's score for a triangle is its projected area
   in pixels, which favours close, head-on views. Each triangle keeps its
   12 best views. The labels are smoothed with the cost
   `1 - score / best score`, plus `--smoothing` (1 by default) for every
   neighbour that has another view. This is done in two passes:
   - sequential sweeps of iterated conditional modes;
   - chart merging: a whole chart takes a neighbouring chart's view when
     all of its triangles have that view as a candidate and the energy
     drops. The per-triangle sweeps alone stop in local minima of many
     small charts.
3. **Colour levelling** (`--no-color-correction` turns it off). The fit
   uses triangles that several views see, in logs:
   - a gain per view and colour channel;
   - one vignetting polynomial in `r²`, `r⁴` and `r⁶`, shared by all
     views.
4. **Local seam levelling** (`--seam-rings`, 20 by default). At a vertex
   that several charts share, each chart's additive correction moves its
   colour (a 5×5 mean) to the charts' mean. The correction is smoothed
   along the seam and fades to zero over 20 edge rings into the chart.
5. **Feathering** (`--blend-rings`, 4 by default). Near a seam, a pixel is
   blended with the other side's view at the same surface point, half and
   half at the seam and fading to none four rings in. This lets the two
   sides agree pixel by pixel where the views' textures are slightly
   misregistered, which the per-vertex corrections cannot do. The other
   view must have seen the triangle or face it.
6. **Atlas.** Each chart's bounding box in its view, padded by 2 px, is
   copied (bilinear) into the atlas by shelf packing. Pages are at most
   8192 px. The box carries the image content around the chart, so texture
   filtering at the chart's border reads correct colours without dilation.

Triangles that no view sees point at a single grey texel. ODM drops them
instead (`texturing_keep_unseen_faces: False`).

## Same mesh as ODM

ODM's own mesh, textured by both tools from the same images:
- the mesh is `odm_meshing/odm_mesh.ply` from the
  [baseline run](odm_baseline.md), with 394,558 triangles;
- it is moved into the visloc-rs model frame with
  `scripts/odm/gravel_mesh_to_model.py`;
- the images are the same 158, undistorted at 1218 × 812 by both tools.

Both outputs are scored by `scripts/odm/obj_seams.py`, which reads only
the OBJ and its atlases:
- charts are faces linked by shared texture coordinates;
- at every mesh edge between two charts it takes the luma of both sides'
  texels at the edge's midpoint;
- **seam step**: the mean signed difference per chart pair, averaged in
  absolute value with edge-count weights (exposure steps survive this
  average, texture noise does not);
- **per-edge difference**: the mean absolute difference over edges
  (pixel-level agreement).

|  | visloc-rs `texture_mesh` | ODM `texrecon` |
|---|---|---|
| Time, 4 CPU cores | **9.0 s** wall (7.4 s texturing) | 42.0 s ("whole texturing procedure") |
| Triangles no view sees | 68,398 (17.3 %) | 74,317 (18.8 %) |
| Charts | 3,146 | 3,331 |
| Seam step | **1.40** grey levels | 1.54 |
| Per-edge difference | 3.30 grey levels | **3.26** |
| Atlas | 1 page, 6904 × 6460 | 13 pages (three 4096², smaller ones) |

Without the levelling steps, on the same mesh:

| Run | Charts | Seam step | Per-edge |
|---|---|---|---|
| Labels only (`--no-color-correction --seam-rings 0 --blend-rings 0`) | 3,146 | 14.47 | 16.38 |
| + colour levelling | 3,146 | 11.32 | 14.30 |
| + local seam levelling (`--blend-rings 0`) | 3,146 | 2.89 | 7.33 |
| + feathering (default) | 3,146 | **1.40** | **3.30** |
| Default without seam levelling (`--seam-rings 0`) | 3,146 | 1.92 | 3.79 |
| Default without label smoothing (`--smoothing 0`) | 31,613 | 3.05 | 3.99 |

What these results show:
- On the same mesh and images, visloc-rs textures 4.7 times faster than
  ODM, with seams on a par:
  - slightly smaller exposure steps between charts;
  - the same pixel-level agreement.
- The fitted vignetting darkens the image corners to 0.55×.
- The view gains span 1.95×.
- Side by side, ODM's texture is slightly sharper in places. Its data term
  (gradient magnitude, `-d gmi`) favours sharp views, where visloc-rs's
  projected area does not.
- ODM also removes moving objects with photo-consistency outlier
  rejection (`-o gauss_clamping`). visloc-rs has no such step.

## visloc-rs's own mesh

The same block, with `mvs` at 609 px and the light schedule of the
[ODM notes](odm_baseline.md#dense-matching-at-full-resolution) plus
`--mesh`:
- 924 s for depth maps, fusion and the 8.3 M-triangle TSDF mesh;
- the mesh is 20 times ODM's triangle count.

The texturing results:
- 52 s in total;
- 226,435 charts;
- 2.7 % of triangles unseen;
- seam step 1.93 and per-edge difference 3.32 grey levels;
- one 7624 × 7292 page.

On a dense mesh many triangles have only a few candidate views, so
smoothing leaves more charts.

On 8 images (`mvs --mesh` at 609 px, 1.8 M triangles), texturing takes
3 s. In a top-down render, the chart borders visible without levelling are
gone after colour and seam levelling.

## Limits

- One dataset, and one scoring script written here. The seam scores are
  luma at single texels, so they compare tools on the same mesh but are
  not a perceptual measure.
- No outlier rejection of moving objects, and no texture-sharpness term in
  view selection.
- The vignetting model is radial and shared by all views: one camera, or
  cameras with the same lens.
- Fade and feathering distances are counted in edge rings, so they scale
  with the mesh's triangle size, not in pixels.
- Unseen triangles stay in the mesh, grey.

Commands, from the gravel block of the [ODM baseline](odm_baseline.md):

```text
python3 scripts/odm/gravel_mesh_to_model.py odm_project/odm_meshing/odm_mesh.ply \
    odm_project/odm_georeferencing/coords.txt odm_mesh_model.ply
texture_mesh --sparse geo_gps_c8_ba --images prep/images --mesh odm_mesh_model.ply \
    --out odmmesh --max-image-size 1218
python3 scripts/odm/obj_seams.py odmmesh/textured.obj
python3 scripts/odm/obj_seams.py odm_project/odm_texturing/odm_textured_model_geo.obj
```
