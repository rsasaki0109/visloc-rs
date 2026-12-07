# Editing a trained splat

Training leaves things to clean up before a splat is used:

- a scene that reaches far past the region of interest,
- floaters, the faint or oversized gaussians in front of the cameras,
- a frame that is the SfM's, not the one the user wants,
- several captures of one place that belong in one file.

Desktop splat studios handle these interactively, with crop boxes, selection
by opacity or scale, transforms and merges. `visloc-gsplat-core` does the same
edits as plain functions (`visloc_gsplat_core::edit`), and the `gsplat_edit`
example chains them on the command line. A pipeline can then apply the
same edit every time. Neither needs a GPU.

```bash
cargo run --release -p visloc-gsplat-core --example gsplat_edit -- \
    --in runs/my-scene/scene.ply --stats
```

`--stats` prints what is needed to choose the edit:

- the bounds of the means,
- the 1–99 % bounds, a starting crop box printed as a ready `--crop-box`,
- percentiles and histograms of the opacity and the largest one-sigma scale.

The far floaters show up as the gap between the two bounds and as the long
tail of the scale histogram. The bundled web scene (600,000 gaussians,
`bindings/splat-web/web/scenes/courtyard.splat`) has bounds of ±75 m but 1–99 %
bounds of about 10 m, and 1.5% of its gaussians are wider than 1.7 m.

## Operations

The operations run in the order they are given. `--crop-box` before
`--rotate-deg` crops in the input frame; after it, in the rotated frame.

| Flag | Function | What it does |
| --- | --- | --- |
| `--crop-box x0,y0,z0,x1,y1,z1[,rx,ry,rz]` | `retain_region(Region::Box)` | Keeps the means inside the box. The angles (degrees, extrinsic x, y, z) turn it about its centre |
| `--cut-box ...` | same, `keep_inside = false` | Removes what is inside |
| `--crop-sphere x,y,z,r`, `--cut-sphere ...` | `retain_region(Region::Sphere)` | The same for a ball |
| `--min-opacity a` | `remove_floaters(FloaterFilter::min_opacity)` | Removes gaussians fainter than `a` |
| `--max-scale s` | `FloaterFilter::max_scale` | Removes gaussians whose largest axis exceeds `s` scene units |
| `--max-aspect r` | `FloaterFilter::max_aspect` | Removes needles (largest over smallest axis above `r`) |
| `--keep-top N` | `splat::importance_order` | Keeps the `N` with the largest opacity × volume, in their original order |
| `--scale s`, `--rotate-deg rx,ry,rz`, `--translate x,y,z` | `transform(Similarity)` | Similarity transforms about the origin |
| `--recenter` | `transform` | Moves the centre of the 1–99 % bounds to the origin |
| `--merge FILE` | `merge` | Appends another splat. A lower SH degree is zero-padded, so no colour changes |
| `--sh-degree d` | `set_sh_degree` | Drops or zero-pads SH bands |

A gaussian with a non-finite mean, scale or opacity never passes the floater
filter. Input and output are Inria `.ply` (lossless, with SH) or antimatter15
`.splat` (degree 0, quantized), chosen by extension.

## Transforms rotate the colour too

A similarity `x -> s R x + t` moves each mean. It pre-multiplies each
gaussian's rotation by `R` and adds `ln s` to its log-scales, so the
covariance becomes `s² R Σ Rᵀ`. The view-dependent colour must turn with
the scene as well. If `f_l` holds a band's SH coefficients, the colour seen
along `R d` after the edit must equal the colour seen along `d` before it.
Each band is closed under rotation, so the new coefficients are
`f'_l = D_l f_l`.

`ShRotation` computes `D_l` by least squares from this crate's own basis
(`sh::eval_sh_basis`). With 32 Fibonacci-sphere directions, `A = [Y_l(d_i)]`,
`B = [Y_l(Rᵀ d_i)]` and `D_l = A⁺ B`. This needs no Wigner-D recurrences,
and the sign and ordering conventions match the renderer's by construction.
The unit tests check:

- the colour after the rotation matches the colour before it to 1e-4, for
  every degree up to 3;
- two transforms in a row give the same scene as their composition;
- the covariance is `s² R Σ Rᵀ`.

## Where the ideas come from, and the licenses

LichtFeld-Studio and spirula-studio, two open-source 3DGS studios, prompted
this work. LichtFeld-Studio has the crop boxes and spheres, the selection by
opacity and scale histograms, the transforms and the merges. spirula-studio
is a single self-contained binary that goes from photos to splat to mesh.
Both are **GPL-3.0**, and visloc-rs is **MIT OR Apache-2.0**. So visloc-rs
takes **ideas and workflows only**, never their source, shaders or
documentation text. Everything here is written from the 3DGS maths and
visloc-rs's own types. The rule is recorded in
[decisions.md](decisions.md#gpl-licensed-reference-projects).
