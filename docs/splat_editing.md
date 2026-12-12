# Editing a trained splat

Training leaves things to clean up before a splat is used:

- a scene that reaches far past the region of interest,
- floaters, the faint or oversized gaussians in front of the cameras,
- a frame that is the SfM's, not the one the user wants,
- several captures of one place that belong in one file.

Desktop splat studios handle these interactively, with crop boxes, selection
by opacity or scale, transforms and merges. `visloc-gsplat-core` does the same
edits as plain functions (`visloc_gsplat_core::edit`), the `gsplat_edit`
example chains them on the command line, and `gsplat_studio` offers them in
a browser. A pipeline can then apply the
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

## In a browser: `gsplat_studio`

```bash
cargo run --release -p visloc-gsplat-train --features studio --example gsplat_studio -- \
    --in runs/my-scene/scene.ply          # then open http://127.0.0.1:8090
```

![gsplat_studio: the courtyard scene with a turned crop box drawn as a green wireframe, the gaussians the pending crop would remove drawn in red, and the editing panel with the box sliders and the applied floater filter on the right](assets/gsplat_studio.jpg)

*The ETH3D courtyard splat, after a floater filter (opacity ≥ 0.2) was
applied, with a turned crop box pending: what it would remove is drawn
in red. The scene is derived from ETH3D, CC BY-NC-SA 4.0, and so is this
image. Drawn here by the CPU fallback renderer.*

`gsplat_studio` opens a splat in the live view that `gsplat_photos --viewer`
uses. Its input can be PLY, `.splat`, SPZ or SOG. You orbit, pan, zoom and
step through cameras as there, and a panel beside the view edits the scene:

- **Crop box**: centre, size and turn sliders that start from the scene's
  1–99 % bounds. The box is drawn over the image as a wireframe, green to
  keep the inside and red to cut it.
- **Floater filter**: minimum opacity, largest scale and largest aspect
  ratio. The sliders sit over the scene's opacity and scale histograms,
  with the threshold marked, so the tail of floaters is easy to place.
- **Show removed in red**: the pending edit is previewed by drawing what it
  would remove in flat red instead of hiding it. The panel counts what it
  removes.
- **Apply** commits the pending edit and **Undo** takes the last one back.
  The panel lists the applied edits as `gsplat_edit` flags, so a pipeline
  can repeat them.
- **Save** writes the edited scene as `.ply`, `.splat`, `.spz` or `.sog`
  into `--out-dir` (default: the input's folder). The page names only the
  file; it cannot choose another folder. The name starts as `edited.sog`,
  the smallest of the four and the closest to the original (see below).

Frames are drawn with the wgpu renderer. Without a GPU, or with `--cpu`,
the CPU reference renderer draws the scene's 200,000 most important
gaussians instead, which is slower. The orbit starts from eight cameras
around the scene, or from a COLMAP model's poses with
`--cameras sparse/0/images.txt`. The edit commands are `POST /api/...`
requests. The server takes them only with the header `X-Visloc-Studio: 1`
and, on loopback, only with a loopback `Host`, so another website open in
the same browser cannot send them.

### From photos, in one page

```bash
cargo run --release -p visloc-gsplat-train --features studio --example gsplat_studio -- \
    --images /path/to/my_photos --out-dir runs/my-scene   # then open http://127.0.0.1:8090
```

With `--images` instead of `--in`, the studio starts from a folder of
photos and the same page follows the whole run:

1. **SfM**: `gsplat_photos`'s reconstruction (`--max-size` and `--focal`
   as there), its progress in the status bar. The model is written to
   `<out-dir>/sparse/0`.
2. **Training**: the splat as it trains, as with `gsplat_photos --viewer`.
   `--steps` sets the length (default 30,000). **Finish now** ends training
   at the current step, when the splat already looks good enough.
3. **Editing**: the trained splat is written to `<out-dir>/scene.ply` and
   the editing panel opens on it. The orbit keeps the photos' poses, and
   frames are rendered at the first photo's size.

On the bundled courtyard photos (38, `--focal 440`) on the software Vulkan
device, a Playwright run followed the page through the SfM and training,
pressed Finish now at step 427, applied a floater filter and saved an SPZ.
For the other `gsplat_photos` options (masks, rigs, panoramas, the mesh),
run `gsplat_photos` and open its `scene.ply` with `--in`.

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
filter. Input and output are chosen by extension; see the next section.

## File formats

| Extension | Format | Size of the courtyard crop (146k gaussians) | Keeps |
| --- | --- | ---: | --- |
| `.ply` | Inria 3DGS PLY | 9.9 MB | everything, lossless |
| `.splat` | antimatter15 | 4.7 MB | no SH; 8-bit colour, opacity and rotation |
| `.spz` | Niantic SPZ, version 3 | 2.4 MB | SH; positions at 1/4096 unit, 8-bit attributes, 5-bit (degree 1) and 4-bit SH |
| `.sog` | PlayCanvas SOG, version 2 | 2.3 MB | SH as a palette; 16-bit log-space positions, 256-entry codebooks |

`.spz` and `.sog` need `--features compressed-formats`
(`visloc_gsplat_core::{spz, sog}`). That feature brings in `flate2`,
`crc32fast`, `image` with its WebP codec, `serde_json` and `rayon`, all
pure Rust and MIT / Apache-2.0. Both modules read what they write, and
other tools' files too:

```bash
cargo run --release -p visloc-gsplat-core --features compressed-formats --example gsplat_edit -- \
    --in runs/my-scene/scene.ply --min-opacity 0.02 --out runs/my-scene/scene.sog
```

- **SPZ** is a gzip stream with one byte array per attribute. It writes
  version 3, the newest one with gzip. Niantic's library still reads it.
  Version 4 swaps gzip for zstd and is not read here. SPZ's frame is RUB,
  while visloc-rs and PLY use RDF, so the writer turns the scene 180° about
  x and the reader turns it back. That is a rotation, so `ShRotation` turns
  the SH with it. The resulting signs match the reference converter's SH
  flip table. If the scene is wider than ±2048 units, the writer uses fewer
  than 12 fractional bits for the 24-bit positions, so it never wraps.
- **SOG** is a zip of lossless WebP images plus `meta.json`, one pixel per
  gaussian, in Morton order. Positions are 16 bits per axis over
  `sign(v) ln(1 + |v|)`. Rotations are a smallest-three quaternion. Scales
  and DC colour index 256-entry codebooks (1-D k-means). Opacity is 8-bit
  linear. The higher SH bands go to a palette of `--sog-sh-palette` vectors
  (default 4096, k-means), which the gaussians index with 16-bit labels.
  Writing 500,000 degree-3 gaussians of noise, the worst case for the
  palette, took 31 s on 4 cores. Most of that is the palette fit.

Both writers were checked against decoders written separately in Python
from the published specs, on a random degree-3 scene:

- For SPZ: the header, every attribute, and the SH signs after the frame
  change.
- For SOG: the zip CRCs (Python's `zipfile`), the WebP images (Pillow),
  `meta.json`, every attribute and the SH palette.

The codebooks are lossy by design. Each holds 256 entries, so rare extreme
values are merged with their neighbours. On that scene the DC colour's
median error is 0.003, its 99th percentile 0.064. Half of each codebook's
starting entries are spread evenly over the value range, so a sparse tail
keeps entries of its own (see the trained scene below).

`crates/gsplat-core/tests/compressed_formats.rs` judges them by what they
are for: it renders a synthetic scene (a textured wall and floor and a
cluster of small gaussians, 1,400 in all, degree-3 SH of noise) from three
views before and after a round trip, on the CPU, and compares the images.
Worst view:

| Format | PSNR against the original render |
| --- | ---: |
| `.sog`, default palette (4096) | 62.2 dB |
| `.spz` | 35.5 dB |
| `.sog`, 64-entry palette | 28.1 dB |
| `.splat` (drops the higher SH) | 26.9 dB |

- **SPZ's error is almost all its 4-bit higher SH.** At degree 0 it renders
  at 55 dB. The buckets are the spec's, and noise SH is harder on them than
  a trained scene's.
- **SOG is near lossless while the palette has room.** Here it has an entry
  per gaussian. A small palette loses only view-dependent colour, and still
  keeps more of it than `.splat`.
- **Damaged files fail cleanly.** Files cut short are refused with an
  error, and files with flipped bytes never panic the reader.

One trap for such a test: gaussians at exactly the same depth blend in
file order, and SOG reorders the file, so a perfectly flat wall measured
the order (33 dB) instead of the codec. The test's wall is a few
centimetres thick.

CI runs these tests, which need the feature, in their own step.

### On a trained scene

`splat_format_fidelity` does the same on a real splat and its own cameras,
and also scores each round trip against the photos:

```bash
cargo run --release -p visloc-gsplat-train --features studio --example splat_format_fidelity -- \
    --data <colmap root> --ply scene.ply [--spz-attributes]
```

On the bundled courtyard photos, trained for 7,000 steps with
`gsplat_train --strategy brush` (209,567 gaussians, SH degree 3; held-out
PSNR 23.35 dB), over all 38 views:

| Format | Size | Against the original render: mean / worst view | Against the photos (change) |
| --- | ---: | ---: | ---: |
| `.ply` | 52.0 MB | (reference) | 28.56 dB |
| `.sog` | 3.7 MB | 42.9 / 41.5 dB | 28.33 dB (-0.23) |
| `.spz` | 4.0 MB | 37.1 / 33.7 dB | 27.85 dB (-0.72) |
| `.splat` | 6.7 MB | 29.0 / 24.5 dB | 25.41 dB (-3.15) |
| `.sog`, before the codebook fix | 3.8 MB | 32.2 / 25.1 dB | 26.71 dB (-1.85) |

- **SOG is now the closest, at the smallest size.** It loses 0.23 dB
  against the photos.
- **Before the fix it was second to SPZ by 1.6 dB.** Its scale codebook was
  started at the quantiles, so the few large gaussians (log scales up to
  2.5, against a bulk near -4) shared an entry with smaller ones and came
  back up to about 3x too big or small. Swapping each attribute in on its
  own showed it: the decoded scales alone gave the worst view of 24.6 dB,
  every other attribute 45 dB or more (on a 2,000-step training of the
  same photos).
- **`.splat` keeps no higher SH,** and on a trained scene that costs
  3 dB.

**Where SPZ's 0.72 dB goes.** `--spz-attributes` swaps one attribute at a
time from the decoded `.spz` into the original and renders that:

| Only this attribute from the `.spz` | Against the original: mean / worst view | Against the photos (change) |
| --- | ---: | ---: |
| position (24-bit fixed point) | 61.2 / 53.2 dB | 28.56 dB (-0.00) |
| opacity (8 bits) | 56.0 / 51.5 dB | 28.56 dB (-0.00) |
| colour, DC (8 bits) | 59.5 / 43.3 dB | 28.54 dB (-0.02) |
| scale (8 bits, log) | 54.6 / 51.0 dB | 28.56 dB (-0.00) |
| rotation (smallest three, 10 bits) | 61.5 / 52.8 dB | 28.56 dB (-0.00) |
| higher SH (5 bits for degree 1, 4 above) | 37.2 / 33.5 dB | 27.85 dB (-0.71) |
| for comparison: higher SH all zero | 33.0 / 30.2 dB | 26.97 dB (-1.59) |

- **Nearly all of it is the higher SH.** Every other attribute keeps the
  render within 0.02 dB of the original against the photos.
- **The cause is the step, not the range.** SPZ stores a coefficient `x` as
  `x * 128 + 128`, so its 4-bit step is 0.125 (5-bit: 0.0625). This scene's
  coefficients have a standard deviation of 0.033, and 99.9 % lie within
  ±0.18; none is clipped at ±1. Most of them round to zero: the rounding
  error, an RMS of 0.025, is three quarters of the signal.
- **What SPZ keeps is about half of the view-dependent colour.** Dropping
  the higher SH altogether costs 1.59 dB, and SPZ loses 0.71 dB of it.
- **An SPZ writer cannot do better.** The step is fixed by the format's
  decoder, and rounding each coefficient to the nearest step is already the
  least error per coefficient. Where the view-dependent colour matters,
  SOG keeps it: its SH palette fits the codebook to the values.

## Checking it all on a GPU machine

`scripts/gpu_smoke.sh` builds the tools and exercises every path above on
one machine: it trains the bundled courtyard photos with the live view open
and again without it, drives `gsplat_studio` through its HTTP API, and round
trips SPZ and SOG. It ends with a PASS / FAIL summary.

```sh
bash scripts/gpu_smoke.sh --steps 3000           # add --interop to check with splat-transform
```

wgpu needs Vulkan. On RunPod or another container host, start the container
with `NVIDIA_DRIVER_CAPABILITIES=all` and install `libvulkan1 libglvnd0
libgl1 libegl1 libx11-6 libxext6`. The NVIDIA Vulkan driver links against
the GL dispatch libraries, which the `nvidia/cuda` base images lack; without
them the loader skips it and only the CPU fallback is found. The script prints the adapter it used;
"llvmpipe" means the software rasterizer, not the GPU. On a RunPod RTX 4090 (`nvidia/cuda:12.4.1-base-ubuntu22.04`, driver
595) with 3000 steps, all 16 checks passed, `--interop` included:
PlayCanvas's splat-transform read the SPZ and the SOG back with all 42,225
gaussians. Training took 11.2 s with a page fetching frames and 9.6 s
without, at the same held-out PSNR (22.52 and 22.57 dB). The whole run,
build included, took about ten minutes. On llvmpipe (Mesa's
Vulkan on the CPU) with 200 steps, all 14 checks passed. With a page fetching
frames, training took 25.2 s against 22.5 s without one, and the held-out
PSNR was the same (16.84 dB).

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

The SPZ and SOG modules are written from the formats' public
specifications. SPZ is Niantic's, MIT
(<https://github.com/nianticlabs/spz>). SOG is PlayCanvas's
(<https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog-v2/>,
with the MIT `splat-transform` as its reference tool). Both are permissive,
and no code was copied from either.

LichtFeld-Studio and spirula-studio, two open-source 3DGS studios, prompted
this work. LichtFeld-Studio has the crop boxes and spheres, the selection by
opacity and scale histograms, the transforms and the merges. spirula-studio
is a single self-contained binary that goes from photos to splat to mesh.
Both are **GPL-3.0**, and visloc-rs is **MIT OR Apache-2.0**. So visloc-rs
takes **ideas and workflows only**, never their source, shaders or
documentation text. Everything here is written from the 3DGS maths and
visloc-rs's own types. The rule is recorded in
[decisions.md](decisions.md#gpl-licensed-reference-projects).
