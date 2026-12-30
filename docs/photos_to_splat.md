# Photos to splat and mesh

`gsplat_photos` turns a folder of photos into camera poses, a trained 3D
Gaussian Splatting scene and a coloured mesh, in Rust + wgpu with no COLMAP
or Python. This page holds the details that used to live in the README.

```bash
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --images /path/to/my_photos --out /path/to/runs/my-scene
```

## From a video

`--video` takes a video (any format ffmpeg reads, e.g. a phone's `.mp4` or
`.mov`) in place of `--images`. ffmpeg (on `PATH`) cuts its frames into
`<out>/frames`, scaled to `--max-size`, and SfM and training go on from
there as from a folder of photos.

```bash
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --video walk.mp4 --out runs/walk                       # 3 sharp frames a second
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --video walk.mp4 --density dense --out runs/walk-dense  # 6 a second
```

- `--video-fps N` (default 3) is how many frames a second to keep;
  `--density low|medium|dense` sets it to 1, 3 or 6.
- `--sharpest-of K` (default 3) is the motion-blur filter: the video is
  sampled at `K × fps`, each frame is scored by the variance of its
  Laplacian on a copy at most 640 px wide, and the sharpest frame of every
  `K` consecutive ones is kept. A frame taken while the camera swung or
  refocused scores low and is passed over for a neighbour a fraction of a
  second away. `--sharpest-of 1` keeps the evenly spaced frames as they
  are.
- Every sampled frame's score, and whether it was kept, is written to
  `<out>/video_frames.txt`.
- The frames are named by their sample number, so they sort in the video's
  order and the sliding-window matcher (`--window`) pairs neighbours in
  time.
- A later run with the same `--out` reuses `<out>/frames` if the video and
  these settings are the same, and cuts the frames again otherwise.
- With `--equirect` the frames are not scaled: `--max-size` is then the
  size of the cube faces cut from them.

A walkthrough video gives many more, and more evenly spaced, views than a
handful of photos, but its frames carry motion blur and rolling shutter.
Walk slowly, and turn slowly, for the sharpest result.

The idea of a video entry point with sampling presets and a blur filter
comes from FeedForward for LichtFeld Studio (GPL-3.0), a LichtFeld Studio
plugin that poses video frames with feed-forward networks. No code was
taken, and visloc-rs keeps its own SfM for the poses; see
[decisions.md](decisions.md#gpl-licensed-reference-projects).

## From a web browser

The same pipeline can also be run from a web browser. A small local server
(`visloc_web`, standard library only) lets you pick a photo folder or a video
(which needs ffmpeg on `PATH`), start a run, and follow its progress and
log. When the run ends you can turn the recovered cameras and points in 3D
and download `scene.ply`, `mesh.ply` and the COLMAP model. It can also open an existing output folder just to view it.

```bash
cargo build --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos
cargo run --release --example visloc_web   # opens http://127.0.0.1:8080
```

With the prebuilt binaries of a
[release](https://github.com/rsasaki0109/visloc-rs/releases), keep
`visloc_web` and `gsplat_photos` in one folder and start `visloc_web`: no
other command is needed. The page opens in the default browser (`--no-open`
leaves it closed; so does `--host`, or a machine without a desktop).

The server listens on 127.0.0.1 only. Pass `--host` to serve on another
address, but anyone who can reach the server can start runs and download run
outputs.

## Watching training live

`--viewer PORT` (on `gsplat_photos` and `gsplat_train`) serves a page while
the run goes. The page shows:

- the stage (`sfm`, `training`, `meshing`, `done`);
- once training starts, the step with a progress bar, the loss, the number
  of gaussians and the elapsed time;
- the splat as it trains. Drag to orbit, right-drag or shift-drag to pan,
  scroll to dolly, `+` / `-` to zoom. `[` and `]` step through the training
  cameras.

```bash
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --images /path/to/my_photos --out runs/my-scene --viewer 8090   # open http://127.0.0.1:8090
# on a remote GPU machine: ssh -L 8090:127.0.0.1:8090 gpu-host, then open the same URL locally
```

To go on from the trained splat to cleaning it up in the same page, start
from `gsplat_studio --images` instead
([splat_editing.md](splat_editing.md#from-photos-in-one-page)).

The page asks for a frame whenever the camera moves, and once a second
while it stands still. Between two training steps, the trainer renders the
latest request with its own wgpu renderer at the training resolution and
sends it as a JPEG of at most 960 px. At most one frame is in flight, and
at most one is rendered per 100 ms, so an open page costs a bounded share
of training, and no page costs nothing. The orbit's up direction is the
mean of the training cameras' up vectors. Its centre is the point nearest
all their optical axes.

`--viewer-hold` (`gsplat_photos`) keeps serving the trained splat after
`scene.ply` is written, until the process is stopped; no mesh is extracted
then. The server (`visloc_gsplat_train::live_view`, standard library only)
only renders and reports progress. It reads no files and starts nothing.
It binds 127.0.0.1 unless given `HOST:PORT`.

The idea of watching training from a browser, over a forwarded port, comes
from spirula-studio (GPL-3.0). No code was taken; see
[decisions.md](decisions.md#gpl-licensed-reference-projects).

## The README's GIFs

![south-building: each raw input photo next to the trained Gaussian splat and the extracted mesh rendered from the same recovered pose](assets/photos_to_mesh.gif)

**south-building.** The 128 raw JPGs, each next to the trained Gaussian splat and the extracted mesh rendered from that photo's own recovered pose. Every image registered, focal refined from EXIF 796 px to 847.0 px (COLMAP: 847.2), held-out PSNR 22.77 at 30k steps, 37 min end to end ([GIF script](../scripts/make_photos_demo_gif.py)).

**SmallCity (the README's orbiting hero).** A whole city block: the 5,822 photos of the Hierarchical 3DGS SmallCity capture (six helmet-mounted GoPros on a bicycle, four passes around the block; the release ships them undistorted to one pinhole camera with people and cars blacked out, and its focal length is used as the prior). `gsplat_photos` registered 5,583 / 5,822 photos with 957,418 points (window + VLAD retrieval matching, `--retrieval 30`), trained a 4.7M-gaussian splat to held-out PSNR 24.09 over 698 views (`--mask-black 12` leaves the blacked-out pixels out of the loss and the PSNR) and fused a 5.9M-triangle mesh: 2.5 h end to end on a Google Colab A100 (SfM 82 min, training 30 min, mesh 34 min; [log](media/hero/small_city_gsplat_photos.log)), half the 5 h of the same job before this release's matching, mapper, bundle-adjustment and TSDF speed-ups.

Replaying the current mapper on `gsplat_photos`' matches registers 5,816 photos, and against the release's own metric COLMAP model (a reference, not ground truth; [`scripts/score_smallcity_reference.py`](../scripts/score_smallcity_reference.py), after a Sim(3) fit) the camera centres land within a median 0.15 m, 0.16 m and 0.65 m for mapper seeds 0, 1 and 2 (p90 0.28 m, 0.35 m and 1.52 m); seed 2 keeps a 4% scale drift between the four passes.

Trained from street level, the road is thin splats that turn opaque only at grazing angles, so the orbit shows the street band around the camera path at no less than 70% opacity (`--ground-min-alpha 0.7`); that is a display choice, not the trained scene. [`scripts/colab/hero_pipeline.py`](../scripts/colab/hero_pipeline.py) reproduces it on a Colab GPU (from the terminal with the Colab CLI, or via [the notebook](../scripts/colab/readme_hero_courthouse.ipynb)) and [`scripts/make_readme_hero.py`](../scripts/make_readme_hero.py) renders the orbit; the previous hero, Tanks and Temples Courthouse (553 frames, 34 min on an L4), is kept in [its log](media/hero/courthouse_gsplat_photos.log).

To reproduce the south-building run and its GIF, use the raw `images/` of COLMAP's
south-building dataset. `gsplat_photos` prints the focal refinement and
the held-out PSNR:

```bash
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --images <south-building>/images --out runs/sb --max-size 1024 --steps 30000 --normal-weight 0.005
cargo run --release -p visloc-gsplat-train --features gpu --example gsplat_eval -- \
  --ply runs/sb/scene.ply --data runs/sb --eval-every 1 --save-dir runs/sb/renders
python scripts/make_photos_demo_gif.py --run runs/sb --out photos_to_mesh.gif --every 3 --panel-width 300 --fps 6
```

## The pipeline

The pipeline has three stages:

1. **SfM.** Takes the focal length from EXIF, then runs SIFT and matching
   on the GPU (`--cpu-sift` extracts on the CPU), two-view verification
   and the COLMAP-port mapper (the configuration that beats COLMAP on EuRoC in
   the README). The mapper solves the focal length and the lens distortion, a
   final bundle adjustment the principal point too, and the working images
   are undistorted (`--no-lens-distortion` leaves the lens out). A COLMAP text
   model is written to `sparse/0`, so brush and Inria 3DGS can use the
   result too.
2. **Training.** brush's refine strategy on the hand-written wgpu forward
   and backward passes. On the same GPU, at 30k steps, it is faster than
   brush 0.3 on all five benchmark scenes (14–30%). PSNR is within
   0.05 dB of brush on four of them; details in
   [the 3DGS plan](rust_3dgs_plan.md). Reproduce the table with
   [`scripts/benchmark_gsplat_vs_brush.py`](../scripts/benchmark_gsplat_vs_brush.py);
   the dataset layout and the command are in its header.
3. **Mesh.** Median-depth rendering, TSDF fusion and surface nets. Surfaces
   with no SfM point nearby, such as the sky, are dropped. The
   `--normal-weight 0.005` depth-normal loss makes surfaces smoother for
   -0.2 dB.

## A known focal length

By default the mapper refines the focal length from `--focal` (or EXIF's),
and the final bundle adjustment refines it again. A capture that observes
it weakly can then drift: a street circuited on a bicycle, or a few dozen
photos. `--focal-prior-sigma S` is for a focal length known well, such as a
calibration or a trusted EXIF value:

- **The mapper holds it.** It refines the principal point only.
- **The final refinement keeps it near.** A Gaussian prior holds `fx` and
  `fy` within `S` (relative) of it. A few hundred photos weigh the focal
  length so heavily that 1e-5 holds it to a hundredth of a pixel, while
  0.003 lets it drift as far as with no prior at all.
- **Both.** A prior in the final refinement alone, after a mapper that
  drifted, did worse on the third subset below (13.6 cm against 8.6): the
  structure had been built for the other focal length.

SmallCity, three 500-photo subsets of the first pass (CPU SIFT, CUDA
matching, `--focal 487 --retrieval 15 --max-keypoints 2048`), camera-centre
error against the release model (median / p90 / max, cm):

| Subset | Default | `--no-refine-intrinsics` | `--focal-prior-sigma 1e-4` | `--focal-prior-sigma 1e-5` |
|---|---|---|---|---|
| 0–499 | **16.3** / 41 / 67 | 17.3 / 41 / 1313 | 18.2 / 40 / 57 | 18.7 / 41 / **55** |
| 500–999 | 25.1 / 31 / 70 | **14.2** / 19 / 41 | 22.6 / 28 / 61 | 20.5 / 25 / 54 |
| 1000–1498 | 8.6 / 16 / 23 | 3.5 / 8 / 12 | **3.0** / 6 / 8 | 3.6 / 8 / 12 |

- **The median of the three falls from 16.7 to 14.3 cm** with 1e-5, and
  every subset's maximum falls.
- **0–499 needs the final refinement.** Without it, a segment the mapper
  left bent stays up to 13 m off. With the prior it is still repaired, at
  about 2 cm more median error.
- **500–999 is not the focal length's alone.** Holding the focal length
  from the start leaves 20.5 cm. The fixed intrinsics also hold the
  principal point and skip the final refinement, and reach 14.2 cm.

ETH3D, seven DSLR scenes resampled onto one camera as
`scripts/eth3d_photos_pose_check.sh` does, resized to 1,600 px
beforehand, from the ground-truth focal length instead of one 5% off,
4,096 keypoints; camera-centre error against the ground truth (median /
p90 / max, cm):

| Scene | Default | `--focal-prior-sigma 1e-5` |
|---|---|---|
| pipes | 0.42 / 0.63 / 1.8 | **0.33** / 0.58 / 1.8 |
| terrace | 0.48 / 1.05 / 1.7 | **0.38** / 0.68 / 1.0 |
| office | 0.39 / 141 / 146 | **0.26** / 0.54 / 2.7 |
| kicker | 0.38 / 0.86 / 2.4 | **0.36** / 0.99 / 1.8 |
| playground | 0.22 / 0.32 / 0.5 | **0.20** / 0.34 / 0.5 |
| terrains | **0.49** / 0.76 / 1.2 | 0.52 / 0.81 / 1.2 |
| courtyard | 0.85 / 2.72 / 4.5 | **0.56** / 2.06 / 3.4 |

- **A right focal length is better held.** The median falls on six of the
  seven scenes, from 0.46 to 0.37 cm on average.
- **office's p90.** The default refinement leaves at least a tenth of
  office's cameras about 1.4 m off; held, every one is within 3 cm.
- **It stays opt-in.** A focal length a few percent off is what the
  default refinement corrects, and EXIF is not always right.

### The splats from these poses

Do SfM poses limit the splat? On the seven scenes above, each splat was
trained three ways, on the same images and from the same initial points:

- the ground-truth poses and intrinsics, with the SfM points carried into
  the ground-truth frame by the Sim(3) the pose errors use;
- the default SfM;
- the SfM with `--focal-prior-sigma 1e-5`.

The trainer was `gsplat_train_cuda` (30k steps, `--holdout 8`), and every
setting ran twice. Held-out PSNR (dB, run 1 / run 2):

| Scene | Held out | Ground truth | Default | `--focal-prior-sigma 1e-5` |
|---|---|---|---|---|
| office | 4 | 21.23 / 21.84 | 21.50 / 22.05 | 22.12 / 22.14 |
| pipes | 2 | 20.46 / 20.44 | 20.29 / 21.09 | 19.85 / 20.31 |
| terrace | 3 | 24.69 / 25.13 | 25.63 / 25.10 | 25.18 / 25.05 |
| kicker | 4 | 23.69 / 23.03 | 23.58 / 22.95 | 23.54 / 23.45 |
| playground | 5 | 19.60 / 19.66 | 19.58 / 19.33 | 19.37 / 19.29 |
| terrains | 6 | 25.76 / 25.82 | 25.73 / 26.28 | 25.33 / 25.70 |
| courtyard | 5 | 23.80 / 23.61 | 23.29 / 23.75 | 23.58 / 24.05 |
| mean | | 22.77 | 22.87 | 22.78 |

- **Here the poses do not limit the splat.** The three means lie within
  0.1 dB. Each run lands up to 0.8 dB from its repeat, and the settings
  differ by less than that on every scene.
- **office's misplaced cameras.** The six cameras the default leaves
  1.4 m off (DSC_0236–0241, also turned by 19°) are all training views;
  the four held-out views are within 1 cm. The held-out PSNR shows those
  six only where their splats spoil the held-out views, and it did not
  fall.
- **Only for errors of this size.** These SfM poses are within a
  centimetre or two of the ground truth. SmallCity's 14–25 cm, a warp
  along the loop, is not measured here: its release model has no
  intrinsics locally.

## Masks

`--masks DIR` keeps an operator, a monopod or any other object that moves
with the camera out of the reconstruction, as COLMAP's
`ImageReader.mask_path` does. `DIR` holds one PNG per photo, named after it
(`IMG_1.jpg` has `IMG_1.jpg.png` or `IMG_1.png`; `DIR` is looked up by
file name and not searched recursively, so a folder of `cam0/` photos needs
`DIR` to be that camera's masks folder), where zero (black) means
masked out and anything else is kept. A mask with an alpha channel is read
through its alpha, unless the alpha is opaque everywhere (an RGBA export of
a black-and-white mask): then it is read through its colour, like a mask
without alpha. `--flip-mask` swaps the two, for masks that paint the
region to remove. Masks named by file stem (`IMG_1.png`) are found too, so a
folder of 8-bit grey PNGs of 0 and 255 with the photos' size works as is.

`--camera-mask FILE` gives every photo the same mask, as COLMAP's
`ImageReader.camera_mask_path` does. It is for what sits at the same pixels
in every frame because it is fixed to the camera, such as a tripod, a
monopod or a car's bonnet. It is read and resized like a `--masks` mask.
With `--masks` as well, a pixel is masked out where either mask has it out,
and `--flip-mask` flips both. FIORD's 360° photos have their tripod in
every frame ([fisheye.md](fisheye.md#fiord-a-200-insta360-through-its-factory-calibration)).

- **SfM.** SIFT sees the whole photo, and the keypoints that land on a
  masked-out pixel are dropped afterwards, so matching and the mapper never
  see them. The pixels are not blacked out, so the mask edge makes no
  features. A keypoint is on the pixel it lies on in its detector's
  convention: `floor(x)` for the VLFeat-compatible detector (the default),
  `round(x)` for the plain one (`--sift-opt vlfeat_compatible_detector=0`),
  which centres pixel `i` on `x = i`. As in COLMAP, the `--max-keypoints` strongest keypoints are
  chosen first and the masked ones removed from them: a mask over a third
  of the photo leaves a third fewer than the cap. Raise `--max-keypoints` to
  compensate.
- **Training.** The working images carry the mask as alpha 0, which the
  trainer leaves out of the loss and the held-out PSNR (the same path as
  `--mask-black`).
- **Sizes.** A mask may be larger or smaller than the photo, but must have
  its aspect (to 1%): it is resized to the working images by
  nearest-neighbour sampling, so it stays binary. It is in the photo's
  orientation after EXIF rotation, the one SfM sees.
- **Every photo needs a mask** with `--masks`. A photo without one, or with
  a mask of another aspect, stops the run before anything is decoded (the
  headers are read), naming the photo, rather than putting the masked
  object back into those frames. A camera mask of another aspect stops it
  the same way.
- **With `--insv` and `--osv`** the masks are of the dual-fisheye frames in
  `<out>/frames` (both lenses side by side; `000050.jpg` has `000050.png`):
  run once with `--steps 0` to cut the frames, mask them, and run again,
  which reuses them. Each lens face takes its part of its frame's mask,
  written to `<out>/face_masks`. A `--camera-mask` holds both lenses too, and
  suits whoever carries the camera.
- **Not with `--equirect`**, whose images are cut from the photos.

### Masking people automatically

`--mask-people MODEL.onnx` makes those masks itself, for the people in the
photos or frames and the backpacks, handbags and suitcases with them. It
takes `--images`, `--video`, `--insv` and `--osv`. It needs a build with the
`people` feature, ONNX Runtime 1.22 or later and an RF-DETR Seg model. None is bundled;
Roboflow's [small one](https://huggingface.co/Roboflow/rf-detr-seg-small)
is Apache-2.0, here as a third party's
[ONNX export](https://huggingface.co/Younicorn/rf-detr-seg-small-ONNX)
(124 MB):

```text
pip install onnxruntime
curl -L -o rf-detr-seg-small.onnx \
    https://huggingface.co/Younicorn/rf-detr-seg-small-ONNX/resolve/main/onnx/model.onnx
export ORT_DYLIB_PATH=$(python3 -c 'import glob, os, onnxruntime as o; print(glob.glob(os.path.dirname(o.__file__) + "/capi/libonnxruntime.so*")[0])')
cargo run --release -p visloc-gsplat-train --features gpu,euroc,people --example gsplat_photos -- \
    --osv VIDEO.OSV --out run --mask-people rf-detr-seg-small.onnx
```

- The masks are in `<out>/people_masks` (black = left out), to look at or
  paint over. A later run reuses those newer than their image; delete the
  folder after changing the model.
- A 2880x1440 frame takes about 3 s on 4 vCPUs: the model looks at each lens
  whole and in four overlapping parts, to find people far away.
- A bag is masked only beside a person, so a shop's stay. Mannequins and
  people on posters may be taken for people, and what else moves with someone
  (a pushchair, a trolley, their shadow or reflection) is not masked.
- `--camera-mask` adds to it. `--masks`, `--flip-mask`, `--equirect`,
  `--equirect-native` and `--back-images` do not combine with it.

## Large photo sets: `--stream-images`

By default every decoded photo stays in memory for SIFT. `--stream-images`
keeps one at a time instead: the photos are scanned for their sizes, written
once as PNGs to `<out>/images`, and each is read back for SIFT and dropped.
Peak memory no longer grows with the number of photos, and the model is
byte-identical to the in-memory run. Streaming decodes each photo twice (the
scan, then the working image) plus one PNG read, so it costs some time on
small sets. It does not combine with `--equirect`.

SIFT then holds one image's scale space per thread, about 7 GB at 3840 px,
which would use up what streaming saved. With `--stream-images` and no
`--sift-threads`, the thread count is the number of scale spaces that fit in
half of the machine's memory (480 bytes per pixel, memory read from
`/proc/meminfo` or `sysctl hw.memsize`, 32 GiB assumed if unreadable), at
least 1 and at most the number of cores. The run logs the choice. On a 32 GB
machine that is 2 threads at 3840 x 3840. Pass `--sift-threads N` to
override it.

## 360° cameras

`--equirect` takes a folder of 2:1 equirectangular
panoramas and cuts each one into its six 90° cube faces, at most
`--max-size` square. The faces then go through the three stages as pinhole
images with their exact focal length held fixed, the six of a panorama as
one rig: one pose per panorama, the faces at its centre
(`--equirect-independent-faces` solves them as separate cameras). Faces of
one panorama are never matched with each other, and `--window` counts
panoramas. `--equirect-native` runs SfM on the panoramas themselves as
equirectangular cameras (COLMAP's `EQUIRECTANGULAR`), at most
`2 x --max-size` wide: several times faster, with fewer points. Either way
training sees the cube faces that see SfM points; a camera mount or selfie
stick below the camera is left out. Panoramas taken from almost the same
spot (slow video) have too little parallax to reconstruct: space the
frames out. Without `--equirect`, a folder
that looks like panoramas gets a warning: 2:1 images whose left and right
edges meet and whose top and bottom rows are poles, or whose metadata says
equirectangular. The pinhole model gives no usable result on them.

`--insv VIDEO.insv` takes an Insta360's raw dual-fisheye frames instead of
panoramas. Each image has the two lenses side by side, front lens on the
left, as ffmpeg's `hstack` of the video's two streams produces.

- **Faces.** Each lens is cut into five 90° faces, at most `--max-size`
  square: one along its axis and four tilted 45° from it. All of them stay
  within 90° of the axis. The cut uses the lens calibration in the video's
  metadata ([insta360_lens.md](insta360_lens.md)).
- **Rig.** A frame's ten faces are solved as one rig. The back lens's pose
  on it starts from a half turn and is refined by the mapper, so nothing is
  stitched; `<out>/back_lens.txt` holds the refined pose. `--window`
  counts frames.
- **Scale.** The video's IMU scales the model to metres (next section).
- **Calibrated lenses.** `--insv-calibrate` reconstructs twice: the first
  run calibrates each lens's optical centre and focal lengths
  (`<out>/lenses.txt`), and the second cuts the faces from the calibrated
  lenses. On two of three walks the camera track came much closer to the
  dataset's, on the third a little further
  ([insta360_lens.md](insta360_lens.md#calibrating-both-lenses)).
  `--insv-lenses lenses.txt` reuses a calibration.
- **Cameras.** The calibration is decoded for the X5; videos from other
  cameras stop with an error. A DJI Osmo 360's `.OSV` goes to `--osv`
  instead, which does the same but leaves the scale out unless
  `--imu VIDEO.OSV` asks for it ([osmo360.md](osmo360.md)).
- **Panoramas instead.** The `insv_stitch` example stitches the two
  lenses into equirectangular frames or video, for `--equirect` or any
  360° viewer, morphing one lens into the other along the seam
  ([insta360_lens.md](insta360_lens.md#stitching)).

`--back-images DIR --back-camera "MODEL W H PARAMS..."` takes a dual
fisheye's two lenses as they are, each through its own calibration, with
no faces cut: `--images` and `--camera` are the front lens's, `DIR` and
`--back-camera` the back lens's.

- **Pairs.** A back photo pairs with the front photo of the same name once
  each folder's common ending is cut off, from the separator (`_`, `-`, `.`
  or a space) that ending starts at: FIORD's `IMG_..._729_fisheye1.png`
  with `IMG_..._729_fisheye2.png`, or the same names in both folders. A
  frame may lack either lens's photo. All photos must have one size.
- **Rig.** A frame's photos are solved as one rig. The back lens starts half
  a turn about the vertical (y) axis, at the front lens's centre, and is
  refined; `<out>/back_lens.txt` holds the refined pose. Both cameras are
  held fixed. To refine them, run each lens alone with `--refine-camera`
  and pass the row its `sparse/0/cameras.txt` holds, without the id. Pairs
  of a frame's two photos are not matched, and `--window` counts frames.
- **Masks.** `--back-camera-mask` is the back lens's `--camera-mask`.
  `--max-angle` holds for both lenses, each about its own axis.
- **Training.** `sparse/0` has both cameras, and `<out>/image_frames.txt`
  groups the images into frames, so `gsplat_train_cuda --holdout N` holds
  out every N-th frame, both its photos.
- **Not with** `--equirect`, `--insv`, `--imu`, `--stream-images` or
  `--refine-camera`.

On two FIORD scenes ([fisheye.md](fisheye.md#both-lenses-as-one-rig)),
with both lenses refined first, the rig gains 0.67 dB of the front lens's
held-out PSNR where the camera turns little, 1.0–1.6 dB from 75° off the
axis, and ties where it turns most. With the factory lenses it loses
0.1–0.3 dB.

## Metric scale from the camera's IMU

SfM leaves the model in arbitrary units. When the photos are frames of a
video and the camera logged its IMU, `--imu FILE` scales the model to
metres right after SfM: sparse/0, the splats and the mesh all come out in
metres (`<out>/port` keeps the mapper's units). It is the per-run
visual-inertial alignment of arXiv 2610.35554 with a rolling-shutter
term, validated on the 50 OverMaps360 walks
([insta360_imu_scale.md](insta360_imu_scale.md); Rust:
`visloc_slam::estimate_imu_scale`).

- **The IMU**: an Insta360 `.insv` (the IMU and frame timestamps in its
  trailer; only the file's end is read), a DJI `.osv` (experimental,
  [osmo360.md](osmo360.md#the-imu-experimental)), or a CSV file
  `time, gx, gy, gz, ax, ay, az` in seconds, rad/s and m/s² (EuRoC's
  `imu0/data.csv` and OverMaps360's `insta360_imu.csv` are recognised by
  their headers).
- **The frames**: each photo's file name must end in its frame number
  (the last run of digits, e.g. ffmpeg's `%06d.jpg`). The frame period and
  the offset to the IMU clock are searched from the gyro against the
  model's rotations. With an `.insv` or `.osv` the search starts from the video's
  frame period, so name the frames by their number in the video (ffmpeg's
  `-frame_pts 1`). With a CSV it starts from the IMU span over the largest
  frame number. `--imu-frame-period S` gives the starting period
  otherwise. With `--equirect` the panoramas are the frames.
- **The output**: the log prints the timing, the rotation residual and the
  scale; `<out>/imu_scale.txt` lists every run. A rotation residual of more
  than a few tenths of a degree means the frames and the IMU do not match
  (wrong numbering, stabilised video).

**From an Insta360 video.** The `.insv` holds the frames, the lens
calibration and the IMU, so it goes in directly (decoded for the X5;
[insta360_lens.md](insta360_lens.md)). With ffmpeg on `PATH`, one command:

```text
gsplat_photos --insv VID.insv --out run
```

- **Frames.** It cuts every `--frame-step`-th frame (default 10, 0.33 s at
  29.97 fps) into `run/frames`, both lenses side by side and named by their
  number in the video. The frames are scaled to the faces' resolution, and a
  later run reuses them.
- **Timing.** The frame timing search starts from the video's frame period,
  from its trailer. Frames 10 apart are well inside the alignment's 1.2 s
  gap limit.
- **Manual cut.** To cut the frames yourself, pass them with `--images`:
  `ffmpeg -i VID.insv -filter_complex "[0:v:0][0:v:1]hstack=inputs=2,select='not(mod(n\,10))'" -fps_mode passthrough -frame_pts 1 -q:v 2 frames/%06d.jpg`.
- **On a CPU.** The defaults suit a GPU: 1600 px faces (the X5's lenses
  resolve about 2,066 px on their axes), up to 8,192 SIFT keypoints, and a
  20-frame matching window. On a CPU, use `--max-size 1024
  --max-keypoints 4096 --window 2`. On the mall walk below (200 frames,
  4 CPU cores, both with `--window 2`):

  | Settings | Peak memory | Time | Faces, points | IMU \|g\| | Scale vs the dataset's |
  | --- | ---: | ---: | --- | --- | ---: |
  | defaults (1600 px, 8,192 keypoints) | 9.5 GB | 2 h 23 min | 2000, 216,788 | 9.78 m/s² | +3.2% |
  | `--max-size 1024 --max-keypoints 4096` | 4.5 GB | 37 min | 2000, 190,451 | 9.80 m/s² | +1.2% |

  The defaults spend 1 h 47 min matching. The default window matches ten
  times as many pairs.

The test run used OverMaps360's walk 0313afa5:

- **Input.** That `.insv` keeps every 10th frame of the recording. The run
  took every 2nd frame of its first 400: 200 frames, 0.67 s apart, 133 s
  and 165 m of walking.
- **Settings.** `--imu-frame-period 0.333683`, because the trailer times the
  full-rate recording; `--max-size 640 --window 2 --cpu`.
- **SfM.** All 2,000 faces registered, with 288,261 points at 0.58 px mean
  reprojection error. It took 23 min on 4 CPU cores and peaked at 9.1 GB,
  with every frame and face in memory as they were then (now the faces go
  to disk as they are cut).
- **IMU.** It found the frame timing (offset 0.266 s, rotation residual
  0.07°) and gave 1.5927 m per SfM unit.
- **Back lens.** The refined pose puts it 3.22 cm behind the front one; the
  calibration says 3.23 cm. On the other walks below it lands 2.1–6.8 cm
  behind, so the offset is only weakly determined.
- **Against the dataset.** Aligned to the dataset's own model over the 143
  frames both have, the run implies 1.0504 m per dataset unit. The dataset's
  model gives 1.0401, over the same frames and over the whole walk (+1.0%).
  The median residual is 15 cm.

Four more walks, each run the same way on its first 400 frames, once
with 640 px lens faces and once with 1024 px (`--max-size`):

| Walk | Scene | Faces registered, 640 / 1024 px | \|g\|, 640 / 1024 px | Gyro bias, rotation residual | Scale vs the dataset's, 640 px | 1024 px |
| --- | --- | ---: | --- | --- | ---: | ---: |
| 0313afa5 | city street | 2000 / 2000 | 9.94 / 9.94 m/s² | 0.10°/s, 0.02° | +1.0% | +1.1% |
| 0c05c38a | temple courtyard | 2000 / 2000 | 9.81 / 9.79 m/s² | 0.11°/s, 0.06° | −2.5% | −1.7% |
| 3b81dbc3 | residential street | 1998 / 1998 | 9.77 / 9.77 m/s² | 0.17°/s, 0.09° | −3.7% | −3.6% |
| 9d2fe9b1 | tropical park | 1987 / 1986 | 9.78 / 9.76 m/s² | 1.80°/s, 0.05° | +1.7% | +1.8% |
| 5bb3848a | shopping mall, indoors | 2000 / 2000 | 9.57 / 9.80 m/s² | 0.08°/s, 0.04° | +12.0% | +1.2% |

The scale columns compare two IMU estimates over the same frames: this
run's, on its own model, against the one on the dataset's model. Both fit
the camera's gyro bias
([insta360_imu_scale.md](insta360_imu_scale.md#gyro-bias)); the rotation
residual is what is left, at 1024 px (within 0.01° of 640 px).

- **SfM.** Every walk reconstructs at both sizes.
- **Outdoors.** One 133 s run of the IMU alignment lands within 4%. 1024 px
  faces move each walk by at most 0.8 points, so outdoors the error is the
  alignment's, not the faces'. The 50-walk study found about 2.5% error at
  1 s frame spacing ([insta360_imu_scale.md](insta360_imu_scale.md));
  longer clips give more runs to average.
- **Indoors.** With 640 px faces the mall is off by 12%, and its fitted
  gravity, 9.57 m/s², marks a weak fit. With 1024 px faces gravity is
  9.80 m/s² and the scale is +1.2%.
- **The park.** Its camera's gyro reads 1.8°/s off. Before the estimator
  fitted that bias, it left a 1.18° rotation residual at both face sizes,
  pulled the frame timing 18 ms off over the clip, and gave a scale 3.3%
  lower.
- **Face size.** In the mall, the first frames at the full 0.33 s spacing
  compare as follows:

  | Faces | Frames | IMU fit | Rotation residual, \|g\| | Scale vs the dataset's |
  | --- | ---: | --- | --- | ---: |
  | 640 px | 100 (33 s) | fails its gravity check | – | – |
  | 1024 px | 100 (33 s) | passes | 0.023°, 9.73 m/s² (the dataset's model: 0.023°) | +5.5% |
  | 1024 px | 200 (66 s) | passes | 0.026°, 9.61 m/s² | +5.3% |

  Keep `--max-size` at its default, 1600, or at least 1024, for metric
  output.
- **Memory.** The lens faces are written to disk as each frame is cut,
  and SIFT reads them back. The SIFT descriptors are kept as COLMAP's
  bytes, a quarter of their f32 size, and are turned into f32 only where
  they are matched. On 4 CPU cores:
  - The mall walk above (200 frames, 1024 px faces) peaks at 4.5 GB in
    37 min, with the same output as with f32 descriptors (7.8 GB).
  - With every frame and face in memory, 200 frames at 1024 px were killed
    at 14 GB on a 15 GB machine.
  - The other four walks, run with f32 descriptors, peaked at 8.7–9.3 GB in
    42–47 min.
- **Warning signs.** Distrust the scale when |g| is more than about
  0.2 m/s² from 9.81, or the rotation residual (after the gyro bias fit) is
  more than a few tenths of a degree.

**Through Insta360 Studio** (not tried here; Studio is the maker's desktop
application). Studio's export drops the IMU, so pass the original `.insv`:

1. In Insta360 Studio, export the clip as a 360° (equirectangular) video
   with FlowState stabilisation, direction lock and horizon levelling off.
   Stabilised frames turn independently of the camera, and the gyro no
   longer matches them.
2. Cut every 10th frame, named by its number in the video:
   `ffmpeg -i export.mp4 -vf "select=not(mod(n\,10))" -fps_mode passthrough -frame_pts 1 frames/%06d.jpg`.
3. `gsplat_photos --images frames --out run --equirect --imu original.insv`.

On 136 frames (67 s) of the same walk, view 0 of lens 0 at 1600 px (the
dataset's perspective views), `gsplat_photos --imu` registered all frames,
found the dataset's frame timing (0.333683 s per frame) and scaled its
model by 6.58. Aligned to the dataset's own model, it implies 1.0402 m per
dataset unit, against 1.0401 from the dataset's model over the whole walk
(1.1 cm median residual).

To train on panoramas that another tool already solved (such as COLMAP
4.1), point `gsplat_train --data <colmap_root>` at the model: for
an `EQUIRECTANGULAR` camera it cuts the same cube faces (`--max-face-size`,
`--min-face-points`, `--faces-dir`), holds out every 8th panorama whole, and
reads `sparse/0` as text or binary.
