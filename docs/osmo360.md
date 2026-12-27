# DJI Osmo 360: `.OSV` videos

`gsplat_photos --osv VIDEO.OSV` reconstructs a DJI Osmo 360 video from its
raw dual-fisheye frames, with no DJI Studio export in between: the same
faces, rig and options as an Insta360's `--insv`
([photos_to_splat.md](photos_to_splat.md#360-cameras)). This page records
what is read from the file and how it was checked. Code: `visloc_io::osv`
(the file) and `visloc_gsplat_train::dual_fisheye` (the lens model).

```text
gsplat_photos --osv VIDEO.OSV --out run --frame-step 25
```

`--frame-step` counts video frames: 25 keeps 4 a second of a 100 fps video.
ffmpeg decodes both lens streams from the start of the video, which takes a
while on a CPU. `--osv-calibrate` and `--osv-lenses` are `--insv-calibrate`
and `--insv-lenses`.

**Tested on one recording** (one camera, firmware 10.00.25.29, 1920 px per
lens at 100 fps, handheld through a shopping mall), from a
[public dataset](https://huggingface.co/datasets/SamuelLDX/osmo360-lidar-preview)
whose licence is only given as "other"; nothing from it is in the
repository. The 6K and 8K modes and the Avata 360, whose metadata is numbered
differently, are untested.

## What is in the file

DJI does not document the format. The field numbers are the ones that
[OpenOSV](https://github.com/Kemerd/OpenOSV) (Apache-2.0),
[osvcut](https://github.com/ezshrimps/osvcut) (Apache-2.0) and
[PanoForge](https://github.com/undg/PanoForge) (MIT) worked out; no code of
theirs is used. The `.OSV` is an MP4 with two HEVC streams, one per lens, and
a `djmd` track holding one protobuf message per video frame:

| Field | Meaning |
| --- | --- |
| `1.1.10` | Camera name (message 0 only) |
| `2.6.1`, `2.6.2` | Calibration of the first and second stream's lens (message 0 only); `3`/`4` and `11`/`12` are further sets, used where these are zeroed |
| `2.7.1` | Lens Protection Mode (0: bare lenses) |
| `3.1.2` | Frame timestamp, µs |
| `3.2.9` | The camera's attitude at the frame, `w x y z` |
| `3.2.10` | Accelerometer at the frame, g (fields 2, 3, 4) |
| `3.3.2.1` | A batch of attitudes (field 3) from a timestamp (field 1, µs, wrapping at 2³²) |

## The lens

A calibration holds `fx fy cx cy` (fields 1–4), `k1..k4` (5–8), `k5` (15),
the image size (10, 11: 3840 square) and the lens's rotation on the camera
(28). A ray `θ` off the axis lands `f θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸ +
k5 θ¹⁰)` from the centre. Without `k5` the radius would turn back at about
88°. The file also has two small tangential terms (20), which are not used.

**From calibration pixels to the video's.** The sources disagree: the lens
image is the calibration's scaled by `W / 3840` (osvcut, on 4K and 8K), or
`W / 3776` (OpenOSV, on 6K), 1.7% larger. Forty frames of the test recording
were reconstructed with `W / 3840` and the lenses then refined
(`--osv-calibrate`'s calibration):

| | First lens | Second lens |
| --- | ---: | ---: |
| Focal length against `W / 3840` (`W / 3776` would give 1.017) | 0.9991 | 0.9984 |
| Optical centre moved (px of 3840) | (+0.5, −1.4) | (+0.7, +0.1) |

So `W / 3840` it is, at 1920 px. A 6K video may differ; use
`--osv-calibrate` there, which refines the focal lengths.

**The rig.** All 400 faces of the forty frames registered. The mapper starts
the second lens half a turn from the first and moved it to 1.277° past that;
the factory rotations, which it was not given, say 1.248°.

If the video was recorded with a Lens Protection Mode on, the log says so: the
calibration is the bare lenses', so `--osv-calibrate` is advised.

## The IMU (experimental)

`--osv` alone leaves the model in arbitrary units. `--imu VIDEO.OSV` with it
(or with `--equirect` on an export of the same video) scales it to metres as
an `.insv`'s IMU does ([insta360_imu_scale.md](insta360_imu_scale.md)), but
from less:

- **No raw gyro was found.** The angular velocity is taken between the
  successive attitudes, 993 a second.
- **The accelerometer has one sample per video frame**: 100 Hz here, so
  presumably 30 Hz in a 30 fps video.
- **Clocks.** A batch's attitudes are 1006.54 µs apart. The frame's own
  attitude is one of them, which places the batches on the frames' clock.

On the test recording, every 25th frame over 40 s (160 frames, a 61 m walk;
1,600 of 1,600 faces registered):

| Frames | Scale (m per unit) | \|g\| (m/s²) | Rotation residual |
| --- | ---: | ---: | ---: |
| All 40 s | 4.108 | 9.80 | 0.025° |
| First 10 s | 4.132 | 9.88 | 0.024° |
| 10–20 s | 4.088 | 9.70 | 0.019° |
| 20–30 s | 4.076 | 9.87 | 0.020° |
| 30–40 s | 4.126 | 9.77 | 0.023° |

The timing search puts the frames 2 ms after their timestamps. Three
separate reconstructions make the path over the first 10 s 13.23, 13.24 and
13.03 m long, the last at the lowest settings. Keeping only every second,
third or fourth accelerometer sample (50, 33, 25 Hz) moved the scale of the
first 10 s by at most 0.8%.

**The scale's accuracy is not known**: the recording has no ground truth. It
is opt-in until it has been compared with a known length.

## Without a GPU

The faces are plain pinhole images, so the CPU trainer
([gsplat_cpu_trainer.md](gsplat_cpu_trainer.md)) takes them as they are:

```text
gsplat_photos --osv VIDEO.OSV --out run --frame-step 25 --steps 0 --cpu --max-size 640
gsplat_cpu_train --data run --strategy brush --steps 7000 --max-gaussians 400000 --out run/scene.ply
```

On the forty frames above (10 s, 400 faces of 640 px, SfM with `--window 4
--max-keypoints 2500 --exhaustive-max 0`) and 4 vCPUs, SfM took 3.8 minutes
and training 28 minutes, to 397,595 gaussians, at 25.87 dB on the held-out
faces (every eighth; the other faces of its frame are trained on). The faces
that look down at the person holding the camera, who moves with it and
cannot be fitted, are at 20.33 dB, the others at 25.69–30.54.

## Leaving people out

Run once with `--steps 0`, which leaves the dual-fisheye frames in
`run/frames`, make a mask of the people for each with any segmenter (black =
left out, both lenses side by side as in the frame), and run again with it.
`--camera-mask` adds one mask for every frame, for whoever holds the camera
([photos_to_splat.md](photos_to_splat.md)):

```text
gsplat_photos --osv VIDEO.OSV --out run --frame-step 25 --steps 0 --cpu --max-size 640 \
    --masks people --camera-mask holder.png
gsplat_cpu_train --data run --alpha-mask --strategy brush --steps 7000 --max-gaussians 400000 --out run/scene.ply
```

On the same forty frames, masked by an off-the-shelf COCO segmenter's
"person" class and a camera mask drawn from where it found one in 40% of the
frames, all 400 faces still register, with 24% of the keypoints dropped, and
training takes 23 minutes. PSNR of the held-out faces:

| Pixels | No masks | Masks |
| --- | ---: | ---: |
| All | 25.87 | – |
| Those the masks keep | 29.16 | 29.29 |

So the gain is not in the static scene, which was as good without masks, but
in what the people hid: their ghosts are gone, with the floor in their place,
blurred where few frames saw it. What the masks miss stays: the suitcase and
bags of masked passers-by float on their own, so mask those too.

`--mask-people MODEL.onnx` does that by itself
([setup](photos_to_splat.md#masking-people-automatically)): in place of `--masks` and
`--camera-mask` above, it masks the people and the bags with them in every
frame, in 166 s for the forty. All 400 faces register, with 11% of the
keypoints dropped, and the passers-by, their suitcase and their bag are gone.
A smudge stays on the floor where the person holding the camera hid it. PSNR of the
held-out faces, one run each, on the pixels both sets of masks keep:

| Masks | PSNR |
| --- | ---: |
| None | 29.25 |
| Person class and camera mask | 29.49 |
| `--mask-people` | 29.63 |
