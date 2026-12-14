# Scoring a splat at reference poses

The usual held-out score renders each held-out view at the pose the same
pose source gave it. The trainer has fitted the scene to those poses,
errors and all, so the score barely changes with pose quality. A robot that
localizes in the splat, or a simulator that renders where the robot really
is, asks for the view at the **true** pose.

`gsplat_eval --ref-data <root>` scores both:

```bash
cargo run --release -p visloc-gsplat-train --features gpu --example gsplat_eval -- \
  --ply scene.ply --data <dataset> --ref-data <reference> [--save-dir renders]
```

- `<reference>` is a COLMAP model (`sparse/0` or `sparse`) with the same
  image names. Its poses can come from GNSS/INS or motion capture, in any
  frame and scale. The model needs no images.
- One similarity transform, from the reference frame to the splat's, is
  fitted on the camera centres of the **training** views only, so the
  held-out views do not take part in the fit.
- The tool prints that transform's scale and the RMSE of the training camera
  centres after the fit, in reference units. The RMSE is how far the pose
  source's trajectory is from the reference beyond one global similarity.
- For each eval view it prints the usual PSNR / SSIM, then the PSNR / SSIM
  rendered at its reference pose.
- With `--save-dir`, the reference-pose renders are saved as
  `<stem>_ref.png` beside the usual ones.

The library function is `visloc_gsplat_train::reference::map_reference_views`.

## Example: KITTI raw 0018

This is the 199-image, 290 m segment of KITTI raw `2011_09_30_drive_0018`
(left colour camera at half size). Each pose source's splat was trained with
`gsplat_train --steps 7000 --max-gaussians 600000`, and the 25 held-out
views were scored. The reference is the OXTS GPS/INS pose.

| Camera poses from | Trajectory error after one similarity | Usual PSNR | PSNR at reference pose |
| --- | ---: | ---: | ---: |
| OXTS GPS/INS (the reference itself) | – | 18.87 dB | 18.87 dB |
| LiDAR + IMU odometry ([lidar_slam](https://github.com/rsasaki0109/lidar_slam), RKO-LIO) | 0.23 m | 19.47 dB | **15.06 dB** |
| Stereo + IMU (this repo's VI-SLAM) | 0.28 m | 19.50 dB | **14.80 dB** |
| Camera-only SfM (COLMAP 4.2, sequential overlap 20) | 1.8 m | 19.10 dB | **11.36 dB** |
| Camera-only SfM (COLMAP 4.2, sequential overlap 10) | 23 m | 19.03 dB | **8.40 dB** |

- **The usual PSNR does not tell these pose sources apart.** All five
  score about 19 dB, and the reference poses score lowest.
- **At the reference pose the PSNR drops for every other source.** Even the
  0.23 m LiDAR trajectory loses 4.4 dB.
- The OXTS reference has errors of its own, so part of each drop is the
  reference's error, not the pose source's.
- The study is one segment and one run per source. Its scripts and its write-up are in lidar_slam's
  `docs/readme-media.md`.

## Pose refinement during training does not close the gap

`gsplat_train --pose-lr <lr>` refines each training view's pose with Adam
while it trains, and writes the refined poses to `<out>.images.txt`. The
pose gradient comes only through the projected means. The held-out views
keep their input poses.

On GPS/INS poses with added noise (0.3 m, 1 degree; 3,000 steps), the
refinement moves the training poses back part of the way:

| Training poses | Position RMSE | Rotation error |
| --- | ---: | ---: |
| With noise | 0.51 m | 1.61 deg |
| Refined, `--pose-lr 1e-3` | 0.44 m | 1.09 deg |
| Refined, `--pose-lr 3e-4` | 0.39 m | 1.43 deg |

On the KITTI 0018 pose sources above (`--pose-lr 1e-3`, 7,000 steps), it
does not fix them:

| Camera poses from | Trajectory error, before -> after | PSNR at reference pose, before -> after |
| --- | ---: | ---: |
| LiDAR + IMU odometry | 0.23 -> 0.37 m | 15.06 -> 14.66 dB |
| Camera-only SfM, overlap 20 | 1.83 -> 1.89 m | 11.36 -> 11.57 dB |
| Camera-only SfM, overlap 10 | 23.05 -> 23.01 m | 8.40 -> 8.43 dB |

- Small, local pose errors shrink a little.
- The SfM trajectories' scale jumps stay. Refinement does not change their
  PSNR at the reference pose.
- The LiDAR trajectory gets slightly worse.
- These are one run each.

