# Smoke: SubT-MRS SmokeRoom

How the field VIO copes with smoke, on a real recording: the SubT-MRS
[SmokeRoom](https://superodometry.com/datasets) sequence (Zhao et al.,
CVPR 2024). A small ground robot drives 107 m in 419 s (up to 0.56 m/s)
through a hall that fills with smoke. It carries a wide-angle RGB camera
(24.5 Hz), an IMU (200 Hz) and a thermal camera (not used). The ground
truth is the dataset's LiDAR-inertial trajectory.

## Setup

- `scripts/subt_mrs_to_euroc.py` remaps the MEI camera to a 640x480
  pinhole (f = 300 px), converts it to grayscale, and blacks out the
  bottom 110 rows, where the robot's own body is.
- The VIO is mono + IMU: `basalt_euroc_vio_demo --mono --static-hold` with
  `configs/basalt/variants/field/field_config_loose_klt.json`.
- Error is the position error after a rigid fit over 100-220 s. That is
  the first stretch with motion, still in clear air. The robot stands still
  for the first 100 s. The table gives the median per 20 s.

## The smoke

- **0-220 s, clear air:** image contrast (grey-level std) 50-55.
- **220-300 s, smoke rolls in:** contrast 25-35. Corners still detected,
  but many sit on the moving smoke.
- **about 300-311 s, white-out:** the frame is a uniform grey (frame 7500
  at 305 s). Fewer than 25 corners per frame.
- **311-420 s, it thins out:** the scene comes back.

## Results

| Setting | clear (120-220 s) | smoke (220-300 s) | after white-out (320-420 s) | ATE |
|---|---|---|---|---|
| no motion prior | 0.06 m | 0.4-1.1 m | **diverges** (60-160 m) | 60 m |
| `--velocity-prior-sigma 0.5` | 0.06 m | 0.4-6.0 m | 2.4-5.7 m | 3.1 m |
| `--velocity-prior-sigma 2.0 --velocity-prior-max-obs 100 --velocity-prior-starved-sigma 0.5` | 0.05 m | 0.3-5.4 m | 1.3-6.2 m | 3.0 m |
| `--speed-limit 0.8` | 0.06 m | 0.4-1.1 m | 8.4-11.6 m | 4.4 m |
| **`--speed-limit 0.7 --speed-limit-sigma 0.05`** | 0.06 m | 0.4-1.0 m | 3.6-5.1 m | **2.1 m** |

- **Clear air: about 6 cm.** The setup itself is sound.
- **Thin smoke: it holds.** The error grows to about 1 m over 80 s of
  smoke, but tracking continues.
- **The white-out breaks it.** With nothing to see for about 10 s, the
  plain VIO diverges and does not recover when the smoke clears.
- **A motion model bounds it.** A speed limit near the platform's top
  speed (0.7 m/s here) keeps the IMU from running away in the white-out:
  2.1 m over 107 m, with no divergence. The error from the white-out (about
  4 m) stays, since the VIO has nothing to correct it with afterwards.
- A zero-velocity prior also prevents the divergence, but it pulls a
  robot moving at 0.5 m/s towards standing still, which costs accuracy in
  the thin smoke.

## What this means

- Visual-inertial odometry handles thin smoke.
- Thick smoke that blanks the camera for seconds needs a motion model
  (a speed limit is the least intrusive one) to avoid diverging. Even then
  it costs metres.
- For a platform that must work inside thick smoke, radar or thermal is the
  right sensor. SubT-MRS records thermal too; using it is not implemented.
- Dust is not tested: no public visual-inertial dataset with dust and
  ground truth was found yet.

## Reproduce

```bash
python3 scripts/subt_mrs_to_euroc.py --zip SubT_MRS_Hawkins_Smoke_Handheld.zip \
    --intrinsics intrinsics.yaml --extrinsics extrinsics.yaml \
    --ground-truth SubT_MRS_Smoke_Room/integrated_odom/odometry_data.csv \
    --mask-bottom 110 --out smoke_room
basalt_euroc_vio_demo --euroc-dir smoke_room --calibration smoke_room/calibration.json \
    --config configs/basalt/variants/field/field_config_loose_klt.json \
    --out-dir out --mono --static-hold --speed-limit 0.7 --speed-limit-sigma 0.05
python3 scripts/fomo_eval.py --sequence smoke_room --estimate out/trajectory.tum
```
