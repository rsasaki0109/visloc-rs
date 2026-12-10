# Smoke: SubT-MRS SmokeRoom

How the field VIO copes with smoke, on a real recording: the SubT-MRS
[SmokeRoom](https://superodometry.com/datasets) sequence (Zhao et al.,
CVPR 2024). A small ground robot drives 107 m in 419 s (up to 0.56 m/s)
through a hall that fills with smoke. It carries a wide-angle RGB camera
(24.5 Hz), an IMU (200 Hz) and a thermal camera (640x512, 30 Hz; see
[Thermal](#thermal) below). The ground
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
  right sensor in principle. Thermal alone is worse than RGB on this
  recording, but RGB + thermal beats RGB alone (0.45 m against 2.1 m);
  see below.
- Dust is not tested: no public visual-inertial dataset with dust and
  ground truth was found yet.

## Thermal

The same VIO on the thermal camera instead (`subt_mrs_to_euroc.py --camera
thermal`: undistorted, 16 bit tone-mapped to 8 bit, mono + IMU, same
config).

| Thermal image | clear (120-220 s) | 220-240 s | ATE | ATE with `--speed-limit 0.7` |
|---|---|---|---|---|
| tone-mapped only | about 0.3 m | diverges | 52 m | 8.3 m |
| + CLAHE | 0.06-0.09 m | 5.3 m | 24 m | 13 m |
| + flat-field + CLAHE (`scripts/thermal_flat_field.py`) | 0.16-0.22 m | 5.6 m | **9.2 m** | 9.1 m |
| RGB (for comparison) | 0.06 m | 0.4-1.0 m | 60 m | **2.1 m** |

- **Thermal does not see a white-out,** but it fails earlier: at 220 s the
  robot enters the room, where everything is at room temperature. The
  thermal image is then a dim, noisy picture with little structure.
- **The camera has a fixed pattern** (per-pixel noise and round blobs)
  that the tracker follows instead of the scene. The VIO then thinks the
  robot is nearly still: 0.04-0.25 m/s estimated against 0.5 m/s true at
  230-260 s. Subtracting the pattern (flat-field) removes the blobs and cuts
  the ATE from 24 m to 9 m, and the VIO recovers after the room (3 m error at the
  end instead of 60 m). It does not fix the room itself.
- The thermal camera's narrower field of view (about 78° against 93° for
  the remapped RGB) and the robot driving straight down an aisle add to
  it: the features near the image center barely move.
- **Thermal alone:** RGB with a speed limit (2.1 m) beats every thermal
  setting. Thermal is not an automatic fix for smoke; it trades smoke for
  low thermal contrast indoors.

## RGB + thermal

Both cameras in one VIO: RGB as cam0, thermal as cam1, one IMU.

- `scripts/pair_cameras_euroc.py` pairs each RGB frame with the nearest
  thermal frame (median 8 ms, at most 19 ms apart; the cameras run at
  24.5 and 30 Hz) into a two-camera sequence.
- `configs/basalt/variants/field/field_config_rgb_thermal.json`: the field
  config plus the multi-camera keys. Each camera detects and tracks its own
  corners, and landmarks can live in either camera. Two new keys:
  - `config.optical_flow_matching_guess_type: "NONE"` turns off the stereo
    match from cam0 into cam1. A KLT match from an RGB patch into a
    thermal image is meaningless.
  - `config.vio_obs_std_dev_per_camera: [0.5, 2.0]` gives the thermal
    observations a 2 px standard deviation instead of 0.5 px, so the
    noisier camera counts for less.
- The thermal images are blurred (`thermal_flat_field.py --blur 5`). In the
  corridors the thermal walls are blank, and the corners land on what is
  left of the fixed pattern. Those corners do not move while the robot
  drives at 0.5 m/s (median optical flow 0.2 px against 5-18 px in RGB,
  checked with OpenCV), and they pull the estimated speed down. A blur
  leaves only real structure: the share of corners that stay put drops from
  about 70 % to about 10 % (sigma 3).

| Setting | clear (120-220 s) | smoke (220-300 s) | after (320-420 s) | ATE |
|---|---|---|---|---|
| RGB only, speed limit 0.7 | 0.05-0.07 m | 0.4-1.0 m | 4.7-5.1 m | 2.1 m |
| thermal only, flat-field | 0.16-0.6 m | 5.6-25 m | 3-18 m | 9.2 m |
| RGB + thermal, with RGB-to-thermal matching | 0.03-0.05 m | 0.3-8.1 m | 3.4-15 m | 6.1 m |
| RGB + thermal, no cross matching | 0.03-0.06 m | 0.7-8.4 m | 4.2-9.7 m | 4.4 m |
| + thermal blurred (sigma 5) | 0.18-0.22 m | 0.8-2.7 m | 1.2-3.5 m | 1.4 m |
| **+ thermal at 2 px std (the config)** | 0.10-0.11 m | 0.7-1.4 m | 0.5-1.3 m | **0.45 m** |

### Is it robust?

One run of one recording can be lucky: neighbouring settings scatter
(thermal blur 8 at 2 px: 16 m; no blur at 1 px: diverges). So each
setting was also run from three later start times (10, 25 and 40 s; the
robot stands still for the first 100 s, so the scene is the same, but the
start-up differs):

| Setting | start 0 s | 10 s | 25 s | 40 s |
|---|---|---|---|---|
| RGB only, speed limit 0.7 | 2.13 m | 3.07 m | 0.91 m | 1.37 m |
| RGB + thermal blur 5, one std | 1.44 m | 2.51 m | 1.63 m | 1.34 m |
| **RGB + thermal blur 5, thermal 2 px** | **0.45 m** | **0.43 m** | **0.55 m** | **0.46 m** |
| RGB + thermal blur 3, thermal 2 px | 0.72 m | 0.42 m | 0.42 m | 0.66 m |

- **The config is consistent: 0.43-0.55 m in all four runs,** against
  0.9-3.1 m for RGB alone. It needs no speed limit.
- **Clear air costs a little:** 0.10 m instead of 0.06 m for RGB alone.
- **Thermal alone with the same blur diverges;** the blur is only useful
  next to RGB.
- This is still one 7-minute recording. Other thermal cameras have other
  fixed patterns, so the blur and the 2 px are a starting point, not a
  tuned setting.

### Can the 2 px be learnt?

`config.vio_obs_std_dev_adaptive_max` (opt-in, `EstimatorConfig::adaptive_stddev_max`)
sets each camera's standard deviation from the median reprojection error
of its observations in the solved window, as a running average.

- **Absolute residuals underestimate the noise.** After the solve, RGB
  fits to about 0.15 px and thermal to about 0.5 px, both below the
  configured values (the window fits its own observations). Used as a
  floor, the result is identical to the fixed config; used directly, the
  thermal counts too much (1.1-1.8 m on SmokeRoom).
- **So the option uses ratios.** The best-fitting camera keeps its
  configured value, the others are scaled by their residual ratio, up to
  the cap. Thermal settles around 1.2-3.2 px (median near 2), and rises
  towards RGB in the white-out, as intended.
- **It is still worse than the fixed 2 px:**

| Start | fixed 0.5 / 2.0 px | learnt, from 0.5 / 0.5 px |
|---|---:|---:|
| SmokeRoom 0 s | 0.45 m | 2.04 m |
| SmokeRoom 10 s | 0.43 m | 1.01 m |
| SmokeRoom 25 s | 0.55 m | 0.83 m |
| SmokeRoom 40 s | 0.46 m | 2.12 m |
| FlashLight | 0.47 m | 0.49 m |

- **Why:** what makes thermal harmful here is corners that stay put on
  the fixed pattern (see above). Those fit a slow-moving estimate well, so
  their residuals stay small; the residual does not see the failure. And
  the weight moving from frame to frame adds noise of its own.
- The option stays off. A fixed ratio, set once per camera pair, is the
  better choice on these recordings.

### Cost

On two cores (`taskset -c 0-1`, serial replay, FlashLight), the second
camera adds 3.4 ms per frame: 13.3 ms against 9.9 ms for RGB alone
(frontend 5.8 against 3.3 ms, estimator 7.5 against 6.6 ms). The frame
period at 24.5 Hz is 41 ms, so the pair still runs at about 3x real time.

## Second recording: FlashLight

Does the RGB + thermal config hold on a recording it was not tuned on?
SubT-MRS FlashLight is the same sensor rig, carried 156 m in 271 s (up to
0.87 m/s) through dim halls with changing light and people walking in
front of the cameras. It has no smoke and no standing start. The thermal
camera's bottom 100 rows are masked (the robot's own warm body).

| Setting | ATE |
|---|---|
| RGB only (no speed limit: the platform goes faster than 0.7 m/s) | 0.44 m |
| thermal only, flat-field | diverges |
| RGB + thermal, the config (thermal blur 5, 2 px) | 0.47 m |
| RGB + thermal, one std for both | 0.39 m |

- **The fusion does no harm where RGB copes:** within 0.1 m of RGB alone
  in every 20 s bin.
- **Thermal alone fails** here too: the hot people dominate the image and
  the rest is dim.
- So on these two recordings the pair is never clearly worse than RGB, and
  much better in smoke. That is two recordings from one rig, not a general
  result.

## With loop closure

`basalt_euroc_online_slam_demo` with `field_slam_config.json` (plus the
RGB + thermal keys for the pair) and `--match-top-k 15 --optimize-every-k
100 --periodic-iterations 4`. Online trajectory (causal), ATE SE(3):

| Recording | RGB only: VIO | RGB only: + loops | RGB + thermal: VIO | RGB + thermal: + loops |
|---|---|---|---|---|
| SmokeRoom | 1.21 m | 1.26 m (1 m gate: 1.22 m) | 0.40 m | 0.38 m (**1 m gate: 0.22 m**) |
| FlashLight | 0.49 m | 0.16 m | 0.46 m | **0.16 m** |

- **The mapper must use the RGB camera only** (`--mapper-cam0-only`,
  new). Otherwise it treats RGB + thermal as a stereo pair and matches
  across them: loops then make FlashLight worse (0.46 -> 0.53 m) instead
  of better.
- **FlashLight:** loops cut the error 3x, the same with or without thermal.
- **SmokeRoom:** loops cannot undo the white-out drift of RGB alone; the
  pair avoids that drift, so it ends at 0.38 m against 1.26 m.
- RGB only on SmokeRoom: `--mono --static-hold --speed-limit 0.7
  --speed-limit-sigma 0.05`; the pair: `--static-hold --mapper-cam0-only`.

### Loops while standing still

SmokeRoom starts and ends with the robot standing still. Every keyframe of
those spans matches every other one, and the mapper accepts them all as
loops: 10,245 loop pairs, and one global optimization of 115 s (FlashLight,
which never stops: 618 pairs, at most 10 s). `--loop-min-travelled-m M`
(an existing gate) rejects loops between keyframes less than M metres
apart along the map path:

| Run | no gate | 1 m | 5 m |
|---|---|---|---|
| SmokeRoom, RGB + thermal | 0.38 m, 10,245 loops, 115 s | **0.22 m**, 1,329 loops, 28 s | 0.37 m, 837 loops, 19 s |
| SmokeRoom, RGB only | 1.26 m, 10,305 loops | 1.22 m, 1,255 loops | 1.98 m |
| FlashLight, RGB + thermal | 0.16 m, 618 loops | 0.16 m, 500 loops | 0.36 m |
| EuRoC MH_03 / V1_02 (stereo) | 0.023 / 0.012 m | 0.022 / 0.012 m | |

(m = online ATE, s = slowest global optimization.)

- **1 m removes the standing-still loops and keeps the real ones:** never
  worse, and the RGB + thermal SmokeRoom error drops from 0.38 to 0.22 m.
  The RGB-only SmokeRoom run also finishes in 444 s instead of 1,374 s.
- **5 m is too much:** it also drops short real loops (FlashLight 0.16 ->
  0.36 m).
- Use `--loop-min-travelled-m 1` on a platform that stands still for long.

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

# thermal
python3 scripts/subt_mrs_to_euroc.py --camera thermal ... --out smoke_room_thermal
python3 scripts/thermal_flat_field.py --src smoke_room_thermal --dst th_ff --from-frame 3000

# RGB + thermal
python3 scripts/thermal_flat_field.py --src smoke_room_thermal --dst th_ffb5 --from-frame 3000 --blur 5
python3 scripts/pair_cameras_euroc.py --cam0 smoke_room --cam1 th_ffb5 --out fused
# FlashLight: same, with --mask-bottom 100 for thermal_flat_field.py
basalt_euroc_vio_demo --euroc-dir fused --calibration fused/calibration.json \
    --config configs/basalt/variants/field/field_config_rgb_thermal.json \
    --out-dir out --static-hold
```
