# One VIO config for the field? Five datasets, five configs

Measured 2026-11-29/30. Every environment tested in this series, run with
the same five candidate configs, to see which of the new options hold up
everywhere and which are environment-specific.

| Dataset | Environment | Sensors used | Runs | Doc |
|---|---|---|---:|---|
| EuRoC | indoor drone (machine hall, Vicon room) | stereo + IMU | 5 (MH_01/03/05, V1_02, V2_03) | (repo benchmarks) |
| FoMo | boreal forest trail, four seasons + night/rain | stereo + IMU | 5 (blue loop) | [fomo_forest.md](fomo_forest.md) |
| UZH-FPV | racing drone, indoor hangar + outdoor field | stereo + IMU (IMU-chosen yaw calibration) | 16 | [uzh_fpv_drone_racing.md](uzh_fpv_drone_racing.md) |
| 4Seasons | car in a 3-level parking garage (indoor/outdoor) | stereo + 2 kHz IMU | 3 (parking_garage_1-3) | below |
| AQUALOC | ROV: harbor and a 390 m deep wreck | mono + IMU + pressure depth | 13 | [aqualoc_underwater.md](aqualoc_underwater.md) |
| SubT-MRS | ground robot through a smoke-filled hall | mono + IMU; RGB + thermal + IMU | 1 | [smoke_subt_mrs.md](smoke_subt_mrs.md) |

## Gallery

Each GIF shows the recommended setup running on one environment. On the
left is the camera image, with the points tracked in that frame: orange for
new tracks, shading to teal for tracks that have lived about 30 frames. On
the right, the estimate (blue) grows against the ground truth (grey), both
aligned by a rigid fit over the whole run. Where loop closure helps
(forest, drones, harbor), the online VI-SLAM output of the same run is drawn
in magenta, and the blue is that run's VIO. Made with
`scripts/make_field_vio_gif.py`.

| | |
|---|---|
| ![Boreal forest in January snow](assets/field/fomo_winter.gif) | ![Same forest at night, in rain](assets/field/fomo_night.gif) |
| ![Racing drone, UZH-FPV](assets/field/fpv_racing.gif) | ![Indoor drone, EuRoC V2_03](assets/field/euroc_v203.gif) |
| ![Car in a 3-level parking garage](assets/field/parking_garage.gif) | ![ROV in a murky harbor](assets/field/harbor.gif) |
| ![ROV over a wreck 390 m deep](assets/field/deep_wreck.gif) | |

What the tracks show:

- **Snowfield:** tracks on the bare snow die young (orange), and only
  the tree line keeps long-lived (teal) tracks.
- **Night:** nearly nothing survives. The median track lives one frame and
  only 1% reach five frames (snowfield: 9%), with many points on image
  noise in the dark sky. The VIO gets through on the IMU and those short
  tracks (2.6 m over 583 m).
- **Deep wreck:** the sediment cloud on the right half carries only young
  tracks. Long-lived tracks stay on the gravel.

## The configs

All start from Basalt's EuRoC config (`fomo_config_baseline.json`):

| Name | Pyramid | KLT check | Static start (+ `--static-hold`) | Outlier filter |
|---|---:|---:|---|---|
| base | 3 | 0.2 px | - | - |
| l4_static | 4 | 0.2 px | yes | - |
| **l4_static_filt** = `configs/basalt/variants/field/field_config.json` | 4 | 0.2 px | yes | 2 px |
| forest_static | 4 | 0.5 px | yes | - |
| forest_static_filt = `field_config_loose_klt.json` | 4 | 0.5 px | yes | 2 px |

- **Static start:** `vio_init_accel_average_s` 0.5 and
  `vio_init_static_bias`, with `basalt_euroc_vio_demo --static-hold`.
- **Outlier filter:** Basalt's `filterOutliers` (`vio_filter_outliers`,
  `vio_outlier_threshold` 2.0).
- **AQUALOC runs:** always `--mono --depth-csv`.

## Results

Mean ATE SE(3) in metres over the non-diverged runs. "r" is the geometric
mean, over runs, of the ratio to the best of the five configs on that run
(1.00 = always best). "div" counts diverged runs (ATE in the kilometres, or
`window LM: NonFinite`).

| Dataset | base | l4_static | **l4_static_filt** | forest_static | forest_static_filt |
|---|---|---|---|---|---|
| EuRoC (5) | 0.098, r1.33 | 0.093, r1.40 | 0.098, r1.43 | 0.079, r1.33 | **0.071, r1.10** |
| FoMo (5) | 2.51, r1.56 | 1.63, r1.24 | 1.61, r1.24 | 1.62, r1.21 | **1.59, r1.20** |
| UZH-FPV (16) | **0.33, r1.13, 1 div** | 0.35, r1.19 | 0.36, r1.19 | 0.35, r1.15 | 0.35, r1.14 |
| 4Seasons (3) | 1.59, r2.21 | 1.71, r2.36 | **0.73, r1.02** | 1.57, r2.18 | 0.75, r1.05 |
| AQUALOC (13) | 0.96, r1.71, 2 div | 0.81, r1.38, 1 div | **0.70, r1.20, 1 div** | 1.02, r1.81, 2 div | 0.43, r1.23, 3 div |
| **All 42** | r1.42, 3 div | r1.34, 1 div | **r1.21, 1 div** | r1.40, 2 div | **r1.16**, 3 div |

## What holds everywhere

1. **The outlier filter is the biggest general win.**
   - In the 4Seasons parking garage it more than halves the error
     (1.59 -> 0.73 m, on 0.74-1.04 km drives). Cars, pillars and
     reflections there make landmarks that do not fit the motion.
   - At AQUALOC's deep site it removes the landmarks on drifting sediment
     clouds.
   - Elsewhere it costs almost nothing (EuRoC with the loose KLT check:
     0.079 -> 0.071 m).
   - It is off in Basalt's EuRoC config.
2. **KLT pyramid 4 plus the static start removes the land/air
   divergences.** No EuRoC, FoMo, UZH-FPV or 4Seasons run diverges with
   them. The baseline loses UZH-FPV outdoor_45_1, and is 3x worse on FoMo's
   snowfield and night (4.8 / 4.1 m -> 1.4-2.3 / 1.7-2.8 m).
3. **The static start is safe now that it checks for rest.**
   `vio_init_static_bias` used to turn a moving vehicle's motion into bias
   (AQUALOC's ROVs are moving at the first frame; archaeo_06 and harbor_07
   diverged). It now applies only when the last 0.5 s of IMU before the
   first frame is at rest (gyro < 0.1 rad/s, |a| std < 0.3 m/s^2).
   Otherwise it logs `init_static_bias: IMU not at rest` and starts the
   biases at zero.
4. **A fast IMU no longer breaks the static start.** At 2 kHz (4Seasons),
   0.5 s of IMU before the first frame overflowed the estimator's
   300-sample input queue (`ImuInputFull`). The first frame now hands it
   only the newest queue-full; none of the earlier samples are integrated
   anyway.

## What depends on the environment

- **KLT check (0.2 vs 0.5 px).** The looser check is better on land and in
  the air: EuRoC 0.098 -> 0.071 m, FoMo's snowfield, UZH-FPV. Under water
  it is worse: it diverges 3 times against 1, because it lets particle and
  cloud tracks through. Use `field_config_loose_klt.json` on land and in
  the air, and `field_config.json` (0.2 px) under water.
- **Depth prior:** where a pressure sensor exists (`--depth-csv`).
- **Stereo self-calibration:** where the published stereo rotation is off
  (UZH-FPV, FoMo). That is a calibration fix, not a config.
- **UZH-FPV slightly prefers no static start** (0.33 vs 0.35 m), except
  on outdoor_45_1, where the baseline diverges. The static start's value
  there is robustness, not accuracy.
- **FoMo summer and October prefer the baseline** (1.22 / 0.68 m against
  1.43-1.49 / 0.86-0.90 m), as in fomo_forest.md. Snow and night prefer the
  field configs by 2-3x.

## archaeo_02, solved with a slow-vehicle prior

AQUALOC archaeo_02 diverged with all five configs, and even
`aqualoc_config.json` only held it to 3.09 m. The run is already wrong at
the start: it passes 1 m/s within a second, on an ROV that averages
0.09 m/s. `--velocity-prior-sigma 0.5` (a weak zero-velocity factor on
every frame) fixes it: archaeo_02 drops to 0.68-1.07 m, harbor_07 from
2.37 to 0.21 m, and the AQUALOC mean from 0.94 to 0.54 m, with no
divergence (aqualoc_underwater.md).

## Recommendation

| Platform | Config | Flags |
|---|---|---|
| Ground or air, stereo + IMU | `configs/basalt/variants/field/field_config_loose_klt.json` (VIO), or `field_slam_config.json` with `basalt_euroc_online_slam_demo` for loop closure (not in look-alike garages) | `--static-hold` |
| Under water, mono + IMU + depth | the same `field_config_loose_klt.json` | `--mono --static-hold --depth-csv FILE --velocity-prior-sigma 0.5` |
| Unknown | `configs/basalt/variants/field/field_config.json` | `--static-hold` |

One config file now covers all five environments, tuned on these
datasets with some runs held out. Each platform still needs its own
flags: under water the mono camera, the depth sensor and the slow-vehicle
motion model; loop closure uses `field_slam_config.json`.
Across the 42 runs nothing diverges with that combination. On AQUALOC,
including four held-out deep-site runs, the mean is 0.87 m over 17 runs.
A two-strength prior scored better on the 13 tuning runs (0.49 m) but did
not hold up on the held-out ones (aqualoc_underwater.md).

## 4Seasons parking garage

`scripts/fourseasons_to_euroc.py` converts a 4Seasons recording:
- **Images:** the rectified ("undistorted") stereo pair, linked as-is
  (800x400, 30 cm baseline).
- **IMU:** the 2 kHz IMU.
- **Ground truth:** `result.txt` (the reference poses of the left camera,
  RTK-GNSS-fused) becomes the ground truth. The rectified left camera's
  pose in the IMU frame is `TS_cam_imu` from Transformations.txt.
- **Check:** the baseline's Sim(3) scale is 0.991-1.000 on all three runs,
  which confirms the frames.

```bash
R=recording_2020-12-22_12-04-35        # parking_garage_1_train
B=https://vision.cs.tum.edu/webshare/g/4seasons-dataset
for k in imu_gnss reference_poses stereo_images_undistorted; do
  curl -LO $B/dataset/$R/${R}_$k.zip && unzip -q ${R}_$k.zip; done
curl -LO $B/calibration/calibration.zip && unzip -q calibration.zip
python3 scripts/fourseasons_to_euroc.py --recording $R --calib calibration --out /data/4s/parking_garage_1
```

## With loop closure (online VI-SLAM)

`basalt_euroc_online_slam_demo` runs the same VIO with the online mapper
beside it: keyframe map, loop detection, and global optimization, scoring
`trajectory_online.tum` (causal: each frame's pose as published at that
time). The config is `configs/basalt/variants/field/field_slam_config.json`,
the loose-KLT field config with the loose loop thresholds from
[fomo_forest.md](fomo_forest.md) ("Online mapper / loop closure")
(`mapper_frames_to_match_threshold` 0.01, `mapper_min_matches` 15,
`mapper_detection_num_points` 1500), plus `--match-top-k 15
--optimize-every-k 100 --periodic-iterations 4` and the same field flags.

ATE SE(3) in metres. The VIO column is the VIO trajectory of the same run
(`trajectory_vio.tum`).

| Dataset | Runs | VIO | **+ loop closure** | Better with loops |
|---|---:|---:|---:|---:|
| EuRoC (MH_01/03/05, V1_02, V2_03) | 5 | 0.067 | **0.027** | 5/5 |
| UZH-FPV indoor_forward_9 | 1 | 0.196 | **0.037** | 1/1 |
| FoMo snow / night | 2 | 1.35 / 1.65 | **0.99 / 1.62** | 2/2 |
| AQUALOC harbor | 7 | 0.31 | **0.29** (harbor_02: 0.21 -> 0.045) | 5/7 |
| AQUALOC deep site (archaeo) | 10 | 1.17 | 1.07 (archaeo_10: 3.37 -> 1.24) | 3/10 |
| 4Seasons parking garage | 3 | **0.83** | 2.49 (default loop thresholds: 2.11) | 0/3 |

- **Land and air: loop closure wins every run.** On EuRoC and the racing
  drone the error drops 2.5-5x. In the forest it closes the loop at the
  start/end of the trail (snow 1.35 -> 0.99 m).
- **Under water it depends on revisits.**
  - **Harbor:** the ROV crosses its own path, and loop closure helps
    (harbor_02 0.21 -> 0.045 m).
  - **Deep site:** the ROV surveys mostly new ground, and only 3 of 10
    runs improve. The one big win is archaeo_10, which loop closure rescues
    from its scale collapse (3.37 -> 1.24 m).
  - **Mean of the 17 runs:** 0.81 -> 0.75 m.
- **The parking garage gets worse (0.83 -> 2.1-2.5 m).** Its floors repeat
  the same pillars and bays.
  - About 1 in 8 accepted loop matches (198 of 1,584) pairs keyframes
    more than 5 m apart in the ground truth, so many of these are wrong
    matches between look-alike bays.
  - With loop matching off, the mapper alone gives 0.89 m, so the loops
    are what hurt.
  - Tightening the loop rotation check (`--loop-match-max-rot-error` 5
    or 2 degrees) does not help (2.6 / 2.4 m).
  - In a garage, use the VIO. See "Parking garage: false loops and the
    two-view rotation" below.
- **Speed:** the VIO keeps its real-time pace, but on the 4-core container
  used here (three runs at once) the mapper falls behind on the long runs.
  On the garage and AQUALOC, the slowest of the online mapper's global
  optimizations took tens of seconds. The online output then carries the
  latest correction it has.

**Skip loops while standing still (`--loop-min-travelled-m 1`).** On
SubT-MRS the robot stands still for 100 s, and loops between those
keyframes made one global optimization take 115 s
([smoke_subt_mrs.md](smoke_subt_mrs.md)). A 1 m gate along the map path
removes them. Re-measured 2026-12-04 on all 27 runs above (except
MH_01), `release-rt` binary:

- 23 runs change by less than 0.05 m. The other 4 runs, rerun with
  the same binary without the gate:

  | Run | No gate | Gate 1 m |
  |---|---:|---:|
  | FoMo snow (winter_blue) | 1.03, 1.28 | 1.42, 1.04 |
  | archaeo_10 | 3.09 | 2.65 |
  | archaeo_02 | 1.12 | 1.06 |
  | parking_garage_2 | 2.17 | 2.06 |

- Online SLAM varies run to run by up to ~0.4 m (thread timing decides
  when the mapper optimizes; archaeo_10 without the gate gave 1.24 m in
  the earlier batch and 3.09 m here). Within that spread the gate is
  neutral, so it is now part of the recommended command.

**Reproducible runs (`--mapper-deterministic`).** The run-to-run spread
comes from the mapper thread: a background global optimization is merged
whenever it happens to finish, the next one waits a wall-clock cooldown,
and loop RANSAC is seeded from the clock. `--mapper-deterministic`
(`OnlineMapperConfig::deterministic`) merges each optimization at the
next packet, drops the cooldown, and fixes the seed, so the output
depends only on the input. Use it to compare settings; leave it off on a
robot, where the VIO must not wait for the mapper.

| Run (gate 1 m) | Normal runs | Deterministic, 2 runs |
|---|---:|---:|
| EuRoC V1_02 | 0.012 | 0.0124, identical (3 runs, also `--threads 1`) |
| FoMo snow (winter_blue) | 1.42, 1.04 | 0.991, identical |
| archaeo_10 | 2.65 | 0.914, identical |

The two runs of each wrote byte-identical trajectories although the
mapper's backlog differed between them. With the flag the mapper falls
further behind (archaeo_10: 85 min wall time on this container), so it
is an evaluation mode.

The 1 m gate, re-checked in deterministic mode on the four runs whose
normal-mode results moved by more than 0.1 m:

| Run | No gate | Gate 1 m |
|---|---:|---:|
| FoMo snow (winter_blue) | 0.991 | 0.991 |
| archaeo_10 | 0.885 | 0.914 |
| archaeo_02 | 1.523 | 1.505 |
| parking_garage_2 | 2.168 | 2.168 (identical output) |

All within 0.03 m: the earlier 0.4-1.4 m differences were run-to-run
spread, not the gate.

**Real-time settings that close most of the gap.** Three flags, each
default-off, target what deterministic mode fixes, without making the VIO
wait for the mapper:

- `--mapper-cooldown-factor 0`: start the next background optimization
  as soon as the trigger fires (default waits 2x the last duration).
- `--num-opt-iter 50`: let the final optimization in `finalize()`
  converge (it stops early on convergence; default 10).
- `--mapper-propagate-correction`: when a background result is merged,
  apply its correction to keyframes ingested after its snapshot, and to
  later packets, so the map has no step at the merge boundary.

(`--mapper-seed N` fixes RANSAC seeds per keyframe pair; it gave no
accuracy gain and is not part of the recipe. A single shared seed made
every RANSAC draw the same indices and cost night_blue 0.13 m, so seeds
are now derived per pair.)

27 field runs, normal (real-time) mode, ATE SE3 in m, dataset means:

| Dataset (runs) | VIO | Gate 1 m | + three flags |
|---|---:|---:|---:|
| EuRoC (4) | 0.076 | 0.030 | 0.030 |
| UZH-FPV (1) | 0.196 | 0.038 | 0.038 |
| AQUALOC (17) | 0.813 | 0.809 | **0.714** |
| 4Seasons garage (3) | 0.830 | 2.441 | 2.413 |
| FoMo (2) | 1.500 | 1.517 | 1.546 |

- archaeo_10: 2.65 -> 0.92 (now as good as deterministic mode, 0.91);
  winter_blue: 1.42 -> 0.97 (deterministic 0.99). Other runs within 0.07 m.
- night_blue: 1.62 -> 2.12. The mapper accepts no loop there (night
  video), and a better-converged map optimization without loops is worse
  than the VIO (1.65). Either flag alone (`--num-opt-iter 50` or
  `--mapper-propagate-correction`) gives the same 2.12. Falling back to
  the VIO whenever `loops=0` does not help: of the six runs with no
  accepted loop, the mapper output beats the VIO on four (archaeo_06
  0.13 vs 0.25, harbor_01 0.61 vs 0.63, harbor_06 0.07 vs 0.14,
  harbor_07 0.18 vs 0.22) and loses on two (harbor_05 0.61 vs 0.42,
  night_blue 2.12 vs 1.65); summed, 3.72 m vs 3.31 m, driven by
  night_blue alone. Loop count is not a usable switch.
- **What pulls night_blue off: the mapper's VIO factors, not vision.**
  Against the VIO, the map's heading drifts by about 2 degrees over the
  run, gradually, not in steps. Deterministic runs (`--mapper-deterministic`
  with the three flags), ATE in m:

  | Change | night_blue | harbor_05 | winter_blue | harbor_02 | archaeo_06 |
  |---|---:|---:|---:|---:|---:|
  | VIO | 1.65 | 0.42 | 1.35 | 0.21 | 0.25 |
  | none (the recipe) | 2.12 | 0.61 | 0.97 | 0.045 | 0.13 |
  | `mapper_obs_std_dev` 2 / 4 (less vision) | 2.07 / 2.26 | | | | |
  | `mapper_use_factors: false` (vision only) | **1.54** | **0.39** | 22.3 | 0.65 | 0.24 |
  | `--relative-pose-weight 0.3` / `0.1` | 2.12 / 2.11 | 0.60 / 0.60 | 1.01 / 1.57 | 0.043 / 0.043 | 0.14 / 0.15 |
  | `--relative-pose-max-neighbors 1` | **1.63** | 0.58 | 2.51 | 0.040 | 0.15 |
  | `--relative-pose-max-neighbors 2` | 2.12 | 0.60 | 1.17 | 0.041 | 0.14 |

  Vision alone beats the VIO on night_blue and harbor_05, and the VIO
  factors from the marginalization pull it off. Upstream links each
  marginalized keyframe to every keyframe in the window, so the same VIO
  information enters several times; keeping only the nearest link
  recovers night_blue. But winter_blue and parking_garage_1 need the
  factors (vision alone: 22 m, diverged), and winter loses 1.5 m with one
  link. No setting helps everywhere; the recipe keeps the defaults.
- **Counting the VIO prior once: `--joint-relative-pose`.** Instead of one
  factor per pair, each with its own marginal covariance `J cov Jᵀ`, the
  mapper builds one factor per marginalized keyframe whose information is
  the inverse of the stacked covariance of all its links. With one link it
  is the same factor as before. Deterministic runs (as the table above):
  night_blue **1.62**, harbor_05 **0.52**, winter_blue 1.00,
  harbor_02 **0.040**, archaeo_06 **0.12**: it recovers night_blue without
  breaking winter. On the 27 real-time runs it is mixed:

  | Dataset | recipe | + `--joint-relative-pose` |
  |---|---:|---:|
  | EuRoC (4) | 0.030 | 0.030 |
  | FPV indoor_forward_9 | 0.038 | 0.034 |
  | 4Seasons garage (3) | 2.41 | **2.27** |
  | FoMo winter / night | 0.97 / 2.12 | 1.00 / 2.26 |
  | AQUALOC (17), mean | **0.714** | 0.928 |
  | AQUALOC (17), median | 0.605 | **0.446** |

  It wins on 11 of 17 AQUALOC runs (archaeo_03 0.70 -> 0.39) but breaks
  three long ones: archaeo_10 0.92 -> 3.90, archaeo_07 3.80 -> 4.55,
  archaeo_02 1.12 -> 1.74. Real-time night_blue stays at 2.26 (one run,
  noisy). Opt-in for now; the recipe does not use it.

  Deterministic re-runs of the three losers: archaeo_02 1.33 -> **1.19**
  (the real-time 1.74 was run-to-run noise), archaeo_07 3.80 -> 4.56 (a
  real loss). On archaeo_10 the final global BA with joint factors did not
  finish in 1.5 h (about 10 min without); the dense blocks between all of a
  keyframe's neighbours slow the solve on 2000+ keyframes. Keeping only the
  part of the joint information that bears on the marginalized keyframe's
  own pose (rank 6, `Λ A (Aᵀ Λ A)⁻¹ Aᵀ Λ`) was tried and diverges
  (night_blue 438 m, harbor_02 79 m).
- Garage is still dominated by false loops (next section).

```bash
target/release/examples/basalt_euroc_online_slam_demo --euroc-dir SEQ --calibration CALIB \
  --config configs/basalt/variants/field/field_slam_config.json --static-hold \
  --match-top-k 15 --loop-min-travelled-m 1 --optimize-every-k 100 --periodic-iterations 4 \
  --mapper-cooldown-factor 0 --num-opt-iter 50 --mapper-propagate-correction --out-dir OUT
# under water add: --mono --depth-csv depth.csv --velocity-prior-sigma 0.5
```

## Parking garage: false loops and the two-view rotation

Measured 2026-12-01/02, `field_slam_config.json` with `--match-top-k 15`.
Loop matches were logged with `BASALT_ONLINE_MAPPER_LOOP_LOG=1` and
compared with the ground truth.

**1. False loops between look-alike bays: a map-distance gate.**

- `--loop-max-map-distance M[:PER_M]` (`OnlineMapperConfig::loop_max_map_distance_m`)
  rejects a loop whose two keyframes are more than M metres apart in the
  current map (plus PER_M per metre travelled between them).
- On parking_garage_1 the false loops lay 9.5 m apart in the map
  (median), and the true ones 1.7 m.
- No true loop elsewhere is farther apart than 4.1 m:

  | Sequence | True loops' map distance, median / max |
  |---|---:|
  | FoMo winter | 2.7 / 3.8 m |
  | EuRoC MH_05 | 0.5 / 3.3 m |
  | UZH-FPV | 0.2 / 4.1 m |
  | AQUALOC harbor_02 | 0.8 / 1.0 m |

- At 5 m the gate leaves MH_05 (0.058 m), UZH-FPV (0.037 m) and harbor_02
  (0.045 m) unchanged. On parking_garage_1 it cuts the loops more than
  5 m apart in the ground truth from 198 to 36.

**2. The garage ATE still does not improve.**

| ATE, online | VIO alone | loops, no gate | gate 5 m | gate 3 m | gate 2.5 m |
|---|---:|---:|---:|---:|---:|
| parking_garage_1 | 0.71 m | 1.79 m | 2.40 m | 1.67 m | 2.20 m |
| parking_garage_2 | 0.79 m | 2.06 m | 1.84 m | 1.81 m | 1.81 m |
| parking_garage_3 | 1.00 m | 2.48 m | 1.30 m | 2.03 m | 1.88 m |

The two-view geometry of the garage's loop matches is itself off:

- **The mapper's two-view rotation disagrees with the map.** For every
  accepted loop, the relative rotation from the mapper's 5-point RANSAC
  differs from the map's relative rotation by 5.3 degrees (median) in the
  garage, against 0.7 degrees on MH_05 and 1.1 on UZH-FPV.
- **The VIO is not the one that is wrong.** Its relative rotation between
  the same keyframe pairs agrees with the ground truth to 0.5 degrees in
  the garage, as well as on MH_05 (0.6).
- **The camera-IMU extrinsics are not the cause either.** The error is
  already about 4 degrees for keyframe pairs that are rotated less than 5
  degrees apart. An extrinsic rotation error would vanish there.
- **The camera model is a plain pinhole** (Double Sphere with xi = 0,
  alpha = 0, the rectified 800x400 images).

So even true place matches carry a wrong relative rotation into the map
in this scene.

**3. The cause of the rotation error: the 5-point solver's ambiguity in
forward motion.**

`examples/mapper_ransac_probe.rs` runs the mapper's feature extraction,
matching and 5-point RANSAC on image pairs (i, i + gap) of one sequence and
compares the result with the VIO's relative rotation.

- **Reproduced offline.** The garage error grows with the gap (1.1 / 2.5
  / 7.1 degrees at gaps 2 / 10 / 30; MH_05 0.3 / 0.3 / 0.7), although the
  true relative rotation stays small (1.8 degrees at gap 10).
- **It is a yaw about the camera's vertical axis.** The median error axis
  is (0.3, 2.5, 0.2) degrees, and RANSAC's translation points sideways
  (median |t_x| 0.78) while the car drives forward. With far, low-parallax
  structure, a little yaw and a sideways step move the image alike, and
  the 5-point solver trades one for the other. The garage's narrow
  vertical field of view (43 degrees, against 55 on EuRoC) and its distant
  walls make that ambiguity worse.
- **The camera model is not the cause.** Changing the principal point
  (cy 150-200, cx 400) or the focal length (plus or minus 5%) leaves the
  error at 2.4-3.7 degrees.
- **The car's hood is not the cause either.** It fills the bottom 80 rows
  and reflects the facade, but masking 60 or 90 rows does not change the
  error.

**The fix: `--rotation-prior-ransac`** (`OnlineMapperConfig::rotation_prior_ransac`,
`match_temporal_ransac_rotation_prior`).

- With the pair's relative rotation taken from the map, the epipolar
  constraint `a . (t x R b) = 0` fixes the translation direction from two
  matches.
- It uses the same inlier test and threshold as the 5-point path, and falls
  back to the 5-point solver when it finds too few inliers (for example,
  a loop the map has drifted on).
- The loop rotation error in the garage drops from 5.3 degrees to 0.
- The other environments are unchanged: MH_05 0.058 m, UZH-FPV 0.038 m,
  harbor_02 0.045 m, FoMo winter 0.98 m.

**4. The garage ATE still does not improve, so the rotation is not what
hurts it.**

| ATE, online | VIO alone | loops | + rotation prior | + rotation prior + gate 5 m |
|---|---:|---:|---:|---:|
| parking_garage_1 | 0.71 m | 1.79 m | 1.63 m | 2.40 m |
| parking_garage_2 | 0.79 m | 2.06 m | 2.18 m | 1.83 m |
| parking_garage_3 | 1.00 m | 2.48 m | 1.54 m | 1.81 m |

- **The RANSAC result never reaches the map.** Without
  `--loop-closure-factors`, the two-view pose `t_i_j` only selects the
  inlier matches. The map is built from feature tracks and the VIO's
  relative-pose priors.
- **The mapper alone already loses accuracy.** With loop matching off it
  gives 0.89 m against the VIO's 0.71 m on parking_garage_1.
- **A likely next suspect is the tracks.** The facade's perforated pattern
  repeats along the epipolar lines, so aliased matches pass the epipolar
  check and join different physical points into one landmark. This is not
  measured yet.

**5. The tracks: loop matches merge look-alike points.**

`scripts/check_map_track_consistency.py` re-triangulates every landmark of
a map saved with `--save-map`. It uses the ground-truth camera poses, or
the VIO's with `--trajectory`, instead of the map's own. Each track's
largest ray residual is then compared with a threshold (1 degree):

| parking_garage_1 map | ATE | Tracks over 1 degree, ground truth / VIO / map poses | Residual p90 |
|---|---:|---:|---:|
| no loop matching | 0.64 m | 0.4% / 0.7% / 0.3% | 0.2 degrees |
| loops | 2.80 m | **40% / 36%** / 0.3% | **179 degrees** |
| loops, `--rotation-prior-ransac` | 2.86 m | 41% / - / 0.2% | 179 degrees |
| loops, `--loop-match-max-rot-error 10` | 2.70 m | 40% / - / 0.3% | 179 degrees |
| EuRoC MH_05, loops (reference) | 0.058 m | 12% / - / 0.01% | 1.05 degrees |

- **The loops join observations of different points into one track.** With
  loop matching, 40% of the tracks hold rays that point away from each
  other (a residual near 180 degrees). This holds under the ground truth
  and under the VIO, so the tracks are wrong, not the ground truth.
- **The map hides it.** The optimization bends the map to fit these
  tracks: under the map's own poses they look fine (0.3%), so the
  post-optimization outlier filter keeps them.
- **Neither earlier fix reaches them.** These matches lie on the right
  epipolar lines (the facade's perforated pattern repeats along them), so
  the rotation prior and the rotation gate do not remove them.

**`--track-check-max-residual-deg D`** (`OnlineMapperConfig::track_check_max_residual_deg`,
`drop_tracks_inconsistent_with_poses`) keeps each keyframe's first VIO pose.
Before each optimize pass, it drops tracks that do not meet at one point
under those poses.

| ATE, online | VIO alone | no loop matching | loops | loops + track check 10 deg |
|---|---:|---:|---:|---:|
| parking_garage_1 | 0.71 m | **0.64 m** | 1.79-2.80 m | 1.36 m (3 deg: 1.75 m) |
| parking_garage_2 | 0.79 m | 1.07 m | 1.84-2.18 m | 1.83 m |
| parking_garage_3 | 1.00 m | **0.92 m** | 1.30-2.48 m | 1.84 m |
| EuRoC MH_05 | | | 0.058 m | 0.058 m |
| UZH-FPV indoor_forward_9 | | | 0.037 m | 0.038 m |
| FoMo winter | | | 0.98-1.29 m | 1.42 m |
| AQUALOC harbor_02 | | | 0.045 m | **0.101 m** |

- **The check removes the gross mixes.** On parking_garage_1 the 99th
  percentile residual drops from 179 to 16 degrees, and the ATE from 2.80
  to 1.36 m.
- **Smaller mixes remain.** 17-23% of the tracks are still over 1 degree,
  and the garage stays worse than without loops.
- **It hurts elsewhere.** In the harbor it halves the loops it keeps (31
  of 62): under drifting mono VIO, true revisit tracks miss by more than
  10 degrees.
- **It stays off by default.**

**6. A metric loop check from stereo depth does not work here.**

`--loop-metric-check M[:PER_M]` (`OnlineMapperConfig::loop_metric_check_max_m`,
with `--loop-metric-check-strict`) fits a 3D-3D relative pose to each
loop's matches that have stereo points in both keyframes. It rejects the
loop when that pose's translation is off from the map's by more than M
metres. The loop log reports the fit, and comparing it with the ground
truth shows the fit is the weaker estimate:

| Stereo points used | Sequence | Loops checked | fit vs ground truth, median / p90 | map vs ground truth, median / p90 |
|---|---|---:|---:|---:|
| up to 40 m | parking_garage_1 | 802 of 4279 | 1.87 / 4.48 m | 0.76 / 1.04 m |
| up to 40 m | EuRoC MH_05 | 694 of 1149 | 0.45 / 1.38 m | 0.15 / 0.28 m |
| up to 8 m | parking_garage_1 | 0 | - | - |
| up to 8 m | EuRoC MH_05 | 298 | 0.32 / 0.89 m | 0.14 / 0.24 m |

- **Stereo depth is too coarse for this check.** The depth error grows
  with the square of the distance: about 0.3 m at 10 m with this rig's
  0.3 m baseline. The garage's points are far, so the fit cannot separate
  a 2.5 m alias from a true revisit.
- **Near points cannot fix that here.** Kept to points within 8 m, the
  garage has none left to check.
- **The option stays, off by default.**

**Run-to-run spread.** Loop verification seeds RANSAC from the clock, as
upstream does, and the background optimize merges when it finishes.
Repeated garage runs with the same settings therefore spread widely: with
`--loop-metric-check 1.5 --loop-metric-check-strict`, parking_garage_1
came out at 1.98 m in one run and 0.80 m in another. Single garage runs do
not separate the options above.

**Repeated runs.** Each garage ran three times per setting on the
`release-rt` build: `field_slam_config.json`, `--static-hold
--optimize-every-k 100 --periodic-iterations 4 --mapper-threads 1
--match-top-k 15`, two cores per run. The table gives the online map's
ATE, mean (min-max) over the three runs. The VIO is the same run's
`trajectory_vio.tum`. It is identical in all 12 runs of a garage, so the
spread comes only from the mapper.

| setting | parking_garage_1 | parking_garage_2 | parking_garage_3 | mean |
|---|---|---|---|---|
| VIO | 0.71 | 0.79 | 1.00 | 0.83 m |
| `--no-loop-matching` | 0.88 (0.73-0.99) | 0.80 (0.74-0.92) | 0.95 (0.92-0.97) | **0.88 m** |
| loops | 2.08 (0.96-2.71) | 1.74 (0.86-2.19) | 2.56 (2.46-2.71) | 2.13 m |
| `--loop-max-map-distance 5` | 1.47 (0.76-2.44) | 1.72 (1.38-1.98) | 1.97 (1.82-2.05) | 1.72 m |
| `--track-check-max-residual-deg 10` | 2.40 (2.26-2.48) | 1.93 (1.84-2.03) | 2.00 (1.97-2.05) | 2.11 m |

- **Loops hurt in every garage.** 9 of the 9 loop runs are worse than
  the no-loop mean of the same garage, and only 2 of 9 stay under 1 m.
- **The distance gate helps on average but does not fix it.** It brings
  the mean from 2.13 to 1.72 m. It is still about twice the no-loop
  error.
- **The track check gives no gain.** It removes the spread but not the
  error. The earlier single-run gain on parking_garage_1 (2.80 -> 1.36 m)
  was within the spread.
- **Without loops the mapper is stable.** It stays within 0.15-0.25 m of
  the VIO in every run.

**Consecutive-keyframe agreement does not help here.** ORB-SLAM accepts a
loop only when several consecutive keyframes find it. Replayed on the
accepted loops of one run per garage, that rule hardly changes the share
of false loops (ground truth more than 3 m apart): 42% / 44% / 36%
before, and 42% / 42% / 35% after, for 2-4 consecutive keyframes. The
false loops join one bay to a neighbouring bay on the same floor (median
5.5 m apart), and a car driving past the bays keeps matching the same
wrong bay. It was not implemented.

**A tight distance gate removes the false loops but not the error.** In
the same logs, the map distance separates the false loops: under 2 m,
0 / 21 / 0 of them are left. In real runs with `--loop-max-map-distance 2`,
none of the 906 (parking_garage_3) or 1637 (parking_garage_1) accepted
loops is false. The ATE stays high all the same (three runs each):

| setting | parking_garage_1 | parking_garage_2 | parking_garage_3 | mean |
|---|---|---|---|---|
| `--no-loop-matching` | 0.88 | 0.80 | 0.95 | **0.88 m** |
| `--loop-max-map-distance 2` | 1.98 (1.54-2.33) | 1.49 (0.91-1.80) | 1.92 (1.90-1.95) | 1.80 m |
| `--loop-max-map-distance 2:0.002` | 1.69 (1.29-2.32) | 1.70 (1.15-2.19) | 1.73 (1.27-1.98) | 1.71 m |
| `--loop-max-map-distance 2.5` | 2.10 (1.53-2.46) | 1.45 (0.83-2.23) | 1.84 (1.67-1.98) | 1.80 m |

**The garage ground truth cannot judge loop closure.** Two findings:

- **The converter ignored a rotation.** `scripts/fourseasons_to_euroc.py`
  dropped `transform_S_AS` from the recording's `Transformations.txt`: 5.5
  degrees in parking_garage_3, 0.3 and 1.0 degrees in the others. With it
  applied, the ground truth's 2 s relative rotation agrees with the VIO's to
  0.15 degrees in all three garages (1.65 degrees before in
  parking_garage_3). Positions, and with them ATE, barely change. The
  track-consistency shares under the ground truth above used the wrong
  orientation.
- **The ground truth drifts between passes.** Each accepted loop gives a
  relative pose from the images alone. `--loop-pointwise-check` fits it to
  both keyframes' stereo points. Mapped through a trajectory, each loop
  then gives the rigid transform that the trajectory puts between its two
  passes. It is the identity for a trajectory that agrees with the
  images. Within each stretch of loops, these transforms agree to a few
  tenths of a degree, so the stereo fits are consistent. They show:

| loop stretch (new / old pass) | ground truth | VIO | loop-closed map |
|---|---|---|---|
| parking_garage_3, 61-74 s / 39-52 s | 2.1 deg | 1.3 deg | 0.0 deg |
| parking_garage_3, 128-134 s / 52-59 s | 4.8 deg | 3.0 deg | 0.0 deg |
| parking_garage_2, 92-104 s / 74-88 s | 1.0 deg | 1.1 deg | 0.1 deg |
| parking_garage_2, 132-141 s / 44-56 s | 4.9 deg | 4.1 deg | -0.1 deg |
| parking_garage_1, 217-220 s / 195-198 s | 1.7-2.1 deg | 1.2-1.5 deg | 1.0-1.5 deg |

  (yaw of the transform between the passes; the same check on EuRoC MH_05,
  whose ground truth comes from a laser tracker, gives 0.0-1.5 degrees)

The garage has no GNSS, and its reference poses come from
visual-inertial odometry. Between passes they are off from the images by
1-5 degrees of yaw, as much as or more than our VIO. A map that closes
the loop agrees with the images and so moves away from that ground truth.
The higher ATE with loops in the garages measures this disagreement. It
does not show that the loops make the map worse.

**What is left.** The false loops between look-alike bays are real
(ground truth more than 3 m apart, where its drift is under a metre), and
`--loop-max-map-distance 2` removes them. Whether the remaining true loops
improve the garage map cannot be measured with this ground truth. In a
garage with look-alike floors, use `--loop-max-map-distance 2`, or the
VIO.

## Real-time performance

VIO compute per frame (frontend + estimator, without image decoding), in
ms, on one core of the cloud container used for these runs. Measured with
the `basalt-timing-breakdown` feature (`VISLOC_BASALT_TIMING_BREAKDOWN=1`).

| Run (frame budget) | base | recommended | recommended + upstream schedule |
|---|---:|---:|---:|
| EuRoC MH_03 (50 ms, 20 Hz) | 26.2 | 35.2 | 30.2 |
| FoMo winter (106 ms) | 27.8 | 36.5 | 34.3 |
| 4Seasons garage (33 ms, 30 Hz) | 20.1 | 22.7 | 21.1 |
| AQUALOC archaeo_05 (50 ms, mono) | 17.4 | 21.7 | 19.4 |

Everything runs in real time. Most of the recommended config's extra cost
is the outlier filter's re-solve: it ran a full LM solve, dropped the
outliers, then solved again, going from 4.9 to 6.9 linearizations per frame.

Upstream Basalt instead filters after `vio_filter_iteration` (4) of
`vio_max_iterations` (5) iterations, so the total stays at 5.
`"config.vio_filter_upstream_schedule": true` does the same. It cuts the
estimator by 7-16% (EuRoC goes from 1.31x to 1.52x real time).

On accuracy (ATE, port order -> upstream schedule):

- **Land and air:** unchanged or slightly better.
  - EuRoC (5 runs): 0.071 -> 0.070 m.
  - FoMo snow/night: 1.39/2.64 -> 1.35/2.37 m.
  - Garage: 0.75 -> 0.76 m.
- **Under water (17 runs):** the mean goes 0.87 -> 1.01 m. Several runs
  improve (archaeo_07 2.57 -> 0.40 m), but archaeo_01 and archaeo_04 get
  worse (0.81 -> 2.68 m, 1.32 -> 4.16 m). Deep-site runs swing with small
  changes, but on the mean it is worse.

So the schedule is off by default. Turn it on for ground and air
platforms when compute is tight. Keep it off under water.

## Reproduce

Each dataset's converter and evaluation is in its own doc. The cross runner
used here only loops the five configs over the converted sequences and
calls `scripts/fomo_eval.py`. EuRoC came from a Hugging Face mirror of the
official archives (the ETH server was down), with the per-sequence zips
read out of the big archives over HTTP range requests.
