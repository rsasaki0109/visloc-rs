# Monocular-inertial VIO under water (AQUALOC)

Measured 2026-11-29 on [AQUALOC](https://www.lirmm.fr/aqualoc/) (Ferrera et
al., IJRR 2019). Remotely operated vehicles film the seabed in two places:
- **Harbor:** a few metres deep. 7 sequences, 12-69 m each.
- **Archaeological sites:** an amphora wreck at about 390 m depth. 6 of the
  10 sequences, 35-81 m each.

The only light is the vehicle's lamps. The water is turbid in the harbor,
and marine snow drifts through the deep images. The sensors are one
monochrome camera (20 Hz), a MEMS IMU (200 Hz) and a pressure sensor. The
ground truth is an offline COLMAP reconstruction (camera poses, the
`new_*` files of 2021, scaled with the depth sensor), so it is itself an
estimate.

## Results

`basalt_euroc_vio_demo --mono`. ATE is the RMSE of camera positions after an
SE(3) fit to the ground truth. "Diverged" means a run that ran away (ATE in
the kilometres) or stopped with `window LM: NonFinite`.

| Sequence | Length | Baseline | Forest config | Static start + forest | Baseline + depth | **Forest + depth** |
|---|---:|---:|---:|---:|---:|---:|
| harbor_01 | 37 m | 0.39 | 0.26 | 0.34 | 0.70 | 0.61 |
| harbor_02 | 69 m | 0.47 | 0.32 | 0.84 | 0.31 | 0.22 |
| harbor_03 | 23 m | 0.82 | 0.12 | 0.69 | 0.15 | 0.18 |
| harbor_04 | 48 m | 0.21 | 0.81 | 0.62 | 0.37 | 0.38 |
| harbor_05 | 27 m | 0.60 | 0.65 | 0.43 | 0.33 | 0.27 |
| harbor_06 | 12 m | 0.25 | 0.39 | 0.28 | 0.07 | 0.09 |
| harbor_07 | 24 m | 10.4 | diverged | diverged | 1.78 | 2.17 |
| **harbor, diverged** | | 0 | 1 | 1 | **0** | **0** |
| **harbor mean** | | 1.88 | - | - | **0.53** | **0.56** |
| archaeo_02 | 41 m | diverged | diverged | diverged | - | diverged |
| archaeo_03 | 39 m | 4.79 | 2.71 | 1.41 | - | 1.65 |
| archaeo_05 | 35 m | diverged | diverged | 1.73 | - | 1.36 |
| archaeo_06 | 39 m | diverged | diverged | 1.22 | - | 0.74 |
| archaeo_08 | 64 m | diverged | diverged | 2.55 | - | 2.07 |
| archaeo_09 | 81 m | 5.31 | 6.42 | 5.62 | - | 2.94 |
| **archaeo, diverged** | | 4 | 4 | 1 | | **1** |
| **archaeo mean of the other 5** | | | | 2.51 | | **1.75** |

The settings:
- **Baseline:** Basalt's EuRoC config, with the IMU noise from AQUALOC's
  Kalibr files.
- **Forest config:** `configs/basalt/variants/fomo/fomo_config_forest.json`
  (KLT pyramid 4, KLT check 0.5 px), the same config that helped on
  FoMo's snow and night.
- **Static start:** `vio_init_accel_average_s` 0.5,
  `vio_init_static_bias`, `--static-hold` (docs/uzh_fpv_drone_racing.md).
- **Depth:** `--depth-csv`, below.

The recommendation from this first table (forest config + depth) is
superseded by the marine-snow section below.

**Recommended:** `configs/basalt/variants/aqualoc/aqualoc_config.json`
(KLT pyramid 4, Basalt's landmark outlier filter on at 2 px) with
`--mono --depth-csv`. It is the only setting that diverges on none of the
13 runs:
- **Harbor:** mean 0.61 m.
- **Deep site:** mean 1.31 m, against 4 of 6 diverged with the baseline.
  Without archaeo_02 the mean is 0.96 m.

## Pressure depth as a height prior

A slow ROV barely accelerates, so a monocular-inertial VIO sees little of
its metric scale. Its ground-truth Sim(3) scale ranged from 0.68 to 1.25 in
the harbor and up to 3-4 at the deep site. The pressure sensor measures
the height directly. `basalt_euroc_vio_demo --depth-csv FILE` (CSV
`timestamp_ns,depth_m`, positive down) adds, per frame, a prior on the IMU's
world z:

    z_world = -(depth - depth at the first frame),  sigma --depth-sigma-m (0.05)

The VIO world is gravity-aligned with z up, and no other axis is
constrained. `scripts/aqualoc_to_euroc.py` writes the depth to
`mav0/depth0/data.csv`.

- **Glitches:** the sensor drops single samples to +-266 m among 3 m
  readings (harbor_01 and 02). The reader removes samples more than 1 m from
  their 5-sample median.
- **Effect:** in the harbor, depth stops the harbor_07 divergence (10.4 m
  -> 1.8 m). On the other six it brings the Sim(3) scale closer to 1: the
  mean |scale - 1| falls from 0.13 to 0.07 with the baseline config, and
  from 0.09 to 0.06 with the forest config. The vehicles move 0.6-1.8 m
  vertically. Without depth, the VIO's height already followed the pressure
  depth closely (harbor_01: within 0.1 m over the run).
- **One loss:** harbor_01 is worse with depth (0.26 -> 0.61 m with the
  forest config, scale 1.04 -> 1.14). It is not the run with the most
  vertical motion (1.0 m; harbor_02 and 04 move 1.7-1.8 m and gain). Not
  investigated further. The ignored lever arm and the sensor's lag are
  candidates.

## Marine snow and sediment clouds (what the outlier filter fixes)

At the deep site the vehicle's thrusters stir up the sediment. archaeo_02
diverges 77 s in, while the camera looks into such a cloud. Bright
particles a few to 20 px long drift across the haze independently of the
seabed (image check at the divergence frames).

**Image filtering does not separate them.** A grey-level top-hat filter
that replaces small bright blobs with the opened image does not work:
- the blurred particles are larger than the core it removes, so they
  leave rings;
- on gravel it marks 1100 "blobs" per frame, which is the real texture.

**Basalt's landmark outlier filter does separate them.**
`config.vio_filter_outliers` (upstream's `filterOutliers`, off in Basalt's
EuRoC config) drops landmarks whose reprojection error stays above the
threshold. A particle triangulated as a landmark cannot satisfy the
camera's motion for long. ATE SE(3), deep site:

| Setting (mono, KLT pyramid 4) | archaeo_02 | 03 | 05 | 06 | 08 | 09 | Diverged | Mean of the rest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no depth, no filter | div | div | div | 1.82 | div | 6.39 | 4 | |
| filter 3 px, no depth | div | 2.32 | 2.97 | 33.5 | 6.72 | 5.64 | 1 | 10.2 |
| depth, no filter | div | 2.22 | 1.80 | 0.83 | 0.57 | 2.57 | 1 | 1.60 |
| depth + filter 3 px, loose KLT check (0.5 px) | div | 1.38 | 0.44 | 0.31 | 0.84 | 2.19 | 1 | 1.03 |
| **depth + filter 3 px** | 3.56 | 0.80 | 0.63 | 0.19 | 0.59 | 1.98 | **0** | 1.29 |
| **depth + filter 2 px** | 3.09 | 0.64 | 0.72 | 0.16 | 0.43 | 2.83 | **0** | 1.31 |

- **Depth and the filter need each other.** The filter alone keeps
  dropping landmarks from a VIO whose scale is drifting, and that makes it
  worse (archaeo_06: 33 m). The depth fixes the scale, and with it the
  filter can tell particles from seabed.
- **The KLT check matters.** With the forest config's looser 0.5 px
  forward-backward check (good on FoMo's snow and night), archaeo_02 still
  diverges. Basalt's default 0.2 px rejects more of the particle tracks
  before they reach the estimator.
- **archaeo_02 survives, but badly** (3.1-3.6 m, Sim(3) scale 0.26 at 3 px). The cloud
  covers half the image for many seconds, and too little seabed is left.
- **In the harbor the filter costs a little** (mean 0.47 -> 0.61 m, almost
  all from harbor_07, 1.36 -> 2.37 m). With depth and no filter the harbor
  averages 0.47 m. That is the better choice there, but it diverges on
  archaeo_02.

**What the filter removes (archaeo_02).** `BASALT_VIO_OUTLIER_LOG=1`
prints every landmark the filter drops, with its last observation.
Compared with all tracked points (`--dump-tracks`):

- **Removals follow the clouds.** Per 1000 tracked points they run
  1.9-3.3 at 60-100 s (the cloud of the divergence above) and 7.9 at
  200-220 s, where a dense cloud hides almost all seabed. Over clear
  gravel they are near 0 (220-360 s: 0.0-0.1).
- **Removed points are brighter than their surroundings, but most are not
  particles.** Relative to a 21 px median, the removed points sit at a
  median of +6 grey levels and the tracked points at -5. Yet only 23% of
  the removed points are bright specks (top-hat > 20), against 15% of the
  tracked points.

So the filter mostly removes landmarks on the cloud itself (the haze has
texture, and it drifts with the water), with the particles a smaller
part. "Sediment clouds" describes the problem better than "marine snow".

## A slow-vehicle velocity prior (solves archaeo_02)

The surviving archaeo_02 run (3.09 m) was already wrong at the start. 0.8 s
in, its speed passed 1 m/s, and later it reached 16.5 m/s (Sim(3) scale
0.46). The ROV averages 0.09 m/s (41 m in 449 s). A monocular VIO whose
scale is not yet observed has nothing that stops this.

`basalt_euroc_vio_demo --velocity-prior-sigma S` adds a zero body-velocity
factor (S m/s per axis) to every frame, a motion model for a slow vehicle.
At S = 0.5 it barely touches a true 0.1-0.3 m/s, and it stops a run-away
at tens of m/s.

| Sequence | aqualoc_config | + `--velocity-prior-sigma 0.5` | **field_config_loose_klt + static start + depth + prior 0.5** |
|---|---:|---:|---:|
| archaeo_02 | 3.09 | 0.68 | 1.07 |
| archaeo_03 | 0.64 | 0.56 | 0.62 |
| archaeo_05 | 0.72 | 0.67 | 0.43 |
| archaeo_06 | **0.16** | 1.16 | 1.28 |
| archaeo_08 | **0.43** | 0.76 | 0.75 |
| archaeo_09 | 2.83 | 1.16 | 0.59 |
| harbor_01 | 0.78 | 0.85 | 0.67 |
| harbor_02 | 0.31 | 0.27 | 0.24 |
| harbor_03 | 0.13 | 0.14 | 0.17 |
| harbor_04 | 0.33 | 0.37 | 0.36 |
| harbor_05 | 0.30 | 0.30 | 0.40 |
| harbor_06 | **0.08** | 0.39 | 0.24 |
| harbor_07 | 2.37 | 0.21 | 0.22 |
| **mean / worst** | 0.94 / 3.09 | 0.58 / 1.16 | **0.54 / 1.28** |

- **What the prior fixes:**
  - archaeo_02 goes from 3.09 to 0.68 m (scale 1.002).
  - harbor_07, the other long-standing problem, goes from 2.37 to 0.21 m.
  - archaeo_09 goes from 2.83 to 0.59-1.16 m.
- **What it costs:** three runs that were already good lose 0.3-1.1 m
  (archaeo_06 0.16 -> 1.16-1.28, harbor_06 0.08 -> 0.24-0.39, archaeo_08
  0.43 -> 0.75). There, a 0.5 m/s prior is still strong enough to slow
  real motion. The mean improves by 40% all the same, and nothing diverges.
- **The looser KLT check becomes usable under water.** Without the prior it
  let sediment tracks through and diverged 3 times. With the prior it has
  the best mean. So the land/air field config
  (`configs/basalt/variants/field/field_config_loose_klt.json`, with
  `--static-hold`) now also works here, with `--depth-csv` and
  `--velocity-prior-sigma 0.5` added.
- **sigma 0.3 and 1.0 on archaeo_02:** 0.88 m and 0.82 m. 0.5 is the
  better of the three, not a tuned optimum.

**Recommended (updated):** `field_config_loose_klt.json --mono --static-hold
--depth-csv FILE --velocity-prior-sigma 0.5`. For the lowest error on the
runs that were already easy, use `aqualoc_config.json --mono --depth-csv
FILE` (mean 0.94 m, worst 3.09 m).

## Making the prior cost less on easy runs

The 0.5 m/s prior slows real motion on runs that were already good
(archaeo_06 0.16 -> 1.28 m). Four ways to weaken it were tried, all with
field_config_loose_klt, static start, `--depth-csv` and `--static-hold`.
Mean / worst ATE over the 13 runs:

| Variant | Flags | Mean | Worst | archaeo_02 | archaeo_06 | harbor_06 |
|---|---|---:|---:|---:|---:|---:|
| no prior (aqualoc_config) | | 0.94 | 3.09 | 3.09 | **0.16** | **0.08** |
| always 0.5 | `--velocity-prior-sigma 0.5` | 0.54 | 1.28 | 1.07 | 1.28 | 0.24 |
| always 0.7 | `--velocity-prior-sigma 0.7` | 0.62 | 2.17 | 1.36 | 0.48 | 0.15 |
| always 1.0 | `--velocity-prior-sigma 1.0` | 1.04 | 6.36 | 6.36 | 0.21 | 0.22 |
| speed limit 0.8 m/s | `--speed-limit 0.8` | 1.87 | 13.3 | 13.3 | 0.26 | 0.09 |
| prior only on starved frames (< 150 obs) | `... --velocity-prior-max-obs 150` | diverges | | div | 0.34 | 0.08 |
| **0.7, and 0.3 on starved frames** | `--velocity-prior-sigma 0.7 --velocity-prior-max-obs 150 --velocity-prior-starved-sigma 0.3` | **0.49** | **0.99** | 0.99 | 0.53 | 0.17 |

- **A speed limit is not enough.** It pulls a speed above the limit back
  to the limit and leaves slower motion alone. That keeps the easy runs
  intact (archaeo_06 0.26 m). But archaeo_02 and 03 then drift at
  plausible speeds into 6-36 m errors.
- **The prior is needed on good frames too.** Applied only to starved
  frames, it lets 3 runs diverge. On well-tracked frames it holds the scale
  that the run then needs to cross the cloud.
- **Two strengths work best.** A weak prior everywhere, and a tight one
  where vision is starved (fewer than 150 tracked points in the frame),
  give the best mean and the best worst case, under 1 m on all 13. The easy
  runs still pay something: archaeo_06 0.16 -> 0.53 m, harbor_06 0.08 ->
  0.17 m.
- **Caveat:** these settings were chosen on the same 13 runs they are
  scored on. The 150-point threshold suits this camera (640x512 / 968x608,
  Basalt's default detector grid).

**Recommended at this point (revised below after a held-out check):** `configs/basalt/variants/field/field_config_loose_klt.json
--mono --static-hold --depth-csv FILE --velocity-prior-sigma 0.7
--velocity-prior-max-obs 150 --velocity-prior-starved-sigma 0.3`.

## Held-out check: the two-strength prior was overfit

The prior settings above were chosen on the 13 runs they were scored on.
These four deep-site runs were never used for tuning: archaeo_01, 04, 07
and 10, 63-136 m each, longer than the tuning runs. ATE SE(3) in metres
(Sim(3) scale in brackets):

| Sequence | Length | aqualoc_config, no prior | field loose-KLT + static start, no prior | + `--velocity-prior-sigma 0.5` | + two-strength prior (0.7 / 0.3 below 150 obs) |
|---|---:|---:|---:|---:|---:|
| archaeo_01 | 63 m | **0.37** (0.95) | 0.97 (0.89) | 0.81 (0.86) | 2.62 (1.09) |
| archaeo_04 | 134 m | **0.46** (1.03) | diverged | 1.32 (0.90) | 0.54 (1.00) |
| archaeo_07 | 131 m | **0.25** (1.00) | 0.31 (1.01) | 2.57 (1.00) | 1.32 (1.05) |
| archaeo_10 | 136 m | diverged | 4.63 (0.68) | **3.09** (0.94) | 6.59 (0.55) |
| mean (diverged) | | 0.36 (1) | 1.97 (1) | 1.95 (0) | 2.77 (0) |

- **The two-strength prior does not hold up.** It was the best setting on
  the 13 tuning runs, and it is the worst one on held-out data. The
  extra threshold and second sigma were fitted to those 13 runs.
- **What holds up is that a velocity prior prevents divergence.** With
  either prior no run diverged, on all 17 runs. Without one, archaeo_10
  diverges (and archaeo_04 with the loose KLT config).
- **What does not hold up is the prior's accuracy gain.** Without a prior,
  `aqualoc_config.json` is the most accurate on three of the four held-out
  runs, at 0.25-0.46 m.
- **Over all 17 runs:**
  - no prior (`aqualoc_config.json` + depth): mean 0.83 m, 1 diverged
  - always-on 0.5 m/s prior (field loose-KLT config): mean 0.87 m, none diverged
  - two-strength prior: mean 1.03 m, none diverged
- **archaeo_10 is hard for every setting** (best 3.09 m); see the next
  section.

**Recommended (revised after the held-out check):** for robustness,
`field_config_loose_klt.json --mono --static-hold --depth-csv FILE
--velocity-prior-sigma 0.5` (no divergence in 17 runs, mean 0.87 m). For
accuracy when an occasional divergence is acceptable, `aqualoc_config.json
--mono --depth-csv FILE` (mean 0.83 m, 1 of 17 diverged). The
two-strength flags stay available but are not recommended.

## archaeo_10: a scale collapse that only the strict KLT check avoids

With the recommended setup, archaeo_10's error jumps from about 1 m to
5-7 m between 430 s and 460 s, and never recovers.

- **What happens:** from about 430 s, the VIO's displacement per 10 s
  falls to 0.2-0.5 m, while the ground truth moves 0.9-2.3 m. The scale
  has collapsed to about a quarter.
- **The images are fine.** The amphora pile is richly textured. The median
  image motion stays at 1.3-2.4 px per frame, and only 1-16% of tracks
  deviate from it by more than 3 px. The camera visibly moves, and the
  estimate does not.
- **Just before the collapse, the outlier filter removes 428 landmarks**
  in 10 s (420-430 s). That is its largest burst in the run. Marine snow
  and a fish cross the image there.
- **The ground truth has a 9 s gap** (446.9-455.9 s). COLMAP registered no
  images in it. Its 2.6 m step across the gap is a plausible 0.29 m/s, and
  the depth sensor agrees (1.6 m). So the gap is not an error in the
  ground truth.

Variants on archaeo_10 (field loose-KLT config + static start + depth +
0.5 m/s prior, changing one thing):

| Variant | ATE |
|---|---:|
| as recommended | 3.09 |
| no outlier filter | 85.7 |
| filter at 3 px | 4.56 |
| depth sigma 0.02 m instead of 0.05 | 2.30 |
| **strict KLT check (0.2 px)** | **0.34** |

The strict check fixes archaeo_10, but it does not generalize. With the
same strict check on all 17 runs:

| | aqualoc_config, no prior | loose KLT + 0.5 prior (recommended) | strict KLT + 0.5 prior |
|---|---:|---:|---:|
| 13 tuning runs | 0.94 | **0.54** | 0.67 |
| 4 held-out runs | **0.36** (1 diverged) | 1.95 | 2.40 |
| all 17 | 0.83 (1 diverged) | **0.87** | 1.08 |

It makes archaeo_01, 04 and 07 worse by 0.6-2.2 m than the recommended
setting, and by 2.6-2.9 m than no prior. The deep-site runs react
strongly to small changes (archaeo_02 earlier did the same), so a single
run that one setting fixes is weak evidence for that setting. The
recommendation stays the loose KLT check with the 0.5 m/s prior.

## Online SLAM with the field priors

`basalt_euroc_online_slam_demo` takes the same flags (they force the serial
replay). On harbor_02 (69 m), with the field loose-KLT config, mono:

| | VIO | Online SLAM (loops) |
|---|---:|---:|
| `--depth-csv` | 0.21 m | **0.054 m** (12) |
| + static hold and the two-strength prior | 0.25 m | 0.136 m (8) |

The mapper's loop closures help a lot in the harbor. As in VIO, the prior
costs a little on an easy run.

### Why 250 loops do not fix archaeo_07

With the field SLAM recipe archaeo_07 stays at 3.8 m online (VIO 3.7 m)
and 4.3 m in the final keyframe map, despite about 250 accepted loops.
The error is one excursion: from 90 to 200 s the vehicle moves at
0.2-0.5 m/s (ground truth) while the VIO with `--velocity-prior-sigma 0.5`
moves at 0.03-0.15 m/s, and the position is 10 m off at 165 s.

- **It is the velocity prior, not vision.** The frames keep 130-460
  tracked points in that interval. The same VIO without the prior gets
  0.31 m (with it: 2.57 m, serial replay).
- **The map cannot undo it.** The VIO factors carry "hardly moving" as
  metric information, and mono vision has no scale to oppose it. Weaker
  VIO factors in the mapper (deterministic, `--relative-pose-weight` 0.3 /
  0.1) give 3.80 / 4.05 m, against 3.80 m.
- So the fix belongs in the VIO motion model, not in the mapper.
  The prior is still what keeps archaeo_10 and archaeo_02 from diverging
  (see above).

## Notes on the data

- **Cameras:** the harbor camera is a fisheye (equidistant, resampled to
  Double Sphere, fit RMS 0.26 px). The deep-site camera is
  radial-tangential, undistorted to a pinhole with the same intrinsics.
- **Clocks:** image and ground-truth stamps are moved onto the IMU clock
  with Kalibr's `timeshift_cam_imu` (-40 ms in the harbor, -54 ms at the
  deep site).
- **Ground-truth sampling:** the ground truth samples every 5th image in
  the harbor and every 20th at the deep site.
- **The static-start settings:** they matter at the deep site, where they
  are what rescues three of the four baseline divergences without depth.
  On archaeo_06 the vehicle is already moving at the first frame (the hold
  ends at frame 0), so the gain there comes from the averaged initial tilt
  and biases.

## Reproduce

```bash
D="https://seafile.lirmm.fr/d/79b03788f29148ca84e5/files/?dl=1&p="
curl -L -o h1.tar.gz "$D/Harbor_sites_sequences/harbor_sequence_01_raw_data.tar.gz"
for f in harbor_imu_camera_calib.yaml harbor_imu_noises.yaml; do
  curl -L -o $f "$D/Harbor_sites_sequences/harbor_calibration_files/$f"; done
curl -L -o gt1.txt "$D/Harbor_sites_sequences/harbor_groundtruth_files/new_harbor_colmap_traj_sequence_01.txt"
mkdir h1 && tar xzf h1.tar.gz -C h1
python3 scripts/aqualoc_to_euroc.py --raw h1/raw_data --calib harbor_imu_camera_calib.yaml \
  --noises harbor_imu_noises.yaml --groundtruth gt1.txt --out /data/aqualoc/harbor_01

S=/data/aqualoc/harbor_01
target/release/examples/basalt_euroc_vio_demo --euroc-dir $S --calibration $S/calibration.json \
  --config configs/basalt/variants/aqualoc/aqualoc_config.json --mono \
  --depth-csv $S/mav0/depth0/data.csv --out-dir target/aq_h1 --no-trace --no-marg-data
python3 scripts/fomo_eval.py --sequence $S --estimate target/aq_h1/trajectory.tum
```

The deep-site files are under `Archaeological_site_sequences/`
(`archaeo_sequence_N_raw_data.tar.gz`, `archaeo_*` calibration,
`new_archaeo_colmap_traj_sequence_0N.txt`). AQUALOC is for research use;
the data stays outside the repository.

## Open

- **The velocity prior** still costs 0.1-0.4 m on the easiest runs
  (archaeo_06, harbor_06), even in its two-strength form.
- **archaeo_09** stays near 3 m with Sim(3) scale 1.46.
- **Marine snow:** the landmark filter handles it well enough to stop
  the divergences. A frontend that rejects tracks inconsistent with
  the IMU rotation (particles move on their own) would act earlier.
- **Depth lever arm:** the depth sensor's offset from the IMU, and the
  sensor's lag, are ignored.
