# Integrity monitoring of map localizations

Status: **experimental, opt-in** (2026-12-12). The fix integrity is measured
on EuRoC ([below](#measured-on-euroc-2026-12-12)); the odometry-correction
parts on synthetic data only. Every default output is unchanged.

A localization against a map (a *fix*) has so far been accepted on its inlier
count, the spread of its inliers over the image (`min_inlier_cells`) and its
agreement with the odometry (`OdomCorrection`'s metre / degree gates). None
of these says how **well** the inliers determine the pose, or whether they
**agree** with it to within the keypoint noise, and the published covariance
is a fixed number that grows with travel. `visloc_localization::pose_integrity`
answers both from the inliers' reprojection Jacobians, with the classical
tools of navigation integrity monitoring (GNSS RAIM, geodetic network
adjustment):

| Quantity | Method | Use |
| --- | --- | --- |
| Pose covariance | Gauss-Newton: `Σ = (Jᵀ J / σ²)⁻¹`, pose perturbed in the map frame; scaled by the residuals' variance factor when it exceeds 1 | the fix's real uncertainty, e.g. for `map_fix` and a downstream EKF |
| Degeneracy | eigen-decomposition of the information matrix, rotation scaled by the median depth (Zhang & Singh, ICRA 2016, the analysis LOAM uses) | the least determined motion and its 1-sigma (m) |
| Fault detection | global test of least-squares RAIM: `T = Σ \|rᵢ\|² / σ²` against the `1 − P_fa` quantile of χ²(2n − 6) (Brown 1992; Walter & Enge 1995) | a pose its inliers do not support |
| Fault identification | Baarda's data snooping: normalized residual `wᵢ² = rᵢᵀ Cᵢ⁻¹ rᵢ`, `Cᵢ = σ² I − Jᵢ Σ Jᵢᵀ` | the inlier most likely at fault |
| Protection level | slope-based RAIM for 2-D measurements (Brown & Chin 1998): the largest horizontal error a fault on one inlier causes before the test detects it with probability `1 − P_md`, or the fault-free `K·σ` bound | an upper bound on the horizontal error of an accepted fix |
| Innovation test | `position_nis`: normalized innovation squared of a fix against a predicted position (Bar-Shalom) | the odometry correction's χ² gate ([below](#the-odometry-corrections-chi-square-gate)) |

Everything is linearized at the estimated pose and assumes independent,
isotropic Gaussian keypoint noise; map landmarks are taken as exact (their own
error shows up as extra residual and, with `scale_by_residuals`, a larger
covariance). The χ² quantiles are exact (Wilson-Hilferty refined by Newton on
the incomplete gamma function).

## What it catches, and what it does not

- **Caught:** a pose that RANSAC accepted but whose inliers fit it worse than
  the noise allows (a wrong pose fitted to a mix of right and wrong matches,
  biased keypoints, a map that moved), and poses that are poorly determined
  even when right (inliers bunched far away, along a corridor, on one plane
  seen edge-on). The latter is what `min_inlier_cells` approximates; the
  covariance measures it directly, along with the direction that is weak.
- **Not caught by the residual test:** a wrong pose that its inliers fit
  *perfectly*, as with perceptual aliasing (two identical rooms, repeated
  façades): every inlier agrees with the wrong pose. Only a prior can catch
  that, which is what the odometry gates do; `position_nis` gives them a
  χ² form once the prediction has a covariance.
- The protection level bounds a fault on **one** inlier. Several coordinated
  wrong inliers are the aliasing case above.

## Checked on synthetic data

`pipelines/localization/src/integrity.rs` tests, with a pinhole camera and
random scenes:

- Over 400 Gauss-Newton refits to pixels with 1 px Gaussian noise, the
  camera centre's empirical variance is within 0.8–1.25 of the predicted one
  on every axis, and the residual test fires on at most 3 of the 400
  (`P_fa = 10⁻³`).
- A pose moved 3 cm fails the residual test; a 7.8 px fault on one of 40
  inliers is named by data snooping.
- 40 inliers bunched in 5% of the view 30 m away: position 1-sigma above
  0.5 m, against under 2 cm for a spread view at 2–8 m.
- Each of 30 inliers biased in turn (4 directions, 2–16 px): whenever the
  residual test passes, the horizontal error of the refit stays below the
  protection level.

`ros2/visloc-ros2`'s `integrity_reports_gates_and_publishes_the_fix_covariance`
runs it through `MapLocalizer` on a synthetic saved map: a clean view passes
with a few-millimetre 1-sigma and its covariance on `map_fix`; keypoints
jittered by ±2 px (inside the 3 px RANSAC threshold, four times the modelled
0.5 px) still localize but fail the residual test and are turned down, with a
`WARN` on diagnostics.

## Measured on EuRoC (2026-12-12)

Map: `basalt_euroc_online_slam_demo --save-map` on MH_01 (README
configuration; 195 s on 4 cores). Queries: MH_02 and MH_03 localized in it
with `basalt_euroc_localize_demo --min-inliers 12 --dump-inliers`, so the
weak fixes a 30-inlier gate would drop are kept for scoring. Ground truth is
brought into the map frame by the map→GT transform fitted once on the MH_01
SLAM trajectory (`--mode fixed`), nothing fitted to the scored fixes. The
baseline reproduces the page's numbers: MH_02 80.8% localized at ≥ 30
inliers, 1.78 cm RMSE (documented: 81.2%, 1.83 cm).

**The keypoint-only covariance is about 3× too optimistic.** On MH_02 the
residuals imply 0.65 px keypoint noise, yet at 1 px the predicted 1-sigma
(5 mm median) is far below the error (13 mm median): NEES mean 51 against 3,
15% of fixes inside the 68% ellipsoid, and 5.8% of fixes beyond their
protection level. The fix error is dominated by the map's own landmark error
(the MH_01 SLAM has 1.5 cm ATE), which keypoint noise does not model.
`map_position_stddev_m` adds it:

| MH_02, 1 px keypoints | NEES mean (3 = calibrated) | inside 68 / 95 / 99% | beyond protection level |
| --- | ---: | --- | ---: |
| keypoint noise only | 51.3 | 15 / 38 / 47% | 5.8% |
| + 1.0 cm map | 2.5 | 79 / 94 / 97% | 0.57% |
| + 1.2 cm map | 1.9 | 85 / 96 / 99% | 0.28% |

On MH_03 (held out: a medium flight partly outside the map, with fixes up
to 2.07 m off at ≥ 12 inliers) 1.0 cm gives 71 / 87 / 92%: the core holds,
the tail is the wrong fixes below. The protection level is exceeded by
0.6% of fixes on both, above its 0.1% design value: it does not yet bound
the error as RAIM intends, and should not be used as a hard bound.

**The residual test does not catch wrong fixes here.** At 1 px it passes
99.9% of MH_02's and MH_03's fixes, the 2 m errors included: a wrong pose
from a self-consistent set of wrong matches fits them well, as expected
above. At 0.65 px (the residuals' median scale) it fails 17% of MH_02's
fixes and 15% of MH_03's, against 0.1% designed: the residuals' scale varies
from frame to frame more than one sigma allows.
Keep `integrity_residual_test` off for these maps.

**The predicted stddev is the useful signal.** It ranks the error better
than the inlier count (Spearman 0.50 vs 0.48 on MH_02, 0.77 vs 0.65 on
MH_03). As a gate (with the 1 cm map term), on all four Machine Hall queries
in the MH_01 map (MH_04 and MH_05 fetched afterwards as held-out checks):

| Gate: fixes, > 10 cm, RMSE, max | MH_02 | MH_03 | MH_04 | MH_05 |
| --- | --- | --- | --- | --- |
| ≥ 12 inliers | 2815, 1, 2.04, 10.0 cm | 1430, 131, 15.6, 207 cm | 212, 16, 6.62, 47.6 cm | 266, 17, 6.83, 42.8 cm |
| ≥ 30 inliers (default) | 2417, 0, 1.78, 9.7 cm | 1212, 5, 2.10, 19.0 cm | 90, 0, 3.78, 9.0 cm | 171, 2, 5.13, 21.6 cm |
| ≥ 12, stddev ≤ 2.0 cm | 2699, 0, 1.89, 9.7 cm | 1188, 0, 1.80, 8.8 cm | **59**, 0, 3.43, 7.7 cm | **111**, 1, 5.00, 10.6 cm |
| ≥ 12, stddev ≤ 2.5 cm | 2760, 0, 1.94, 9.7 cm | 1213, 2, 1.91, 11.5 cm | 99, 0, 3.99, 9.3 cm | 183, 2, 4.88, 10.6 cm |
| **≥ 30, stddev ≤ 2.5 cm** | 2417, 0, 1.78, 9.7 cm | 1192, 1, 1.86, 10.3 cm | 68, 0, 3.46, 7.7 cm | 146, 1, 4.80, 10.6 cm |

- **A stddev gate in place of the inlier count does not generalize.** 2.0 cm,
  picked by scanning MH_02 and MH_03, beats the default there but drops
  a third of the fixes on MH_04 and MH_05, the flights farther from the
  map's viewpoints, whose fixes are less certain even when right.
- **A stddev gate on top of the default does.** `min_inliers 30` with
  `integrity_max_position_stddev_m 0.025` is never worse in its worst case
  on any of the four and halves it on two (MH_03 19.0 → 10.3 cm, MH_05
  21.6 → 10.6 cm), with equal or lower RMSE, for 0%, 1.7%, 24% and 15% of
  the fixes. This is for fixes on their own: with the VIO between fixes it
  does not help (see [With VIO on EuRoC](#with-vio-on-euroc-2026-12-12)).
- 2.5 cm was also chosen after seeing all four; it stays opt-in until other
  environments (the Vicon rooms, the people sequences) confirm it.

Reproduce (CPU only):

```bash
D=/path/to/euroc R=runs
target/release/examples/basalt_euroc_online_slam_demo --euroc-dir $D/MH_01_easy \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir $R/mh01_slam --save-map $R/mh01_map
target/release/examples/basalt_euroc_localize_demo --map $R/mh01_map \
  --euroc-dir $D/MH_03_medium --out-dir $R/mh03 --min-inliers 12 \
  --dump-inliers $R/mh03/inliers.csv
target/release/examples/map_fix_integrity_eval --map $R/mh01_map --run $R/mh03 \
  --map-stddev-m 0.01 --out $R/mh03_integrity.csv
python3 scripts/evaluate_fix_integrity.py --integrity $R/mh03_integrity.csv --sigmas 1 \
  --ground-truth $D/MH_03_medium/mav0/state_groundtruth_estimate0/data.csv \
  --align-estimate $R/mh01_slam/trajectory_online.tum \
  --align-ground-truth $D/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv
```

## Not measured yet

- The stddev gate and the calibrated χ² spread on the people sequences of
  `docs/dynamic_obstacle_localization.md`, and on other odometries (wheels,
  monocular VIO): the spread measured below is the stereo VIO's on EuRoC.
- The CUSUM against faults other than a sensor's clock or extrinsic: a
  map that has changed, people in view. (Dropped sensor messages are the
  sensor watchdog's.)
- The sensor watchdog on live drivers, where messages arrive in bursts and
  the transport drops some on its own.
- What drove the accelerometer-bias estimate up on TUM-VI's outdoor walks:
  not being outside as such (on Newer College's 26-minute walk it followed
  the ground truth's bias within 0.07 m/s²,
  [Newer College](#outdoors-with-ground-truth-newer-college-2026-12-13)), and
  not the IMU's temperature consistently. The gyroscope bias does follow
  the temperature.
- How much a real loss of view costs the VIO: TUM-VI's
  [tube slides](#a-real-loss-of-view-on-a-second-platform-tum-vi-slides-2026-12-30)
  are flagged, but have no ground truth inside. The flag's weakest axis did
  not point along the drift on
  [Newer College](#degeneracy-of-the-vio-itself-newer-college-2026-12-20).
- RANSAC keeps only residuals under its threshold (3 px), which truncates the
  χ² distribution: the test is conservative there, and more so for a large
  `pixel_sigma`.

## The odometry correction's chi-square gate

`OdomCorrection` keeps `map -> odom` from the fixes. By default it accepts a
fix whose position lies within `gate_m + gate_per_m · travel` (0.15 m +
0.05 m/m) and whose yaw lies within a degree gate of where the offset puts the
odometry, then averages the accepted fixes of the last `window_s` with equal
weights. With `chi2_gate_probability` set and a covariance given with each fix
(`add_fix_with_covariance`, in the node the integrity covariance):

- **Gate:** the normalized innovation squared of the fix's position and yaw,
  over the fix's covariance plus the offset's own (`chi2_offset_stddev_m`
  growing by `chi2_drift_per_m` per metre of travel, and the same for yaw),
  against the χ²(4) quantile. The defaults are a third of the metre and
  degree gates, so a fix with no uncertainty of its own meets about the old
  gate at 3σ. Fixes without a covariance (weak ones) keep the metre gate.
- **Weighted offset:** each accepted fix weighs by its information
  (covariance plus the offset's floor), so a fix that is poorly determined
  along a corridor moves the offset only across it.

With no covariance given, outputs are bit-identical to the metre gate (tested).

**What the synthetic runs show** (`odom_correction` tests; 300 fixes, 60% of
them sharp at 1 cm, 40% determined to 1 cm across but 25 cm along a random
horizontal axis, errors drawn from those covariances): the offset's RMS error
falls from 8–13 mm with the metre gate to 2.7–3.9 mm on five seeds. Ablating
the gate (probability 1 − 10⁻¹⁵, so every fix passes) gives the same numbers:
**the gain is the weighted offset, not the gate.** The gate turns down a fix
whose error is large *for its claimed covariance*, e.g. a sharp fix 8 cm off
with a 1 cm offset σ (tested); with the default 5 cm offset σ and 0.4 m of
travel per fix, 10 cm errors on 10% of sharp fixes were not turned down
(NIS about 12 against a threshold of 18.5) and the gate did not improve on the
weighted offset. How tight `chi2_offset_stddev_m` can be is a property of the
odometry and must be measured on real data: for the stereo VIO on EuRoC
the default is about 6× too wide (see
[With VIO on EuRoC](#with-vio-on-euroc-2026-12-12)).

## Sequential consistency check (CUSUM)

The per-fix gate and `recover_after` (that many fixes rejected in a row)
react to fixes that are *far* off. A run of fixes that are each only
*somewhat* off — a map pose sliding slowly, an odometry whose scale drifts,
covariances that are systematically too optimistic — passes both: each NIS
stays under the gate. `ChiSquareCusum` accumulates that evidence with Page's
CUSUM (Page 1954; Basseville & Nikiforov 1993) on the log-likelihood ratio of
a variance change: under H0 each NIS is χ²(4), under H1 it is `s · χ²(4)`;
each adds `ℓ = −2 ln s + (x/2)(1 − 1/s)` to `S = max(0, S + ℓ)`, and `S > h`
raises an alarm. Each NIS is clipped at the χ²(4) 0.999 quantile first, so one
gross outlier (the gate's job) cannot raise an alarm alone; three in a row do,
like `recover_after` 3.

With `s = 4`, `h = 10` (the defaults; `sequential` tests, Monte Carlo):

| NIS stream | CUSUM | 3 rejected in a row at the 0.999 gate |
| --- | --- | --- |
| consistent, χ²(4) | no alarm in 200 runs of 2,000 fixes | — |
| innovations 2× their covariance (variance ×4) | alarm after 5.8 fixes on average | — |
| innovations 1.4× (variance ×2) | alarm after 32 fixes on average | fired 3 times in 20,000 fixes |

In `OdomCorrector` (`MapLocalizeOptions::consistency`) it watches every full
fix that comes with a covariance; a new or replaced offset restarts it. An
alarm is counted and reported and, with `recover`, also asks the VIO to reset
like `recover_after` does. Tested on 150 fixes claiming 1 cm: no alarm when
they scatter by 1 cm, alarms when they scatter by 4 cm while the metre gate
still accepts more than 140 of them. `OdomCorrection::last_nis` is reported
for any fix with a covariance, whether or not the χ² gate is on; its spread
for the prediction comes from the `chi2_*` fields either way, so the
alarm's sensitivity depends on `chi2_offset_stddev_m` as the gate's does, and
must be measured on real data (done for the stereo VIO on EuRoC below).

## With VIO on EuRoC (2026-12-12)

`basalt_euroc_localize_demo --vio --integrity-map-stddev-m 0.01` passes each
full fix's covariance to the correction and logs one row per fix in
`fix_nis.csv`: its NIS, the innovation (fix minus the correction's
prediction: position, and yaw of `map -> odom`) and the odometry travel since
the last fix used. `--fix-chi2-gate P`, `--fix-chi2-sigma` and `--consistency`
turn on the gate, set the correction's spread, and run the CUSUM.

Runs: MH_02 to MH_05 in the MH_01 map, stereo VIO, every 5th image
localized, matching map-wide (`--localize-every 5 --initial-localize-every 5
--projection-radius-px 0`, the command in
[basalt_map_localization.md](basalt_map_localization.md)). The map pose of
every frame is scored against ground truth as above. About 100 s per sequence
on 4 cores.

**Passing the covariance without a gate changes nothing.** The map poses are
byte-identical to the run without it on all four (checked).

**The default spread is about 6× too wide in stddev.** With
`chi2_offset_stddev_m` 5 cm + 1.7 cm/m and 1° + 0.33°/m, the fixes' NIS
averages 0.11 / 0.19 / 0.36 / 0.49 on MH_02–05, where χ²(4) averages 4. The
0.999 gate never fires (0 of 799 fixes). The CUSUM looks for a variance
*above* the model's, so it could only see a fault of about 36× the variance.
The innovations themselves: median 1.0–1.4 cm on MH_02 / MH_03 with 0.1 m of
travel between fixes, and 0.02–0.04° in yaw.

**Calibrated spread.** A maximum-likelihood fit of `a + b · travel` (position)
and the same for yaw, to the innovations of MH_02 + MH_03 with each fix's own
covariance included, gives 0 cm + 2.7 cm/m and 0.016° + 0.24°/m. The
innovations are heavy-tailed: the fit leaves 1.2–2% of fixes over the 0.999
quantile, against 0.1% expected. So the spread is rounded up to
`--fix-chi2-sigma 0.005,0.03,0.1,0.25` (0.5 cm + 3 cm/m, 0.1° + 0.25°/m).
With it, NIS averages 1.6 / 1.8 on MH_02 / MH_03 and, held out, 2.9 / 3.8 on
MH_04 / MH_05.

Map pose of every frame, RMSE / p95 / max (cm), and the number of fixes the
gate turned down:

| Run | MH_02 | MH_03 | MH_04 | MH_05 |
| --- | --- | --- | --- | --- |
| Metre gate (default) | 2.12 / 4.27 / 6.0 | 5.20 / 9.62 / 11.9 | 23.37 / 44.88 / 48.5 | 14.17 / 24.31 / 28.5 |
| χ² gate 0.999, default spread | 2.12 / 4.28 / 6.0, 0 | 5.21 / 9.63 / 11.9, 0 | 23.37 / 44.86 / 48.4, 0 | 14.16 / 24.27 / 28.5, 0 |
| χ² gate 0.999, calibrated spread | 2.10 / 4.26 / 6.0, 2 | **5.10 / 9.20** / 11.9, 2 | 23.41 / 44.79 / 48.4, 0 | 14.23 / 24.17 / 28.3, 0 |
| χ² gate 0.999, ML spread | 2.09 / 4.24 / 6.0, 7 | 5.11 / 9.19 / 11.9, 4 | 23.31 / 44.55 / 48.1, 0 | 14.32 / 24.46 / 28.6, 3 |
| Fixes with stddev > 2.5 cm dropped | 2.12 / 4.27 / 6.0, 0 | 5.63 / 10.16 / 14.7, 3 | 23.33 / 44.52 / 48.1, 4 | 14.35 / 24.12 / 28.1, 5 |

- **The calibrated gate turns down the right fixes, but there are few to turn
  down.** Applied open loop to the default run's accepted fixes, it turns down
  5. Their median error against ground truth is 7.4 cm on MH_02 and 11.3 cm on
  MH_03, against 1.1–1.3 cm for the fixes it keeps, and 4 of the 5 are among
  the 10 fixes over 5 cm. In the runs themselves, MH_03 improves by 0.1 cm
  RMSE (p95 9.6 → 9.2 cm); elsewhere the change is within ±0.06 cm.
- **The error on MH_04 / MH_05 is not of a kind the NIS sees.** There the VIO
  goes long stretches without a fix (18 and 37 full fixes in the whole
  flight). On MH_05, 17 of the 37 fixes are more than 5 cm off yet agree with
  the VIO's prediction to within their spread. That is a bias shared by the
  map region and the correction, not an inconsistent fix.
- **The stddev gate hurts with the VIO.** Dropping fixes over 2.5 cm halved
  the worst error of fixes on their own, but here it lengthens the VIO's
  stretches without a fix: MH_03 goes from 5.20 to 5.63 cm RMSE (max 11.9 →
  14.7 cm). Use it for fixes on their own, not in front of the correction.
- The weighted offset (on whenever the gate is) changes nothing visible here:
  the stereo VIO's fixes are all similarly sharp (median stddev 1.1 cm on
  MH_02 / MH_03).

**CUSUM.** With the calibrated spread, there was no alarm in the 799 fixes of
the four runs; the ML spread gave 3 (on MH_03 and MH_05). To test detection,
faults were injected into the logged innovations of MH_02 / MH_03 from the
middle of the run on, 100 draws each. This is open loop: the correction does
not react to the faults.

| Fault from the midpoint | Detected (MH_02 / MH_03) | Delay, median fixes (MH_02 / MH_03) |
| --- | --- | --- |
| fix noise 2× its covariance (variance ×4) | 100 / 100% | 59 / 39 |
| fix noise 3× | 100 / 100% | 6 / 4 |
| 0.5° yaw step | 100 / 100% | 6 / 5 |
| 5 cm position step | 100 / 100% | 7 / 6 |
| 2 cm position step | 29 / 69% | 228 / 43 |

At 4 fixes per second, 6 fixes is 1.5 s. Variance ×4 is caught after 6 fixes
on synthetic χ²(4) but after 40–60 here. With the spread rounded up, the
nominal NIS averages 1.6–1.8 rather than 4, so the fault first has to bring
the NIS up to what the model already expects. The steps in position and yaw
are an upper bound: in a real run the correction would absorb a step into
its offset over its 5 s window.

**What to use:** with stereo VIO, `--fix-chi2-gate 0.999 --fix-chi2-sigma
0.005,0.03,0.1,0.25 --consistency` (node: `fix_chi2_gate 0.999`,
`fix_chi2_offset_stddev_m 0.005`, `fix_chi2_drift_per_m 0.03`,
`fix_chi2_offset_yaw_stddev_deg 0.1`, `fix_chi2_yaw_drift_per_m_deg 0.25`,
`consistency true`). It is cheap and turns down the few bad fixes. Its CUSUM
was quiet on all four flights and caught fixes 3× noisier than they claim in
about 1.5 s. The defaults stay as they are: the spread belongs to the
odometry and has to be measured for each one.

```bash
target/release/examples/basalt_euroc_localize_demo \
  --map runs/mh01_map --euroc-dir $D/MH_03_medium --out-dir runs/mh03_vio_chi2 \
  --vio --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --localize-every 5 --initial-localize-every 5 --projection-radius-px 0 \
  --integrity-map-stddev-m 0.01 --fix-chi2-gate 0.999 \
  --fix-chi2-sigma 0.005,0.03,0.1,0.25 --consistency
```

## Against sensor faults on EuRoC (2026-12-12)

The injected faults above are open loop. Here the sensors themselves are
broken and the whole pipeline runs on them (`scripts/make_euroc_faults.py`),
with two kinds of fault a deployed system meets:

- **Camera-IMU clock offset:** the IMU timestamps are shifted by 10 or 30 ms,
  either for the whole run or from the middle of it (`imu30ms_mid`: a fault
  with an onset).
- **Wrong camera-IMU extrinsic:** the stereo rig is rotated by 1° or 3° in
  the calibration. The same wrong calibration serves the VIO and the fixes'
  camera-to-IMU transform, as it would in a deployment.

Each fault runs once with the defaults and once with the recommended
`--integrity-map-stddev-m 0.01 --fix-chi2-gate 0.999 --fix-chi2-sigma
0.005,0.03,0.1,0.25 --consistency`. Same map and settings as above, MH_02 and
MH_03. The table gives map pose RMSE / max (cm) with the defaults, then with
the recommended settings, plus the fixes' mean NIS and the CUSUM alarms:

| Fault | MH_02 default → recommended | NIS mean | Alarms | MH_03 default → recommended | NIS mean | Alarms |
| --- | --- | --- | --- | --- | --- | --- |
| none | 2.12 / 6.0 → 2.10 / 6.0 | 1.6 | 0 | 5.20 / 11.9 → 5.10 / 11.9 | 1.8 | 0 |
| clock 10 ms | 2.38 / 6.8 → 2.35 / 6.8 | 1.8 | 0 | 7.79 / 28.2 → 7.74 / 28.3 | 2.1 | 1 |
| clock 30 ms | 3.15 / 23.4 → 3.14 / 23.4 | 3.8 | 2 | 19.25 / 72.7 → 19.18 / 72.6 | 5.1 | 3 |
| clock 30 ms from the middle | 2.42 / 8.5 → 2.40 / 8.5 | 1.0 → 4.4 | 1, 22.5 s after onset | 11.84 / 47.4 → 11.80 / 47.4 | 1.0 → 5.2 | 2, first 55 s after onset |
| extrinsic 1° | 2.81 / 7.4 → 2.78 / 7.0 | 2.9 | 1 | 6.98 / 16.0 → 6.86 / 16.0 | 2.5 | 1 |
| extrinsic 3° | 6.07 / 16.6 → 5.84 / 14.8 | 8.5 | 42 | 15.29 / 41.2 → 14.99 / 41.2 | 7.3 | 14 |

- **The NIS sees every fault.** Its mean rises with the size of the fault on
  both flights. With a fault from the middle, it goes from 1.0 before the
  onset to 4.4–5.2 after.
- **The CUSUM, as recommended, catches gross faults, and late.** A 3°
  extrinsic error raises 14–42 alarms and a 30 ms clock offset 2–3. But on
  MH_03 with the fault from the middle, the map pose was off by more than
  10 cm 0.4 s after the onset, while the first alarm came 55 s later. The
  10 ms and 1° faults raise at most one alarm per flight, although they add
  up to 16 cm to the worst error on MH_03.
- **The gate does not fix the error.** The recommended settings change the
  RMSE by at most 0.3 cm. A wrong calibration or clock is not something to
  gate around: the alarm is the useful output.
- **A more sensitive CUSUM is quicker but raises false alarms.** The alarm
  does not feed back into a run, so the CUSUM was replayed exactly on the
  logged NIS with other settings. Scaling the NIS by 2, about what a spread √2
  tighter does, catches the mid-run fault 4.3 s (MH_02) and 4.5 s
  (MH_03) after the onset. It also raises 6 alarms on the four healthy flights
  (8.4 min in all; 4 of them on MH_03).
- **A moderate fault looks like a hard flight.** With the recommended spread,
  healthy MH_04 and MH_05 have a mean NIS of 2.9 and 4.2. That is the same
  level as MH_02 with a 30 ms clock offset (3.8). A threshold on the NIS
  alone cannot tell the two apart, whether it is a gate, a CUSUM or a mean.
  The difference shows over time: a fault keeps the NIS up for the rest of
  the flight, while a hard stretch passes. That is what the CUSUM's `h`
  trades off.

Reproduce:

```bash
F=runs/faults
python3 scripts/make_euroc_faults.py imu-shift --sequence $D/MH_03_medium \
  --out $F/MH_03_medium_imu30ms_mid --shift-ms 30 --from-fraction 0.5
python3 scripts/make_euroc_faults.py extrinsic \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --out $F/calib_rot3deg.json --rotate-deg 3
# then the VIO command above with --euroc-dir $F/MH_03_medium_imu30ms_mid,
# or with --calibration $F/calib_rot3deg.json; fix_nis.csv has the NIS and
# the CUSUM, and the log a line per alarm.
```

## The VIO's own health next to the NIS (2026-12-12)

The NIS compares the VIO with the map. A moderate fault and a hard but
healthy flight both raise it, so the NIS cannot tell them apart. The VIO's
own state can. `basalt_euroc_localize_demo --vio-health FILE` logs, per frame:

- the tracks connected to the window and the new ones;
- the window's landmarks;
- how far the window optimization moved the newest frame's IMU-propagated
  state (position, rotation, velocity);
- the bias estimates: the norms, and the accelerometer bias and the velocity
  as vectors (`accel_bias_x..z` in the IMU frame, `velocity_x..z` in the
  VIO's world frame; columns added 2026-12-13, after the others).

It is measurement only: with it on, the map poses are byte-identical to the
same runs without it (checked on four).

Medians over each run, past its first 5 s (the runs of
[Against sensor faults](#against-sensor-faults-on-euroc-2026-12-12), with the
recommended settings):

| Run | Connected tracks | Rotation correction (mdeg) | Position correction (mm) | Accel. bias (m/s²) | NIS mean |
| --- | --- | --- | --- | --- | --- |
| healthy MH_02 / 03 / 04 / 05 | 160 / 134 / 127 / 137 | 9.4 / 10.7 / 11.4 / 10.2 | 0.75 / 1.22 / 1.41 / 1.30 | 0.025–0.029 | 1.6 / 1.8 / 2.9 / 4.2 |
| clock 10 ms (MH_02 / 03) | 161 / 134 | 21.0 / 23.7 | 1.51 / 2.33 | 0.039 / 0.026 | 1.8 / 2.1 |
| clock 30 ms | 159 / 134 | 57.6 / 64.9 | 3.59 / 6.18 | 0.044 / 0.051 | 3.8 / 5.1 |
| clock 30 ms from the middle, before → after | | 9.5 → 59.3 / 11.6 → 63.9 | 0.57 → 4.18 / 1.18 → 5.92 | 0.03 | 1.0 → 4.4 / 1.0 → 5.2 |
| extrinsic 1° | 160 / 134 | 11.4 / 13.2 | 0.79 / 1.34 | 0.091 / 0.087 | 2.9 / 2.5 |
| extrinsic 3° | 160 / 134 | 17.4 / 23.0 | 1.06 / 1.81 | 0.302 / 0.222 | 8.5 / 7.3 |

- **Each fault has its own signal.** A clock offset makes the IMU and the
  images disagree on every turn, so the optimizer keeps turning the IMU's
  prediction: 2× at 10 ms, 6× at 30 ms. A wrong extrinsic rotation tilts the
  visual gravity against the IMU's, and the estimator absorbs the tilt into
  the accelerometer bias: 3× at 1°, 10× at 3°. Each signal names its cause,
  which the NIS does not.
- **A hard flight is not a fault here.** MH_05's NIS (4.2) is as high as
  MH_02's with a 30 ms clock offset (3.8), but its rotation correction and
  bias are those of the easy flights. The tracked features do not move with
  either fault: they follow the scene, not the calibration.

**As a detector** (`scripts/evaluate_vio_health.py`): the rolling median of
each signal is compared with a factor times its largest value on healthy
MH_02 / MH_03, after a warm-up for the biases to settle. MH_04 / MH_05 are
held-out healthy flights. The table gives the share of frames flagged by the
rotation correction / accelerometer bias. A delay counts from the fault's
onset; "at once" means flagged as soon as the warm-up ended.

| Fault | 30 s window, 1.5×, 30 s warm-up | 5 s window, 2×, 10 s warm-up |
| --- | --- | --- |
| healthy MH_04, MH_05 (held out) | 0 / 0% | 0 / 0% |
| clock 10 ms, MH_02 / MH_03 | 6 / 7%, 64 / 9%: at once | 0 / 7%, 1 / 2% |
| clock 30 ms | 80 / 36%, 78 / 14%: at once | 40 / 20%, 63 / 15%: at once |
| clock 30 ms from the middle | 15.3 s / 15.8 s after onset, nothing before | **4.1 s / 5.0 s** after onset, nothing before |
| extrinsic 1° | bias 64% (from 55 s), 78% (at once) | missed |
| extrinsic 3° | bias 80%, 78%: at once | bias 59%, 92%: at once |

- **The slow detector flags every fault and no healthy flight.** The fast one
  catches a gross fault in 4–5 s; the recommended CUSUM on the NIS took
  22–55 s for the same one. Run both.
- **The weakest case is a 10 ms clock offset on MH_02.** Only 6–7% of frames
  are flagged, against 64% on MH_03.
- **The thresholds belong to the platform.** They were set on two healthy
  flights of the same drone. The rotation correction depends on the IMU's
  noise and the motion, and the accelerometer bias drifts with temperature
  on long runs, which these 2-minute flights do not show. Calibrate on
  healthy runs of the platform, as for the χ² spread.
- **Online in `visloc_vio_node`** (`-p vio_health:=true`, both checks with
  the bounds above). The node ran on the sequences played back over DDS by
  `euroc_dds_replay` at half speed, with no frames dropped:
  - MH_03 with the 30 ms clock offset from the middle: the fast check
    flagged 4.7 s after the onset and the slow one 15.5 s after (offline:
    5.0 s and 15.8 s). Both stayed flagged to the end of the flight.
  - Healthy MH_03 and MH_04 (held out): no flag.

  The checks are reported on `/diagnostics` every frame. A check that starts
  flagging is logged at once; it is logged as back within bounds only after
  a whole window inside them. Without that, the fast check started flagging
  12 times in the first run.

```bash
target/release/examples/basalt_euroc_localize_demo ... --vio-health runs/mh04.health.csv
python3 scripts/evaluate_vio_health.py \
  --healthy runs/mh02.health.csv runs/mh03.health.csv \
  --test runs/mh04.health.csv runs/mh03_clock_mid.health.csv \
  --onset-ns - 1403637198015819008 --window-s 30 --factor 1.5
```

## The VIO health bounds on another platform: TUM-VI (2026-12-12)

TUM-VI is a handheld stereo rig with a BMI160 IMU, unlike EuRoC's drone with
an ADIS16448. The same checks were run on its four room sequences (512 px,
upstream Basalt's calibration and config, `basalt_euroc_vio_demo
--vio-health`, VIO only). The trajectories match the published ATE (room1
0.098 m, room2 0.076 m, room3 0.130 m, room4 0.048 m). Faults were injected as
on EuRoC, into the held-out room3 and room4: IMU timestamps shifted 10 or
30 ms (for the whole run, or from the middle), and the camera rig rotated 1°
or 3° against the IMU.

Medians over each run past its first 30 s:

| Run (room3 / room4) | Rotation correction (mdeg) | Accel. bias (m/s²) | ATE (m) |
| --- | --- | --- | --- |
| healthy room1 / room2 (calibration) | 13.3 / 9.7 | 0.046 / 0.030 | 0.098 / 0.076 |
| healthy room3 / room4 (held out) | 11.7 / 10.6 | 0.053 / 0.044 | 0.130 / 0.048 |
| clock 10 ms | 31.8 / 28.4 | 0.047 / 0.040 | 0.148 / 0.184 |
| clock 30 ms | 93.9 / 82.7 | 0.053 / 0.094 | 0.492 / 0.883 |
| extrinsic 1° | 13.7 / 22.6 | 0.157 / 0.144 | 0.144 / 0.054 |
| extrinsic 3° | 24.0 / 55.1 | 0.366 / 0.337 | 0.421 / 0.215 |

The signals behave as on EuRoC: a clock offset raises the rotation
correction (about 3× at 10 ms, 8× at 30 ms), and a wrong extrinsic rotation
raises the accelerometer bias (3× at 1°, 7× at 3°). But a healthy TUM-VI run
carries more accelerometer bias than a healthy EuRoC flight (0.030–0.053
against 0.025–0.029 m/s²).

The detector, calibrated on room1 / room2 (rotation correction /
accelerometer bias, share of frames flagged; "at once" as above):

| Fault, room3 / room4 | 30 s window, 1.5×, 30 s warm-up | 5 s window, 2×, 10 s warm-up |
| --- | --- | --- |
| bounds | 0.0294° / 0.0811 m/s² | 0.0742° / 0.1673 m/s² |
| healthy (held out) | 0 / 0% | 0 / 0% |
| clock 10 ms | 64 / 0%, 35 / 5%: at once | 2 / 0%, 7 / 1% |
| clock 30 ms | 79 / 9%, 73 / 58%: at once | 86 / 11%, 63 / 21%: at once |
| clock 30 ms from the middle | 13.1 s / 16.5 s after onset, nothing before | **3.7 s / 6.4 s** after onset, nothing before |
| extrinsic 1° | bias 68% (from 45 s), 73% (at once) | room3 bias 30% (from 56 s); room4 missed |
| extrinsic 3° | bias 79%, 73%: at once | bias 76%, 91%: at once |

And EuRoC's bounds applied to TUM-VI as they are
(`scripts/evaluate_vio_health.py --limits`):

| | Slow check (0.0225° / 0.0611 m/s²) | Fast check (0.0594° / 0.1425 m/s²) |
| --- | --- | --- |
| healthy room3 / room4 | bias flags 10% / 14% of frames | nothing |
| faults | every fault flagged, but the bias also flags before the onset of the mid-run faults (the same healthy frames) | each fault flagged at least as early and as often as with TUM-VI's own fast bounds, which are higher |

- **The method carries over, but the slow check's bounds do not.** With
  bounds from two healthy runs of its own, TUM-VI's slow check flags every
  fault and neither held-out run. The same factors (1.5× and 2×) worked on
  both platforms.
- **EuRoC's slow bias bound raises false alarms on TUM-VI.** A healthy room
  holds a 30 s median bias above 0.0611 m/s² for 10–14% of the run. EuRoC's
  rotation-correction bound held, just: healthy room4's largest 30 s median
  is 0.0220°, under 0.0225°. EuRoC's fast bounds sit below TUM-VI's own and
  raised no false alarm either, so 2× the healthy peak leaves the fast check
  room to spare on these runs.
- **The margin is thin.** Healthy room4's largest 30 s bias median is 0.0793
  m/s², 2% under the bound. Two short calibration runs do not cover a
  platform's range. Calibrate on more, and longer, runs than this.

## The VIO health checks on long runs: TUM-VI magistrale (2026-12-12)

The rooms last about 2 minutes. TUM-VI's magistrale sequences walk through
a university hall, with motion capture only at the start and end:
magistrale1 lasts 12.9 min and magistrale3 8.1 min. The VIO ends 1.82 m and
1.89 m off (ATE over the motion-captured parts). magistrale1 served for
calibration and magistrale3 was held out. Faults: a 30 ms clock offset from
75% of magistrale1 (9.6 min in), and the 1° extrinsic on magistrale3.

**The accelerometer bias does not drift; it has episodes.** The 60 s median
stays between 0.027 and 0.082 m/s², with a linear trend of +0.009 and
−0.017 m/s² per 10 min. The exception is magistrale1 between 8.3 and 9.1 min,
where the bias rose to 0.15 m/s² for about 50 s and came back. Tracking was
normal there (60–100 connected tracks), and so was the rotation correction.
No ground truth covers that stretch, so whether the bias really moved is not
known; the IMU's temperature was steady there (31.0 °C). Outdoors, the bias moved much more ([below](#the-vio-health-checks-outdoors-tum-vi-outdoors-2026-12-13)).

The checks, with each set of bounds (share of frames flagged, rotation
correction / accelerometer bias):

| Bounds | healthy magistrale1 / magistrale3 | clock 30 ms at 9.6 min (magistrale1) | extrinsic 1° (magistrale3) |
| --- | --- | --- | --- |
| rooms, 30 s window (0.0294° / 0.0811) | 0 / 7%, 0 / 7% | clock 14.3 s after onset | bias 69%, at once |
| rooms, 5 s window, 2× (0.0742° / 0.1673) | 0 / 0%, 0 / 0% | clock **3.2 s** after onset | bias 10%, from 242 s |
| magistrale1, 30 s (0.0363° / 0.2192) | 0 / 0%, 0 / 0% | clock 15.0 s | missed (and missed on the rooms) |
| magistrale1, 120 s (0.0213° / 0.1060) | 0 / 0%, 0 / 0% | clock 48.9 s | bias 51%, from 238 s; room3 at 120 s |

- **The rotation-correction checks hold on long runs.** With the rooms'
  bounds, neither long run flagged a frame on it in 21 minutes, and the
  clock offset 9.6 minutes in was flagged 3.2 s (fast) and 14.3 s (slow)
  after its onset.
- **A 30 s bias median cannot tell an episode from a 1° extrinsic.** The
  rooms' bound flags 7% of both healthy long runs. Raising it above
  magistrale1's episode (0.219) misses every 1° extrinsic, whose 30 s
  medians are 0.16–0.20 m/s².
- **A 120 s window can.** It dilutes a 50 s episode (magistrale1's 120 s
  peak is 0.071) but not a fault that lasts. With bounds from magistrale1,
  nothing healthy is flagged, magistrale3's held-out 1° extrinsic is flagged
  from 238 s, and the rooms' from 120 s. The clock is slower to show through
  that window (49 s), but the fast check covers it.
- **A 1° extrinsic did not worsen magistrale3's end error** (1.82 m against
  1.89 m healthy). The check flags a wrong calibration before it shows in
  the trajectory, and it cannot say how much it costs.

For a platform that runs for long, then: a slow check with a 120 s window
(`vio_health_window_s:=120`, `vio_health_warmup_s:=120`) and bounds from a
long healthy run, plus the fast check from short ones. On TUM-VI:
`0.0213` / `0.106` slow, `0.0742` / `0.1673` fast. Two long runs in one
building are still a small sample. Outdoors, the bias check does not hold
at all ([below](#the-vio-health-checks-outdoors-tum-vi-outdoors-2026-12-13)).

## The VIO health checks outdoors: TUM-VI outdoors (2026-12-13)

TUM-VI's outdoors sequences start in the motion-capture room, walk around the
campus and come back: outdoors4 lasts 11.7 min and outdoors8 13.5 min, both
outside from about the first minute to the last (by image brightness), in
March. The VIO ends 13.0 m and 11.3 m off (ATE over the motion-captured
start and end). The faults were those of the long runs: a 30 ms clock offset
from 75% of each run, and the 1° extrinsic, here on both runs. No outdoor
run served for calibration; the bounds are those already set indoors.

| Bounds | healthy outdoors4 / outdoors8 | clock 30 ms at 75% | extrinsic 1° |
| --- | --- | --- | --- |
| rooms, 30 s (0.0294° / 0.0811) | clock: one flag at 699 s / none; **bias 85% / 59%** | clock 12.5 s / 14.4 s after onset | bias 96% / 82%, as healthy |
| rooms, 5 s, 2× (0.0742° / 0.1673) | clock: none; **bias 74% / 28%** | clock **2.8 s / 3.4 s** | bias 82% / 60%, as healthy |
| magistrale1, 120 s (0.0213° / 0.106) | clock: none; **bias 68% / 44%** | clock 23.0 s / 38.7 s | bias 83% / 78%, as healthy |

- **The rotation-correction check carries over outdoors.** With the
  recommended bounds (fast from the rooms, slow from magistrale1, 120 s),
  neither healthy run flagged a frame in 25 minutes. The clock offset was
  flagged 2.8 s and 3.4 s after onset. The rooms' 30 s bound flagged one
  frame of healthy outdoors4, at its end (its 30 s peak is 0.0309°, 5% over
  the bound).
- **The accelerometer-bias check does not.** Within a few minutes of going
  outside, the bias estimate climbed from the indoor 0.04–0.08 m/s² to a
  60 s median of 0.48 m/s² (outdoors4, 5 min) and 1.20 m/s² (outdoors4,
  9 min); outdoors8 peaked at 0.25 m/s². Indoors no run had gone above
  0.15. Tracking was not the cause: the VIO held more connected tracks
  outside (median 110–160) than inside. The healthy runs then sit above any
  indoor bias bound, and their 120 s peaks (1.00 and 0.24 m/s²) bracket the
  1° extrinsic's (0.91 and 0.31). **No bias bound can separate a 1° extrinsic
  from a healthy outdoor walk here.** Whether the bias really moved or the
  estimate absorbed something else (outdoor features are far, which weakens
  what the cameras say about acceleration) cannot be told: no ground truth
  covers the outdoor part. Temperature does not explain it consistently
  (below).
- **The IMU's temperature fell by 15–19 °C outside, and the gyroscope bias
  followed it.** TUM-VI's ROS bags carry the BMI160's temperature (the
  EuRoC export does not; `scripts/tumvi_imu_temperature.py` extracts it).
  The rig starts warm in the room and cools outside:

  | Run | IMU temperature | gyro bias vs temperature (60 s medians) | accel. bias vs temperature |
  | --- | --- | --- | --- |
  | outdoors4 | 32.6 °C → 13.6 °C at 9 min → 22.3 °C at the end | r = −0.79, −0.00025 rad/s per K | r = −0.66 |
  | outdoors8 | 33.8 °C → 18.3 °C → 23.1 °C | r = −0.81, −0.00014 rad/s per K | r = +0.06 |
  | magistrale1 (indoors) | 30.9–33.6 °C | r = −0.05 | r = −0.52 |

  The gyroscope bias estimate went from 0.0007–0.0011 rad/s in the first
  minutes to 0.0017–0.0076 rad/s outside; on the indoor long runs, within
  2.7 °C, it stayed within 0.0005–0.0014 rad/s. That is temperature drift,
  which the estimator tracks. It does not affect the checks: the rotation
  correction is measured after the estimated bias.
- **The accelerometer-bias estimate does not follow the temperature
  consistently.** On outdoors4 its peak (1.20 m/s², 9 min) falls on the
  coldest minute, but on outdoors8 it came back to 0.03 m/s² at 8 min while
  the IMU kept cooling. Magistrale1's indoor episode (8.3–9.1 min) happened
  at a steady 31.0 °C. So an accelerometer-bias bound cannot be made
  temperature-aware with a simple model either.
- A 30 ms clock offset barely changed the end error (14.1 m and 11.1 m
  against 13.0 m and 11.3 m), nor did the 1° extrinsic (13.7 m and 12.2 m).
  On these runs the drift is dominated by something else.

For a platform that goes outdoors, then: keep the rotation-correction checks
with the bounds from indoors, and leave both accelerometer-bias bounds at 0
(off): `vio_health_max_accel_bias:=0` and
`vio_health_fast_max_accel_bias:=0`. A wrong camera-IMU rotation then goes
unflagged by the VIO's health, so check the calibration indoors, where the
bias check works, and before the run.

## Outdoors with ground truth: Newer College (2026-12-13)

TUM-VI's outdoor walks have no ground truth outside, so whether the bias
estimate that rose there was real could not be told. The Newer College
dataset (2021 extension; Ramezani et al. 2020, Zhang et al. 2022) has it: a
handheld Alphasense (global-shutter stereo, 720×540 at 30 Hz; Bosch BMI085
IMU at 200 Hz, hardware-synchronised) walked around an Oxford college, with
6-DoF ground truth at 10 Hz from registering each LiDAR scan to a surveyed
map, over the whole walk. `scripts/newer_college_to_euroc.py` streams the
bags (Hugging Face, CC BY-NC-SA 4.0) into the EuRoC layout, moves the ground
truth to the IMU frame (halo_description's URDF), and refits Kalibr's
fisheye calibration with the double-sphere model (RMS 0.02–0.05 px). The
TUM-VI Basalt config was used unchanged; the dataset records no IMU
temperature.

| Run | Length | ATE | VIO accel. bias (30 s medians) |
| --- | --- | --- | --- |
| quad-easy (July) | 3.3 min, 246 m | 0.79 m (0.32% of the path) | 0.235 m/s², peak 0.254 |
| park (November) | 26 min, 2.39 km | 3.39 m (0.14%) | 0.102 m/s², peak 0.123 |
| quad-easy, 1° extrinsic | | 0.79 m | 0.319 m/s², peak 0.335 |
| quad-easy, 30 ms clock offset from the middle | | 3.68 m | |

**Was the bias estimate right?** The ground truth gives the accelerometer
bias over each window: with the IMU orientations R_i from the ground truth,
(Σ R_i dt) b = Σ R_i a_i dt + g T − Δv, Δv from the ground-truth positions.
Its horizontal components carry any tilt between the ground-truth frame and
the IMU (1° is 0.17 m/s²), and the base-to-IMU rotation is only the URDF's
nominal one; a constant VIO-minus-truth offset over the run (0.14 / 0.06 m/s²
on quad-easy / park) is taken out before comparing.

- **Outdoors, the VIO's bias estimate followed the true bias.** Over park's
  26 one-minute windows, the vertical component matched within 0.01 m/s²
  (VIO −0.021 to −0.042, truth −0.028 to −0.048), and the whole vector,
  offset removed, within 0.01–0.07 m/s² (the largest where the window's
  orientations varied least). On quad-easy, within 0.01–0.03 m/s². The
  estimate never ran away as on TUM-VI's walks (up to 1.2 m/s²): over 26
  minutes outside it stayed between 0.08 and 0.12 m/s².
- **Its error does not show in the trajectory.** Neither the bias norm nor
  its deviation from the truth correlates with the drift over 10 s windows
  (r = +0.07 and −0.04) or with the speed error (−0.10).
- So **being outside does not by itself push the estimator off.** What made
  TUM-VI's bias estimate rise is not settled: its IMU cooled by 15–19 °C
  (this dataset records no temperature), and its rig and camera differ.

**The checks, with TUM-VI's bounds** (share of frames flagged):

| Bounds | healthy quad-easy / park | clock 30 ms from the middle | 1° extrinsic |
| --- | --- | --- | --- |
| rooms, 30 s | clock 0 / 0; bias 85% / 91% | clock 15.5 s after onset, nothing before | as healthy |
| rooms, 5 s, 2× | clock 0 / 0; bias 95% / 0% | clock **4.0 s** after onset | as healthy |
| magistrale1, 120 s | clock 0 / 0; bias 40% / 34% | clock 56.8 s | as healthy |

- **The rotation-correction check carried over to a third IMU and camera
  unchanged.** Healthy peaks stayed under every bound (0.011–0.033°
  against 0.021–0.074°), and the clock offset was flagged 4.0 s after its
  onset. That offset cost 2.9 m of ATE here.
- **The accelerometer-bias norm is a property of the unit and the day, not
  of the fault.** The same Alphasense carried 0.235 m/s² in July and 0.102
  m/s² in November, and both are what the ground truth says. A 1° extrinsic
  added 0.084 m/s², less than that day-to-day difference. A bound on the
  norm would have to be set for each power-up. A check on how far the bias
  moves from its value after start-up might work, but would miss a wrong
  extrinsic that is there from the start; it was not tried.

## Degeneracy of the VIO itself: Newer College (2026-12-20)

The map fixes already report their least determined direction (Zhang &
Singh, above). A VIO meets the same problem on its own: facing a blank wall,
the ground or a distant scene, the images stop constraining part of its
motion and the IMU carries it alone. `visloc_localization::vio_degeneracy`
asks that of the newest frame. From its observations of the window's
landmarks (both cameras), it forms the information the images give the body
pose. The measurement is the unit bearing to each landmark, `σ = 1 px / f`,
which fits Basalt's double-sphere fisheyes. Landmarks are taken as exact and
the IMU is left out. It reports:

- Zhang & Singh's smallest eigenvalue (rotation scaled by the median range),
  its 6-D direction in body axes, and the one-sigma motion along it;
- the position covariance's largest one-sigma and its body axis, with the
  rotation marginalized (`position_stddev_m`), and with the rotation held
  fixed (`translation_stddev_m`; the gyroscope pins the attitude over a few
  seconds).

`basalt_euroc_vio_demo --degeneracy FILE` writes them per frame (serial
replay only). `scripts/newer_college_to_euroc.py` converted three of Newer
College's hard sequences, and the walk was run with a view blocked on
purpose. The flag is the 1 s median of `position_stddev_m` (a frame with too
few observations counts as degenerate) above a bound: twice the largest
1 s median on healthy quad-easy, **2.5 cm**. The drift is the 2 s relative
translation error against the ground truth, in body axes.

| Run | ATE | Frames flagged | 2 s drift, median (flagged / rest) |
| --- | --- | --- | --- |
| quad-easy, healthy (bound set here) | 0.79 m | 0 | 0.060 m |
| quad-easy, 20 s with only the top 30% of both images | 0.79 m | 24% of the 20 s | 0.056 m in the 20 s (healthy 0.056) |
| quad-easy, 20 s with only the top 12% | **1.15 m** | **95% of the 20 s, from 0.53 s**; 0.3% outside | **0.27 m** in the 20 s (healthy 0.056), peak 0.63 |
| stairs (dark stairwell, 57 m) | 0.13 m | 3.4% (4 episodes) | 0.056 / 0.038 m |
| quad-hard (fast walk, 235 m) | 0.29 m | 0.3% (1 s at the start) | 0.086 / 0.079 m |
| maths-hard (fast shaking, 321 m) | 0.94 m | 1.6% (6 episodes) | 0.061 / 0.119 m |

- **A severe loss of view is flagged at once and well before the drift
  shows.** With 12% of each image left (mostly far facades and sky), 19
  observations a frame instead of 250, the flag rose 0.53 s into the
  blockage and stayed up for 95% of it. The drift first left the healthy
  run's 99th percentile (0.19 m per 2 s) 6.5 s in, and grew to 0.63 m.
- **A moderate loss is mostly not flagged, and did not need to be.** With
  30% of each image left (80 observations), the information fell 5× (median
  `position_stddev_m` 3.5 → 20 mm), but the VIO did not drift at all (ATE
  0.79 m as healthy). The IMU bridges that much; the bound let 24% of it
  through.
- **On the natural hard sequences, it marks the moments, not the drift.**
  On stairs the flagged frames drifted 1.5× the rest. On maths-hard it
  flagged the camera facing the ground at 31 s and the shaking at 147–153 s,
  where the 2 s drift reached 0.34 m (the sequence's peak is 0.35 m). But the flagged
  frames there drifted less than the rest overall (0.061 against 0.119 m),
  and over every frame the rank correlation between `position_stddev_m` and
  the drift is only +0.10 to +0.27. None of these sequences made the VIO
  fail (ATE 0.13–0.94 m), so they test false alarms more than detection.
- **The direction did not single out the drift's.** Among each run's 5% most
  degenerate frames, the error along the reported weakest axis was about the
  same as along each perpendicular one (e.g. 0.114 against 0.102 m with 12%
  of the view, 0.033 against 0.054 m on quad-hard). Held-rotation and
  marginal axes did no better. The magnitude is the usable signal; the axis
  is not, on this data.

**Online.** `visloc_vio_node -p vio_degeneracy:=true
-p vio_degeneracy_max_position_stddev_m:=0.025` runs the same flag and
reports it on `/diagnostics`. Replayed over DDS at half speed, the run with
12% of the view logged one WARN episode, from 0.53 s after the blockage
began to 0.6 s after it ended, and the healthy run none (ATE 0.85 / 1.18 m
with the node's three iterations). It looks up only the landmarks the frame
observes: the estimator step took 15.1 ms on average with it and 14.9 ms
without, within the run-to-run spread.

### A real loss of view on a second platform: TUM-VI slides (2026-12-30)

The blocked view above was made on purpose. In TUM-VI's slides sequences the
loss is real: someone carrying the rig (512 px fisheye pair, BMI160) sits down
in a closed tube slide and goes down about 11.5 m in the dark. Same analysis,
same 2.5 cm bound from quad-easy, no retuning, unmodified recordings:

| | slides1 (279 s) | slides2 (245 s) |
| --- | --- | --- |
| Observations a frame (both cameras), median: sliding / rest of the recording | 3 / 189 | 4 / 179 |
| Sliding (from 2 m/s until 50 observations are back) | 104.9-109.0 s | 116.5-120.3 s |
| Flagged while sliding | every frame | every frame |
| Flagged episodes in the whole recording | 102.0-104.4, 104.9-109.4 s | 112.2-112.6, 115.2-120.7 s |
| Flagged away from the slide | 0 | 0 |
| Largest 1 s median away from the slide | 1.6 cm | 1.3 cm |
| Position error back in the motion-capture room (aligned in it at the start, yaw and translation) | 0.67 m | 2.0 m |

- **Only the slide was flagged**, in both recordings, from sitting down in the
  tube to within half a second of the view coming back. In between the flag
  dropped once in each, for 0.45 s and 2.6 s, while the person sat in the dim
  entrance with a handful of points.
- **The bound carried over** from the Alphasense to this rig. The margin is
  not large: the healthy walking reached 1.6 cm of the 2.5.
- **What the slide itself cost is not known.** The ground truth covers only
  the room at the start and the end, so the 0.67 and 2.0 m, after about 280 m
  each, include the drift of walking. The VIO did not diverge.

These two are the only sequences tried on this platform with the flag, in
serial replay.

```sh
python scripts/tumvi_fetch.py slides2 tumvi
cargo run --release --example basalt_euroc_vio_demo -- \
  --euroc-dir tumvi/slides2 \
  --calibration configs/basalt/tumvi/tumvi_512_ds_calib.json \
  --config configs/basalt/tumvi/tumvi_512_config.json --degeneracy slides2.csv
```

## The VIO's own covariance (2026-12-30)

The degeneracy above looks at one frame's images and leaves the IMU out, so
it says how poor the view is, not how uncertain the state is. The estimator
already holds the rest: the information matrix it minimizes over, with the
marginal prior, the IMU links and every landmark of the window.
`BasaltVioEstimator::state_covariance` rebuilds it after a step, eliminates
the landmarks and inverts it. It returns the covariance of the newest state
(position, rotation, velocity, biases) and that of the motion since the
window's oldest frame. `basalt_euroc_vio_demo --covariance FILE` logs both
(serial replay). It is read-only: the trajectories of slides1 and slides2 are
byte-identical with and without it. It took about 3.5 ms a frame there.

**In the dark it grows, and shrinks back in the light.** Down TUM-VI slides2's
tube, the one-sigma of the last few seconds' motion went from 1 cm to 9 cm, and
was back at 2 cm 2 s after the exit.

**Its scale is not honest.** `scripts/evaluate_vio_covariance.py` compares
that motion with the ground truth, without any alignment (healthy frames;
TUM-VI slides only in the first 60 s, where there is ground truth):

| Run | Error, median | One-sigma, median | Error / sigma | Rank correlation with the error: sigma / time since the oldest frame / distance |
| --- | --- | --- | --- | --- |
| TUM-VI room1 | 0.019 m | 0.0045 m | 4.1 | +0.63 / -0.37 / +0.50 |
| TUM-VI room2 | 0.017 m | 0.0048 m | 3.7 | +0.63 / -0.20 / +0.31 |
| TUM-VI room3 | 0.015 m | 0.0049 m | 3.2 | +0.60 / -0.30 / +0.41 |
| TUM-VI room4 | 0.014 m | 0.0038 m | 3.9 | +0.59 / -0.05 / +0.21 |
| TUM-VI slides1 | 0.017 m | 0.0040 m | 4.6 | +0.44 / -0.23 / +0.16 |
| TUM-VI slides2 | 0.014 m | 0.0038 m | 3.8 | +0.53 / +0.02 / +0.17 |
| quad-easy | 0.159 m | 0.035 m | 4.8 | +0.61 / +0.61 / +0.61 |
| stairs | 0.048 m | 0.0080 m | 6.0 | +0.65 / +0.48 / +0.63 |
| quad-hard | 0.088 m | 0.013 m | 6.0 | +0.61 / +0.60 / +0.61 |
| maths-hard | 0.187 m | 0.020 m | 9.4 | +0.84 / +0.86 / +0.89 |
| quad-easy, 12% of the view, its 20 s | 0.239 m | 0.125 m | 2.6 | +0.91 / +0.92 / +0.91 |

On healthy frames the error is 3 to 9 times the claimed sigma, and the factor changes from run
to run, so no single factor turns it into an error bar in metres. On the
outdoor walks the error is 2 to 5% of the distance, a systematic part that no
noise model holds. Nor does sigma rank the errors better there than the time
or the distance covered; it does indoors on TUM-VI. The +0.91 during the
blockage is no achievement either: the clock alone gives +0.92.

**The velocity's sigma makes a clean flag.** With a view, vision pins the
velocity; on the IMU alone its uncertainty can only grow. The bound, 0.03 m/s,
was set just above healthy quad-easy's largest value (0.028) and then left
alone. Start-up is left out: every run is above it for its first 0.1 to 1.1 s.

| Run | Largest velocity sigma, healthy | Flagged | The degeneracy flag above, for comparison |
| --- | --- | --- | --- |
| quad-easy (bound set here) | 0.028 m/s | 0 | 0 |
| stairs | 0.023 | 0 | 3.4% of frames |
| quad-hard | 0.021 | 0 | 0.3% |
| maths-hard | 0.023 | 0 | 1.6% |
| TUM-VI room1 / room2 / room3 / room4 | 0.019 / 0.014 / 0.016 / 0.012 | 0 | not run |
| quad-easy, 12% of the view from 60 to 80 s | 0.028 | 62.3-80.5 s, peak 0.067 | from 60.5 s |
| slides1, sliding 104.9-109.0 s | 0.018 | 106.3-110.0 s, peak 0.061 | 102.0-104.4, 104.9-109.4 s |
| slides2, sliding 116.5-120.3 s | 0.019 | 117.4-121.5 s, peak 0.057 | 112.2-112.6, 115.2-120.7 s |

It raised no false alarm in any healthy stretch, on either rig, and caught all
three losses. The price is time: it comes 1 to 2 s after the view is lost,
the degeneracy flag within about 0.5 s. They answer different questions,
"the view is poor now" and "the state is getting uncertain", and suit an
early caution and a stop respectively. The bound depends on the configured
noise: all these runs share one configuration (`tumvi_512_config.json`), with
each rig's own calibration.

**Online.** `visloc_vio_node -p vio_uncertainty:=true
-p vio_uncertainty_max_velocity_stddev_m_s:=0.03` reports ERROR on
`/diagnostics` above the bound, next to `vio_degeneracy`'s WARN. Six runs were
replayed over DDS at half speed with both on and the node's three iterations,
seconds from the first image:

| Run | WARN, images weak | ERROR, state uncertain |
| --- | --- | --- |
| quad-easy, 12% of the view from 60 to 80 s | 60.5-80.6 | 62.3-80.3 |
| slides1 | 102.2-102.8, 103.4-104.5, 104.5-109.3 | 106.3-110.0 |
| slides2 | 115.2-120.8 | 117.4-121.7 |
| quad-hard | none | none |
| stairs | 30.0-31.4, 75.9-77.1 | none |
| maths-hard | 31.1-32.5, 130.5-131.1, 153.1-153.5 | none |

On the first 70 s of quad-hard, two nodes side by side on four cores, the
estimator step took 31.7 ms on average with the covariance and 27.1 ms
without. The node only reports: nothing is reset, and stopping is up to
whatever listens. `visloc_stop_gate_node` does that; in Gazebo it stopped a
robot whose view was mostly blocked after 0.3 to 1.1 m instead of 4.4 m
([navigation.md](navigation.md#a-view-mostly-blocked-the-stop-gate)). There,
with 5% of the view left, the sigma stayed at its bound while the heading
drifted: it sees the loss of the velocity, not a slow drift.

Not done: other configurations and rigs, a monocular run, and a run with
`wheel_velocity`, which pins the velocity and so needs its own bound.

## The sensors themselves: a watchdog (2026-12-12)

Before the VIO's state can show a fault, its inputs can: a camera or the IMU
drops messages, a driver's clock jumps, a topic goes quiet, or two drivers
stamp on different clocks. `visloc_vio_node -p sensor_watchdog:=true`
(`visloc_ros2::sensor_watchdog`) checks each input stream's header stamps
against the stream's own rhythm and against the node's clock at arrival:

| Event | When | Diagnostics |
| --- | --- | --- |
| gap | a stamp interval above `sensor_watchdog_max_gap_periods` (2.5) times the stream's median interval: at least one message is missing | WARN for `sensor_watchdog_hold_s` (5 s) |
| jump | the stamp advanced more than `sensor_watchdog_max_jump_s` (1 s) beyond the arrivals: the clock jumped while messages kept coming | WARN for 5 s |
| backwards | a stamp that does not advance | WARN for 5 s |
| silent | nothing for `sensor_watchdog_timeout_s` (1 s) of arrival time; a stream never heard from, once the others have arrived for that long | ERROR until it resumes |
| skew | a camera stamp more than `sensor_watchdog_max_skew_s` (0.5 s) from the newest IMU stamp | ERROR until it clears |

The gap bound is relative, so one setting serves a 20 Hz camera and a 200 Hz
IMU. Each event is logged once (a skew or a silence when it starts and when
it ends), and `/diagnostics` carries each stream's counts, median period and
largest gap. Until any stream has arrived, the status is STALE.

Checked by replaying MH_03 over DDS at half speed (`euroc_dds_replay`, whose
`--drop STREAM,FROM,FOR` and `--jump STREAM,AT,BY` inject the faults):

- Healthy: no event during the run; at its end, each stream reported as
  silent.
- A 0.5 s IMU dropout at 30 s, both cameras dropped for 0.3 s at 50 s, cam1
  alone for 0.3 s at 70 s, and cam1's clock jumping 2 s ahead at 100 s:
  each was reported as it happened (a gap of 101 IMU periods, two 7-period
  camera gaps, one cam1 gap, then a jump and a skew), and nothing else was.

What the faults did to the VIO, against the same replay without them (the
two runs agree to the millimetre before 30 s):

- The 0.5 s IMU dropout moved the estimate 0.19 m within a second, and the
  difference reached 0.75 m before 50 s. The estimator did not reset or
  report anything. (The VIO health checks were not on in these runs.)
- The camera dropouts showed no clear step of their own: just before them
  the difference was 0.48 and 0.22 m, and at most 0.45 and 0.34 m in the
  second after.
- After cam1's clock jump, the stereo pairs no longer matched
  (`sync_dropped` 1390) and the node published no estimate for the last
  35 s. It logged nothing about why except the watchdog's skew.

So the watchdog reports what the estimator does not. It does not act on
it: it does not reset the VIO after a dropout, nor re-pair the cameras after
a jump.

### Why an IMU dropout hurt, and the fix (2026-12-12)

The 0.5 s IMU dropout above cost the node 0.19 m at once. Offline
(`basalt_euroc_vio_demo`, with the IMU samples removed by
`scripts/make_euroc_faults.py imu-drop`), the same dropouts cost little:
three per run, at 30, 60 and 90 s, on MH_02–MH_05:

| ATE (m) | healthy | 0.25 s gaps | 0.5 s | 1.0 s |
| --- | --- | --- | --- | --- |
| IMU samples dropped | 0.035 / 0.058 / 0.099 / 0.123 | 0.035 / 0.062 / 0.109 / 0.115 | 0.050 / 0.062 / 0.110 / 0.113 | 0.040 / 0.062 / 0.126 / 0.110 |
| camera frames dropped too (`--with-cameras`) | | 0.037 / 0.126 / 0.358 / 0.110 | 0.116 / 0.233 / 0.949 / 0.208 | 0.264 / 0.296 / 0.958 / 0.405 |

The difference is the frames inside the dropout. Offline each is estimated
from vision, without an IMU link (no samples in its interval). The node
holds one frame (`frame_queue:=1`, drop-oldest), and a frame waits for IMU
data to reach its stamp, so during a dropout it dropped every frame but the
newest (27 frames in three 0.5 s dropouts). The next frame's IMU interval
then spans the dropout, and the preintegration holds one sample across it:
a confident, wrong IMU link. Dropping the cameras too reproduces it offline.

**The fix: keep the frames.** `visloc_vio_node -p imu_wait_queue:=N` keeps up
to N frames while they wait for the IMU, and keeps that backlog until it has
been estimated, instead of dropping the oldest. MH_03 over DDS at half speed,
three dropouts:

| ATE (m) | 0.5 s dropouts | 1.0 s dropouts |
| --- | --- | --- |
| default (drop-oldest) | 0.249 (27 frames dropped) | 0.822 (57 dropped) |
| `imu_wait_queue:=40` | **0.068** (none dropped) | **0.068** (none dropped) |
| no dropout, default / `imu_wait_queue:=40` | 0.072 (12 dropped) / 0.064 (1 dropped) | |

So the dropouts no longer cost anything there. Even without a dropout, the
default queue dropped 12 frames that arrived over DDS before the IMU data
covering them; the wait queue kept all but one (one run each). The backlog is estimated
after the IMU returns, so the outputs lag by up to the dropout's length
plus the catch-up (about 12 ms a frame here: frontend and estimator). The queue is bounded: past N
frames (2 s at 20 Hz for N = 40) the oldest are dropped as before, so a
dropout longer than that still leaves one bad link. That is the watchdog's
case for a reset, which this does not do.

### When the cameras drop out too: a reset (2026-12-12)

The wait queue keeps the frames that exist. When the cameras and the IMU drop
out together (a USB hub resetting, say), there is no frame to keep, and the
next frame's IMU interval spans the outage whatever the queue.
`visloc_vio_node -p imu_gap_reset_s:=S` then resets the estimator instead of
integrating: a frame whose IMU interval holds a step between samples longer
than `S` seconds starts the estimator over, and the reset is announced on
`odom_reset` (or bridged by the wheel odometry, as for lost tracking). Set
`S` above the camera period: a frame with no IMU sample in its interval
counts the whole interval as one step.

MH_03 and MH_04 over DDS at half speed, IMU and both cameras dropped for
0.5 s at 30, 60 and 90 s, `imu_wait_queue:=40` in both runs. The segment
ATE aligns each stretch between outages on its own, the same stretches for
both runs:

| | MH_03 | MH_04 |
| --- | --- | --- |
| no reset: whole-run ATE | 0.230 m (healthy 0.072) | 0.842 m |
| no reset: displacement error across each outage | 0.092 / 0.010 / 0.050 m | 0.303 / 0.178 / 0.145 m |
| no reset: segment ATE | 0.037 m | 0.056 m |
| `imu_gap_reset_s:=0.1`: segment ATE | 0.035 m, 3 resets | 0.064 m, 3 resets |
| healthy: segment ATE | 0.037 m | |

- **Without a reset, each outage becomes a silent, wrong motion** of up to
  0.3 m in the odometry, which anything downstream takes for real.
- **The reset does not make the VIO more accurate.** Between outages the
  two runs are within 1 cm. It replaces the wrong motion with an announced
  restart, which the map localizer re-anchors and the wheel odometry
  bridges. Re-initializing in flight worked here: no segment after a reset
  was worse than 0.094 m.
- With `imu_wait_queue` and the IMU alone dropping out, nothing is reset:
  every frame inside the dropout is kept, and none has a long step.

Negative result: weakening the IMU link instead. Inflating the link's
covariance by the motion the IMU could not see (2 m/s², 0.5 rad/s over the
gap) made the offline runs with camera frames dropped worse (MH_02 1.0 s:
0.264 → 1.301 m). Interpolating the samples across the gap was mixed
(MH_04 0.5 s: 0.949 → 0.177 m, but MH_02 0.5 s: 0.116 → 0.548 m and MH_04
1.0 s diverged), and both together too. With no camera frame inside the
gap, vision cannot carry it, and holding a sample was better than nothing.
Neither was kept.

## Using it

Rust:

```rust
use visloc_localization::{pose_integrity, IntegrityGate, PoseIntegrityConfig};

let config = PoseIntegrityConfig::default(); // 1 px, P_fa = P_md = 1e-3
let observations: Vec<(Point2<f64>, Point3<f64>)> = /* inlier pixels and map points */;
// Zero: the camera centre; camera_from_body.translation: a body origin.
let integrity = pose_integrity(&camera, &pose, &observations, &Vector3::zeros(), &config);
let gate = IntegrityGate { residual_test: true, max_position_stddev_m: 0.1, ..Default::default() };
gate.check(integrity.as_ref())?; // Err(IntegrityFault) names the failed check
```

`visloc_map_localize_node` (all off by default):

```sh
visloc_map_localize_node --map runs/map --ros-args \
  -p integrity:=true -p integrity_pixel_sigma:=1.0 \
  -p integrity_residual_test:=true -p integrity_max_position_stddev_m:=0.1 \
  -p integrity_covariance:=true
# and gate / weight the map -> odom correction by those covariances
visloc_map_localize_node --map runs/map --ros-args \
  -p integrity:=true -p fix_chi2_gate:=0.999 -p fix_chi2_offset_stddev_m:=0.05
# and watch the fixes' consistency with the odometry over time
visloc_map_localize_node --map runs/map --ros-args \
  -p integrity:=true -p consistency:=true -p consistency_recover:=true
```

And the VIO's own health, with the platform's bounds (here EuRoC's):

```sh
visloc_vio_node --calibration calib.json --config config.json --ros-args \
  -p vio_health:=true \
  -p vio_health_max_rotation_correction_deg:=0.0225 -p vio_health_max_accel_bias:=0.0611 \
  -p vio_health_fast_max_rotation_correction_deg:=0.0594 \
  -p vio_health_fast_max_accel_bias:=0.1425
```

And its inputs, keeping the frames through an IMU dropout:

```sh
visloc_vio_node --calibration calib.json --config config.json --ros-args \
  -p sensor_watchdog:=true -p imu_wait_queue:=40 -p imu_gap_reset_s:=0.1
```

And how well the images determine its pose, with the platform's bound
(here a handheld Alphasense's):

```sh
visloc_vio_node --calibration calib.json --config config.json --ros-args \
  -p vio_degeneracy:=true -p vio_degeneracy_max_position_stddev_m:=0.025 \
  -p vio_uncertainty:=true -p vio_uncertainty_max_velocity_stddev_m_s:=0.03
```

The first warns that the images have gone weak, the second reports ERROR once
the IMU has carried the motion too long.

The same per frame, from a replay:

```sh
cargo run --release --example basalt_euroc_vio_demo -- \
  --euroc-dir newer_college/stairs \
  --calibration configs/basalt/newer_college/collection1_ds_calib.json \
  --config configs/basalt/tumvi/tumvi_512_config.json --degeneracy degeneracy.csv
```

With `consistency:=true`, diagnostics carry `consistency_cusum` (the
statistic `S`) and `consistency_alarms`; each alarm is logged.

With `integrity:=true` alone every localization's integrity is reported on
`diagnostics` (`position_stddev_m`, `rotation_stddev_deg`,
`protection_level_m`, `residual_chi2`, `residual_chi2_threshold`,
`variance_factor`, `weakest_direction_stddev_m`) and nothing else changes. Each
`integrity_*` bound turns down the localizations that break it (`failure`
starts with `integrity:`, and diagnostics warns). `integrity_covariance:=true`
publishes the integrity covariance (body position, then rotation about fixed
map axes) on `map_fix` instead of the fixed `position_stddev` /
`orientation_stddev`.

## References

- J. Zhang, M. Kaess, S. Singh, *On Degeneracy of Optimization-based State
  Estimation Problems*, ICRA 2016.
- R. G. Brown, *A Baseline GPS RAIM Scheme and a Note on the Equivalence of
  Three RAIM Methods*, Navigation 39(3), 1992.
- T. Walter, P. Enge, *Weighted RAIM for Precision Approach*, ION GPS 1995.
- R. G. Brown, G. Y. Chin, *GPS RAIM: Calculation of Threshold and Protection
  Radius Using Chi-Square Methods — A Geometric Approach*, RTCA / ION, 1998.
- W. Baarda, *A Testing Procedure for Use in Geodetic Networks*, Netherlands
  Geodetic Commission, 1968.
- E. S. Page, *Continuous Inspection Schemes*, Biometrika 41, 1954.
- M. Basseville, I. V. Nikiforov, *Detection of Abrupt Changes: Theory and
  Application*, Prentice Hall, 1993.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, Wiley, 2001 (normalized innovation squared).
