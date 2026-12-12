# Integrity monitoring of map localizations

Status: **experimental, opt-in** (2026-12-12). Checked on synthetic data
only; not yet measured on a real dataset. Every default output is unchanged.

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

## Not measured yet

- **`pixel_sigma` on real images.** The default (1 px) is a guess for the
  Basalt mapper's ORB keypoints. The residual test is only as good as this
  number: calibrate it from the median `variance_factor` of accepted fixes on
  a sequence with a good map (e.g. EuRoC MH_02 in the MH_01 map, where the
  map pose is at 1.9 cm RMSE), then check that the published 1-sigma covers
  the error against ground truth about 68% of the time.
- **Whether the gate removes bad fixes the existing gates let through**, and
  at what cost in good ones, on EuRoC and on the people sequences of
  `docs/dynamic_obstacle_localization.md`. Until then it stays opt-in.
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
odometry and must be measured on real data.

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
must be measured on real data.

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
